"""
ingest.py

Incremental ingestion with:
- PDF, DOCX, TXT, FEATURE file parsing
- Image extraction -> assets/ + placeholders
- Incremental embedding (skip unchanged, re-ingest modified)
- FAISS Index (with deletions + safe saving)
- SQLite metadata (files + chunks with timestamps)
- Orphan cleanup (keep FAISS + DB in sync)
"""

import os
import io
import sqlite3
import hashlib
import time
from pathlib import Path
from typing import List
import numpy as np
import faiss
import fitz  # PyMuPDF
from docx import Document
from PIL import Image

# Import embedding function (you will implement in embedding.py)
from embedding import embed_texts

# ---------------- Config ----------------
DB_PATH = Path("metadata.db")
INDEX_PATH = Path("faiss.index")
ASSETS_DIR = Path("assets")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
BATCH_EMBED = 64
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Utilities ----------------

def file_checksum(path: Path, block_size: int = 65536) -> str:
    """Hash file contents to detect changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def ensure_db():
    """Ensure SQLite schema exists."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY,
        checksum TEXT NOT NULL,
        last_ingest REAL
    );
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
        path TEXT NOT NULL,
        preview TEXT,
        FOREIGN KEY(path) REFERENCES files(path) ON DELETE CASCADE
    );
    """)
    conn.commit()
    return conn


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Chunk text into overlapping windows."""
    tokens = text.split()
    if not tokens:
        return []
    chunks, i, stride = [], 0, max(1, chunk_size - overlap)
    while i < len(tokens):
        chunks.append(" ".join(tokens[i:i + chunk_size]))
        i += stride
    return chunks


def l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    """L2 normalize embedding vectors for cosine sim via dot product."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms

# ---------------- File processors ----------------

def process_pdf(path: Path, ocr: bool = False) -> str:
    """Extract text + images from PDF."""
    doc = fitz.open(str(path))
    parts = []
    for page_num, page in enumerate(doc, 1):
        # Text
        txt = page.get_text("text")
        if not txt.strip() and ocr:
            txt = f"[OCR not implemented] Page {page_num}"
        if txt.strip():
            parts.append(txt.strip())

        # Images
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.n >= 5:  # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            img_path = ASSETS_DIR / f"{path.stem}_p{page_num}_{img_index}.png"
            pix.save(str(img_path))
            pix = None
            parts.append(f"[IMAGE: {img_path}]")
    return "\n".join(parts)


def process_docx(path: Path) -> str:
    """Extract text + save inline images from DOCX."""
    doc = Document(str(path))
    parts = []

    # Text
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    # Images
    rels = doc.part.rels
    for rel in rels.values():
        if "image" in rel.reltype:
            img_part = rel.target_part
            img_bytes = img_part.blob
            img = Image.open(io.BytesIO(img_bytes))
            img_path = ASSETS_DIR / f"{path.stem}_{rel.rId}.png"
            img.save(img_path)
            parts.append(f"[IMAGE: {img_path}]")

    return "\n".join(parts)


def process_txt(path: Path) -> str:
    """Read plain text file."""
    return path.read_text(encoding="utf-8", errors="ignore")


def process_feature(path: Path) -> str:
    """Read `.feature` (Gherkin/BDD) file."""
    return path.read_text(encoding="utf-8", errors="ignore")

# ---------------- FAISS helpers ----------------

def load_index() -> faiss.Index | None:
    if INDEX_PATH.exists():
        return faiss.read_index(str(INDEX_PATH))
    return None


def create_index(dim: int) -> faiss.Index:
    return faiss.IndexIDMap(faiss.IndexFlatIP(dim))


def save_index_safe(index: faiss.Index):
    """Safe write: tmp -> rename."""
    tmp = INDEX_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(tmp))
    tmp.replace(INDEX_PATH)


def cleanup_orphans(conn: sqlite3.Connection, index: faiss.Index):
    """Remove FAISS vectors that have no DB record."""
    cur = conn.cursor()
    cur.execute("SELECT chunk_id FROM chunks")
    db_ids = set(r[0] for r in cur.fetchall())
    if index is None or index.ntotal == 0:
        return
    # Extract all IDs from FAISS
    id_map = faiss.IDSelectorBatch(np.array([], dtype="int64"))
    try:
        ids = faiss.vector_to_array(index.id_map)
    except Exception:
        return
    faiss_ids = set(int(i) for i in ids)
    orphans = faiss_ids - db_ids
    if orphans:
        print(f"Cleaning {len(orphans)} orphaned vectors...")
        index.remove_ids(np.array(list(orphans), dtype="int64"))

# ---------------- Ingestion ----------------

def ingest_folder(folder: Path, recurse: bool = True, ocr: bool = False):
    conn = ensure_db()
    cur = conn.cursor()
    index = load_index()

    # Collect files
    exts = {".pdf", ".docx", ".txt", ".feature"}
    if recurse:
        files_on_disk = [p for p in folder.rglob("*") if p.suffix.lower() in exts]
    else:
        files_on_disk = [p for p in folder.iterdir() if p.suffix.lower() in exts]
    files_set = {str(p.resolve()) for p in files_on_disk}

    # Delete DB entries for missing files
    cur.execute("SELECT path FROM files")
    tracked = [r[0] for r in cur.fetchall()]
    removed = [p for p in tracked if p not in files_set]
    for path in removed:
        print(f"File deleted: {path} -> removing records")
        cur.execute("DELETE FROM files WHERE path=?", (path,))
    conn.commit()

    pending_vecs, pending_ids = [], []

    def flush():
        nonlocal pending_vecs, pending_ids, index
        if not pending_vecs:
            return
        arr = np.array(pending_vecs, dtype="float32")
        index.add_with_ids(arr, np.array(pending_ids, dtype="int64"))
        pending_vecs, pending_ids = [], []
        print("Flushed batch to FAISS.")

    # Process each file
    for p in files_on_disk:
        p_res, checksum = str(p.resolve()), file_checksum(p)
        cur.execute("SELECT checksum FROM files WHERE path=?", (p_res,))
        row = cur.fetchone()
        if row and row[0] == checksum:
            print(f"Unchanged: {p.name}")
            continue

        if row:
            print(f"Modified: {p.name}, deleting old chunks")
            cur.execute("SELECT chunk_id FROM chunks WHERE path=?", (p_res,))
            ids = [r[0] for r in cur.fetchall()]
            if ids and index:
                index.remove_ids(np.array(ids, dtype="int64"))
            cur.execute("DELETE FROM chunks WHERE path=?", (p_res,))
            cur.execute("DELETE FROM files WHERE path=?", (p_res,))
            conn.commit()

        # Parse
        if p.suffix.lower() == ".pdf": 
            text = process_pdf(p, ocr)
        elif p.suffix.lower() == ".docx": 
            text = process_docx(p)
        elif p.suffix.lower() == ".txt": 
            text = process_txt(p)
        else: 
            text = process_feature(p)

        chunks = chunk_text(text)
        if not chunks:
            cur.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?)", (p_res, checksum, time.time()))
            conn.commit()
            continue

        # Insert file record
        cur.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?)", (p_res, checksum, time.time()))
        conn.commit()

        # Embed + store chunks
        for i in range(0, len(chunks), BATCH_EMBED):
            batch = chunks[i:i + BATCH_EMBED]
            vecs = l2_normalize_np(np.array(embed_texts(batch), dtype="float32"))
            if index is None:
                index = create_index(vecs.shape[1])
            for j, vec in enumerate(vecs):
                preview = batch[j][:400]
                cur.execute("INSERT INTO chunks(path, preview) VALUES (?, ?)", (p_res, preview))
                cid = cur.lastrowid
                pending_vecs.append(vec.tolist())
                pending_ids.append(cid)
            conn.commit()
            if len(pending_vecs) >= 512: flush()
        flush()
        print(f"Ingested {len(chunks)} chunks from {p.name}")

    # Cleanup orphan vectors
    if index:
        cleanup_orphans(conn, index)
        save_index_safe(index)
        print(f"Index saved safely -> {INDEX_PATH}")
    conn.close()
    print("Ingestion done.")

# ---------------- Run CLI ----------------

if __name__ == "__main__":
    folder = Path("docs")  # change to your input folder
    ingest_folder(folder, recurse=True, ocr=False)

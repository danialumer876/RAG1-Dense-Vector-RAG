"""
RAG 1 - Dense Vector RAG (a.k.a. "Naive" / Standard RAG)
========================================================

Pipeline
--------
  1. PROCESS  : load every .md / .txt / .pdf file in ./data and clean the text
  2. CHUNK    : split each document into overlapping, sentence-aware chunks
  3. INDEX    : embed every chunk with a Sentence-Transformer model and store
                the vectors + metadata in a persistent ChromaDB collection
  4. RETRIEVE : embed the user question, run cosine-similarity search, keep top-k
  5. GENERATE : put the retrieved chunks into a grounded prompt and ask an LLM
                (Groq, if GROQ_API_KEY is set) -- otherwise fall back to a fully
                local extractive answer built from the best-matching sentences.

Usage
-----
  python rag.py ingest                 # build / rebuild the vector index
  python rag.py ask "your question"    # one question
  python rag.py chat                   # interactive loop
  python rag.py demo                   # run the sample questions in demo_questions.txt
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "chroma_db"
COLLECTION = "dense_rag"
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHUNK_SIZE = 600      # characters per chunk (upper bound)
CHUNK_OVERLAP = 120   # characters repeated between neighbouring chunks


# ---------------------------------------------------------------------------
# 1. PROCESS - load and clean documents
# ---------------------------------------------------------------------------
def load_documents(folder: Path) -> list[dict]:
    """Return a list of {"source", "text"} dicts for every supported file."""
    docs = []
    for path in sorted(folder.glob("**/*")):
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            continue
        text = clean_text(text)
        if text:
            docs.append({"source": path.name, "text": text})
    return docs


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


# ---------------------------------------------------------------------------
# 2. CHUNK - sentence-aware splitting with overlap
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Greedily pack whole sentences into chunks of <= size chars, carrying an overlap."""
    chunks, current = [], ""
    for sent in split_sentences(text):
        if current and len(current) + len(sent) + 1 > size:
            chunks.append(current)
            current = current[-overlap:].split(" ", 1)[-1] if overlap else ""
        current = f"{current}\n{sent}".strip()
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# 3. INDEX - embeddings + ChromaDB
# ---------------------------------------------------------------------------
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def get_collection(reset: bool = False):
    import chromadb
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def ingest() -> None:
    docs = load_documents(DATA_DIR)
    if not docs:
        sys.exit(f"No documents found in {DATA_DIR}")
    ids, texts, metas = [], [], []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            ids.append(f"{doc['source']}::{i}")
            texts.append(chunk)
            metas.append({"source": doc["source"], "chunk": i})
    print(f"[process] {len(docs)} documents loaded")
    print(f"[chunk]   {len(texts)} chunks (size<={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    col = get_collection(reset=True)
    col.add(ids=ids, documents=texts, metadatas=metas, embeddings=embed(texts))
    print(f"[index]   stored {col.count()} vectors in ChromaDB at {INDEX_DIR.name}/ using {EMBED_MODEL}")


# ---------------------------------------------------------------------------
# 4. RETRIEVE - cosine similarity search
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    id: str
    text: str
    source: str
    score: float


def retrieve(question: str, k: int = 4) -> list[Hit]:
    col = get_collection()
    if col.count() == 0:
        sys.exit("Index is empty - run:  python rag.py ingest")
    res = col.query(query_embeddings=embed([question]), n_results=k)
    return [
        Hit(id=i, text=d, source=m["source"], score=1 - dist)   # cosine distance -> similarity
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


# ---------------------------------------------------------------------------
# 5. GENERATE - grounded answer
# ---------------------------------------------------------------------------
PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
Cite the chunk ids you used in square brackets, e.g. [01_solar_energy.md::2].
If the context does not contain the answer, say "I don't know based on the documents."

Context:
{context}

Question: {question}
Answer:"""


def generate(question: str, hits: list[Hit]) -> tuple[str, str]:
    """Return (answer, mode). mode is 'groq' or 'local-extractive'."""
    context = "\n\n".join(f"[{h.id}] {h.text}" for h in hits)
    if os.getenv("GROQ_API_KEY"):
        try:
            from groq import Groq
            client = Groq(api_key=os.environ["GROQ_API_KEY"])
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.1,
                messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
            )
            return resp.choices[0].message.content.strip(), f"groq:{GROQ_MODEL}"
        except Exception as exc:   # network/key problems -> stay usable offline
            print(f"  (Groq call failed: {exc}; using local extractive answer)")
    return extractive_answer(question, hits), "local-extractive"


def extractive_answer(question: str, hits: list[Hit], n: int = 3) -> str:
    """Offline fallback: pick the sentences most similar to the question."""
    seen, sentences = set(), []
    for h in hits:
        for s in split_sentences(h.text):
            if len(s) > 25 and not s.startswith("#") and s not in seen:   # skip headings + overlap duplicates
                seen.add(s)
                sentences.append((s, h.id))
    if not sentences:
        return "I don't know based on the documents."
    q_vec, s_vecs = embed([question])[0], embed([s for s, _ in sentences])
    scored = sorted(
        zip(sentences, (sum(a * b for a, b in zip(q_vec, v)) for v in s_vecs)),
        key=lambda x: x[1], reverse=True,
    )
    best = scored[0][1]
    keep = [x for x in scored[:n] if x[1] >= 0.75 * best]   # drop sentences much weaker than the best
    return " ".join(f"{s} [{cid}]" for (s, cid), _ in keep)


def ask(question: str, k: int = 4) -> None:
    hits = retrieve(question, k)
    print(f"\nQ: {question}")
    print("Retrieved chunks:")
    for h in hits:
        preview = h.text[:70].replace("\n", " ")
        print(f"  {h.score:.3f}  {h.id:<32} {preview}...")
    answer, mode = generate(question, hits)
    print(f"\nAnswer ({mode}):\n{answer}\n" + "-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense Vector RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=4)
    sub.add_parser("chat")
    sub.add_parser("demo")
    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest()
    elif args.cmd == "ask":
        ask(args.question, args.k)
    elif args.cmd == "demo":
        for q in (BASE_DIR / "demo_questions.txt").read_text(encoding="utf-8").splitlines():
            if q.strip():
                ask(q.strip())
    else:
        print("Type a question (empty line to quit).")
        while (q := input("> ").strip()):
            ask(q)


if __name__ == "__main__":
    main()

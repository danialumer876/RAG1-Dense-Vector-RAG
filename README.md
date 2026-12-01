# RAG 1: Dense Vector RAG (Naive / Standard RAG)

**Author:** Muhammad Danial Umer (Roll No. MSDS26063)

This is a Retrieval-Augmented Generation system built on **semantic vector search**. Documents are split into overlapping chunks and embedded with a Sentence-Transformer model. The vectors are stored in **ChromaDB**, and the system answers questions using the chunks closest to each question.

By default it runs **fully locally and offline**: it builds an extractive answer from the best-matching sentences. If you add a Groq API key, a hosted LLM writes the answer instead.

## Approach

```
data/*.md|txt|pdf
   │  1. PROCESS   load + clean text (whitespace, blank lines)
   ▼
   │  2. CHUNK     sentence-aware chunks, ≤600 chars, 120-char overlap
   ▼
   │  3. INDEX     all-MiniLM-L6-v2 embeddings (384-d, normalised) → ChromaDB (cosine, HNSW)
   ▼
question ──► 4. RETRIEVE  embed question → top-k nearest chunks (cosine similarity)
   ▼
             5. GENERATE  prompt = instructions + retrieved chunks + question
                          → Groq LLM   (if GROQ_API_KEY is set)
                          → local extractive answer (otherwise): ranks the sentences
                            of the retrieved chunks by similarity to the question
```

| Stage | Implementation in `rag.py` |
|---|---|
| Processing | `load_documents()`, `clean_text()`. Reads Markdown, text, and PDF (`pypdf`) |
| Chunking | `chunk_text()`. Packs whole sentences, never cuts mid-sentence, and keeps overlap |
| Indexing | `ingest()`. Embeds with `sentence-transformers` and stores in `chromadb.PersistentClient` |
| Retrieval | `retrieve()`. `collection.query()`, then converts cosine distance to similarity |
| Generation | `generate()`. A grounded prompt that requires chunk citations, or `extractive_answer()` |

**Document collection:** six articles on renewable energy in `data/`, covering solar, wind, storage, hydro and geothermal, grids and policy, and electric vehicles. To use your own documents, drop `.md`, `.txt`, or `.pdf` files into `data/` and run `ingest` again.

## Dependencies
- Python 3.10+
- `sentence-transformers` (embeddings)
- `chromadb` (vector database)
- `pypdf` (PDF parsing)
- `python-dotenv`
- `groq` (optional LLM)

On the first run, the embedding model (~90 MB) downloads from Hugging Face. After that, everything runs offline.

## Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # optional: put your GROQ_API_KEY in .env
```

## Run
```powershell
python rag.py ingest                                   # process + chunk + index
python rag.py ask "Why is offshore wind more productive than onshore wind?"
python rag.py demo                                     # runs demo_questions.txt
python rag.py chat                                     # interactive
```

### Example output (offline mode)
```
[process] 6 documents loaded
[chunk]   22 chunks (size<=600, overlap=120)
[index]   stored 22 vectors in ChromaDB at chroma_db/ using sentence-transformers/all-MiniLM-L6-v2

Q: What is the efficiency of monocrystalline solar panels?
Retrieved chunks:
  0.737  01_solar_energy.md::1   ...
Answer (local-extractive):
Typical commercial monocrystalline panels reach efficiencies of 20 to 23 percent, ... [01_solar_energy.md::1]
```
The full run is saved in `demo_output.txt`.

## Limitations
This is pure semantic search, so it can miss exact keywords. It also has no re-ranking, so loosely related chunks can reach the prompt. For example, *"Which storage technology is best for seasonal storage?"* returns general storage text rather than the green-hydrogen sentence. The companion project **RAG 2 (Hybrid BM25 + Dense + Re-ranking)** addresses both problems.

"""Day 1 RAG search.  Use:  python rag.py index | ask "question" | test"""
import re
import sys
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader

HERE = Path(__file__).parent
DOCS = HERE / "docs"
QUESTIONS = HERE / "questions.txt"
MODEL = "nomic-embed-text"
SIZE, OVERLAP, TOP_K = 300, 50, 5   # words, words, chunks
db = chromadb.PersistentClient(path=str(HERE / "db"))


def sections(path):
    """Yield (place, text): one per PDF page or Markdown heading."""
    if path.suffix.lower() == ".pdf":
        for number, page in enumerate(PdfReader(path).pages, 1):
            yield f"page {number}", page.extract_text() or ""
        return
    title, lines = "start", []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if path.suffix.lower() == ".md" and re.match(r"#{1,6} ", line):
            yield title, "\n".join(lines)
            title, lines = line.lstrip("# ").strip(), [line]
        else:
            lines.append(line)
    yield title, "\n".join(lines)


def chunk(text):
    """Pack paragraphs into chunks of up to SIZE words, with some overlap."""
    chunks, current = [], []
    for paragraph in re.split(r"\n\s*\n", text):
        words = paragraph.split()
        if current and len(current) + len(words) > SIZE:
            chunks.append(" ".join(current))
            current = current[-OVERLAP:]
        current += words
        while len(current) > SIZE:          # very long paragraph
            chunks.append(" ".join(current[:SIZE]))
            current = current[SIZE - OVERLAP:]
    if current:
        chunks.append(" ".join(current))
    return chunks


def embed(texts, prefix):
    resp = ollama.embed(model=MODEL, input=[prefix + t for t in texts])
    tokens = resp.get("prompt_eval_count") or 0
    return resp["embeddings"], tokens


def index():
    texts, metas = [], []
    for path in sorted(DOCS.rglob("*")):
        if path.suffix.lower() in (".pdf", ".md", ".txt"):
            for place, text in sections(path):
                if re.fullmatch(r"#{1,6} .*", text.strip()):
                    continue                # a heading with nothing under it
                for piece in chunk(text):
                    texts.append(piece)
                    metas.append({"file": path.name, "place": place})
    if not texts:
        sys.exit("No text found in docs/. Scanned PDFs have no text to read.")

    try:
        db.delete_collection("docs")        # rebuild from zero each time
    except Exception:
        pass
    store = db.create_collection("docs", embedding_function=None,
                                 configuration={"hnsw": {"space": "cosine"}})
    ids = [f"chunk-{n}" for n in range(len(texts))]
    for i in range(0, len(texts), 32):
        vecs, _ = embed(texts[i:i + 32], "search_document: ")
        store.add(
            ids=ids[i:i + 32], 
            documents=texts[i:i + 32], 
            metadatas=metas[i:i + 32],
            embeddings=vecs
        )

    print(f"Stored {len(texts)} chunks. Three samples to check by eye:")
    for n in sorted({0, len(texts) // 2, len(texts) - 1}):
        print(f"\n--- {metas[n]['file']}, {metas[n]['place']} ---\n{texts[n][:500]}")


def search(question):
    store = db.get_collection("docs", embedding_function=None)
    query_vecs, embed_tokens = embed([question], "search_query: ")
    found = store.query(
        query_embeddings=query_vecs, 
        n_results=TOP_K,
        include=["distances", "metadatas", "documents"] # ids are returned automatically
    )
    items = list(zip(
        found["distances"][0], 
        found["metadatas"][0], 
        found["documents"][0],
        found["ids"][0],
    ))
    return items, embed_tokens


def tidy(text):
    return " ".join(text.lower().split())


def test():
    stored = [tidy(d) for d in db.get_collection("docs", embedding_function=None).get()["documents"]]
    hits = total = 0
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        question, phrase = (part.strip() for part in line.split("|", 1))
        results, _ = search(question)
        best = f"best distance {results[0][0]:.3f}"
        if not phrase:
            print(f"NO ANSWER  {best}  {question}")
        elif not any(tidy(phrase) in d for d in stored):
            print(f"BAD TEST   phrase is in no chunk: {question}")
        else:
            total += 1
            rank = next((n for n, r in enumerate(results, 1) if tidy(phrase) in tidy(r[2])), None)
            hits += rank is not None
            label = f"HIT #{rank}" if rank else "MISS"
            print(f"{label:10} {best}  {question}")
    print(f"\n{hits}/{total} found in the top {TOP_K}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "index":
        index()
    elif command == "ask" and len(sys.argv) > 2:
        results, _ = search(" ".join(sys.argv[2:]))
        for n, (distance, meta, text, chunk_id) in enumerate(results, 1):
            print(f"\n#{n}  distance {distance:.3f}  {meta['file']}, {meta['place']}\n{text[:500]}")
    elif command == "test":
        test()
    else:
        print(__doc__)

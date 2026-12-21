#!/usr/bin/env python3
"""docqa: local, private Q&A over your documents (RAG with FAISS + Ollama).

Self-contained on purpose: skill runners may run each script alone.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

__version__ = "0.2.0"


# Config
DEFAULT_INDEX = os.environ.get("DOCQA_INDEX", ".docqa_index")
DEFAULT_EMBED_MODEL = os.environ.get("DOCQA_EMBED_MODEL", "ollama:nomic-embed-text")
DEFAULT_LLM = os.environ.get("DOCQA_MODEL", "llama3")
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not DEFAULT_OLLAMA_URL.startswith("http"):
    DEFAULT_OLLAMA_URL = "http://" + DEFAULT_OLLAMA_URL
INDEX_FILE, CHUNKS_FILE, META_FILE = "index.faiss", "chunks.jsonl", "meta.json"
FORMAT_VERSION = 1

PROMPT = """You are a careful assistant. Answer the question using ONLY the
numbered context passages below. Cite passages like [1] or [2]. If the answer
is not in the context, say "I could not find this in the documents."

Context:
{context}

Question: {question}
Answer:"""


MAP_PROMPT = """Summarize these passages from {source} as short bullet points.
End each point with its page tag, e.g. (p.3). Use only the passages.

{text}

Bullet points:"""

REDUCE_PROMPT = """Write a summary of {source} in at most {words} words, using
only the notes below. Start with one sentence on the main topic, then the key
points as bullets. Keep the page tags, e.g. (p.3).

{text}

Summary:"""


class DocQAError(Exception):
    """Shown to the user without a traceback."""


# Loaders: each returns a list of (text, metadata) "pages"
def load_pdf(path):
    from pypdf import PdfReader
    return [(pg.extract_text() or "", {"page": i})
            for i, pg in enumerate(PdfReader(str(path)).pages, 1)]


def load_docx(path):
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs] + [
        " | ".join(c.text.strip() for c in r.cells) for t in d.tables for r in t.rows]
    return [("\n".join(parts), {})]


def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        return [("\n".join(f"{k}: {v}" for k, v in row.items() if k), {"row": i})
                for i, row in enumerate(csv.DictReader(f), 1)]


def load_text(path):
    return [(path.read_text(encoding="utf-8", errors="replace"), {})]


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".csv": load_csv,
           ".txt": load_text, ".md": load_text}
SUPPORTED = set(LOADERS)


def collect_files(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*")
                            if f.is_file() and f.suffix.lower() in SUPPORTED
                            and not any(part.startswith(".") for part in f.relative_to(p).parts))
        elif p.is_file():
            files.append(p)
        else:
            raise DocQAError(f"Path not found: {p}")
    return files


def source_name(path, absolute=False):
    if not absolute:
        try:
            return os.path.relpath(path)
        except ValueError:  # other drive on Windows
            pass
    return str(path.resolve())


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split_pages(pages, source, chunk_size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    split = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return [{"text": t, "source": source, **meta}
            for text, meta in pages for t in split.split_text(text) if t.strip()]


# Embeddings
class HashEmbeddings:
    """Bag-of-words hashing embedder. TEST USE ONLY (offline smoke test)."""

    def embed_query(self, text):
        v = [0.0] * 256
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
        return v

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def get_embeddings(model_name: str):
    if model_name == "hash":
        return HashEmbeddings()
    try:
        if model_name.startswith("ollama:"):
            from langchain_ollama import OllamaEmbeddings
            return OllamaEmbeddings(model=model_name[7:], base_url=DEFAULT_OLLAMA_URL)
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as e:
        raise DocQAError(f"Missing package {e.name}; run `pip install -r requirements.txt`") from e
    return HuggingFaceEmbeddings(model_name=model_name)


def embed(fn, arg):
    try:
        return fn(arg)
    except Exception as e:
        raise DocQAError(f"Embedding failed ({e}). Run `ollama serve` and "
                         "`ollama pull nomic-embed-text`; see `doctor`.") from e


def to_matrix(vectors):
    import numpy as np
    m = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms  # unit vectors: inner product == cosine


# Index: FAISS vectors + JSONL chunks + JSON meta (no pickle)
@dataclass
class Store:
    path: Path
    meta: dict = field(default_factory=dict)
    chunks: list = field(default_factory=list)
    index: object = None

    @property
    def exists(self):
        return (self.path / META_FILE).exists()

    @classmethod
    def open(cls, path):
        s = cls(Path(path))
        if not s.exists:
            return s
        import faiss
        s.meta = json.loads((s.path / META_FILE).read_text(encoding="utf-8"))
        if s.meta.get("format_version") != FORMAT_VERSION:
            raise DocQAError(f"Index at {s.path} has an unknown format; run `reset`.")
        with open(s.path / CHUNKS_FILE, encoding="utf-8") as f:
            s.chunks = [json.loads(line) for line in f if line.strip()]
        s.index = faiss.read_index(str(s.path / INDEX_FILE))
        if s.index.ntotal != len(s.chunks):
            raise DocQAError(f"Index at {s.path} is inconsistent; run `reset` and re-ingest.")
        return s

    def require(self):
        if not self.exists or not self.chunks:
            raise DocQAError(f"No documents indexed at {self.path}. "
                             "Run: docqa.py ingest <files or folders>")

    def add(self, vectors, chunks):
        import faiss
        m = to_matrix(vectors)
        if self.index is None:
            self.index = faiss.IndexFlatIP(m.shape[1])
        self.index.add(m)
        self.chunks += chunks

    def remove_source(self, source):
        keep = [i for i, c in enumerate(self.chunks) if c["source"] != source]
        if len(keep) == len(self.chunks):
            return
        import faiss
        import numpy as np
        vecs = self.index.reconstruct_n(0, self.index.ntotal)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        if keep:
            self.index.add(np.ascontiguousarray(vecs[keep]))
        self.chunks = [self.chunks[i] for i in keep]
        self.meta.get("files", {}).pop(source, None)

    def save(self):
        import faiss
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = {n: self.path / (n + ".tmp") for n in (INDEX_FILE, CHUNKS_FILE, META_FILE)}
        faiss.write_index(self.index, str(tmp[INDEX_FILE]))
        tmp[CHUNKS_FILE].write_text("".join(json.dumps(c, ensure_ascii=False) + "\n"
                                            for c in self.chunks), encoding="utf-8")
        tmp[META_FILE].write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        for n, t in tmp.items():  # meta goes last, so a crash leaves no valid half-index
            os.replace(t, self.path / n)

    def search(self, embeddings, query, k):
        self.require()
        q = to_matrix([embed(embeddings.embed_query, query)])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [dict(self.chunks[i], score=round(float(s), 4))
                for s, i in zip(scores[0], ids[0]) if i >= 0]


def loc(c):
    return f"p.{c['page']}" if "page" in c else f"row {c['row']}" if "row" in c else ""


def cite(c):
    return f"{c['source']} {loc(c)}".strip()


def opened(args):
    store = Store.open(args.index)
    store.require()
    return store, get_embeddings(store.meta["embed_model"])


# Commands
def cmd_ingest(args):
    store = Store.open(args.index)
    model = store.meta.get("embed_model") or args.embed_model or DEFAULT_EMBED_MODEL
    if args.embed_model and args.embed_model != model:
        raise DocQAError(f"This index uses embedding model '{model}'. "
                         "Use the same model, or `reset` first.")
    store.meta.setdefault("format_version", FORMAT_VERSION)
    store.meta.setdefault("embed_model", model)
    store.meta.setdefault("files", {})
    embeddings = get_embeddings(model)

    report = {"added": [], "skipped": [], "updated": [], "failed": []}
    for path in collect_files(args.paths):
        source = source_name(path, args.absolute)
        ext = path.suffix.lower()
        if ext not in LOADERS:
            report["failed"].append({"file": source, "error": f"unsupported type {ext}"})
            continue
        digest = sha256(path)
        known = store.meta["files"].get(source)
        if known and known["sha256"] == digest and not args.force:
            report["skipped"].append(source)
            continue
        try:
            chunks = split_pages(LOADERS[ext](path), source, args.chunk_size, args.chunk_overlap)
            if not chunks:
                raise ValueError("no extractable text (scanned PDF? no OCR)")
        except Exception as e:
            report["failed"].append({"file": source, "error": str(e)})
            continue
        if known:
            store.remove_source(source)
        store.add(embed(embeddings.embed_documents, [c["text"] for c in chunks]), chunks)
        store.meta["files"][source] = {"sha256": digest, "chunks": len(chunks)}
        report["updated" if known else "added"].append(source)
        log(args, f"indexed {source}: {len(chunks)} chunks")

    if report["added"] or report["updated"]:
        store.save()
    report["total_chunks"] = len(store.chunks)
    if args.json:
        emit(report)
    else:
        print(", ".join(f"{k} {len(v)}" for k, v in report.items() if k != "total_chunks")
              + f". Index holds {len(store.chunks)} chunks in {args.index}")
        for f in report["failed"]:
            print(f"  FAILED {f['file']}: {f['error']}", file=sys.stderr)
    return 1 if report["failed"] else 0


def cmd_search(args):
    store, emb = opened(args)
    hits = store.search(emb, args.query, args.k)
    if args.json:
        emit({"query": args.query, "results": hits})
        return 0
    for n, h in enumerate(hits, 1):
        print(f"[{n}] {cite(h)}  (score {h['score']})\n{h['text'].strip()}\n")
    return 0


def call_llm(prompt, args):
    if args.model == "fake":  # TEST USE ONLY
        return "FAKE ANSWER based on [1]."
    from langchain_ollama import OllamaLLM
    llm = OllamaLLM(model=args.model, base_url=args.ollama_url, temperature=0, num_ctx=8192)
    try:
        return llm.invoke(prompt)
    except Exception as e:
        raise DocQAError(f"Ollama call failed ({e}). Run `ollama serve` and "
                         f"`ollama pull {args.model}`; see `doctor`.") from e


def cmd_ask(args):
    store, emb = opened(args)
    hits = store.search(emb, args.question, args.k)
    context = "\n\n".join(f"[{n}] ({cite(h)})\n{h['text'].strip()}"
                          for n, h in enumerate(hits, 1))
    answer = call_llm(PROMPT.format(context=context, question=args.question), args).strip()
    sources = [{"n": n, **{k: h.get(k) for k in ("source", "page", "row", "score")}}
               for n, h in enumerate(hits, 1)]
    if args.json:
        emit({"question": args.question, "answer": answer, "model": args.model,
              "sources": sources})
        return 0
    print(answer)
    print("\nSources:")
    for n, h in enumerate(hits, 1):
        print(f"  [{n}] {cite(h)}  (score {h['score']})")
    return 0


def batches(texts, size):
    out, cur = [], ""
    for t in texts:
        if cur and len(cur) + len(t) > size:
            out.append(cur)
            cur = ""
        cur += t + "\n\n"
    return out + [cur] if cur else out


def cmd_summarize(args):
    store = Store.open(args.index)
    store.require()
    names = list(dict.fromkeys(c["source"] for c in store.chunks))
    q = args.file.lower()
    found = [n for n in names if n.lower() == q] or [
        n for n in names if q in re.split(r"[\\/]", n)[-1].lower()]
    if len(found) != 1:
        raise DocQAError(f"{len(found)} indexed files match: {', '.join(found or names)}")
    src = found[0]
    chunks = [c for c in store.chunks if c["source"] == src]
    parts = batches([f"({loc(c)}) {c['text'].strip()}" for c in chunks], args.batch_chars)
    calls = 0
    while len(parts) > 1:  # map step, repeated until the notes fit one prompt
        notes = []
        for i, part in enumerate(parts, 1):
            log(args, f"summarizing part {i}/{len(parts)}")
            notes.append(call_llm(MAP_PROMPT.format(source=src, text=part), args).strip())
        calls += len(parts)
        parts = batches(notes, args.batch_chars)
    summary = call_llm(REDUCE_PROMPT.format(source=src, words=args.words, text=parts[0]),
                       args).strip()
    pages = sorted({c["page"] for c in chunks if "page" in c})
    pages = f"{pages[0]}-{pages[-1]}" if pages else None
    if args.json:
        emit({"summary": summary, "file": src, "pages": pages, "chunks": len(chunks),
              "model_calls": calls + 1})
    else:
        print(f"{summary}\n\nCovered: {src}, pages {pages or '-'}, {len(chunks)} chunks")
    return 0


def cmd_info(args):
    store = Store.open(args.index)
    info = {"index": str(store.path), "exists": store.exists,
            "embed_model": store.meta.get("embed_model"),
            "total_chunks": len(store.chunks),
            "files": {k: v["chunks"] for k, v in store.meta.get("files", {}).items()}}
    if args.json:
        emit(info)
    elif not store.exists:
        print(f"No index at {store.path}.")
    else:
        print(f"Index: {store.path} ({info['embed_model']}, {len(store.chunks)} chunks)")
        for name, n in info["files"].items():
            print(f"  {name}  ({n} chunks)")
    return 0


def cmd_reset(args):
    path = Path(args.index)
    if not path.exists():
        print(f"Nothing to reset at {path}.")
        return 0
    if not (path / META_FILE).exists():  # never rm -rf an arbitrary folder
        raise DocQAError(f"{path} is not a docqa index; not deleting it.")
    if not args.yes:
        raise DocQAError(f"This deletes {path}. Add --yes to confirm.")
    shutil.rmtree(path)
    print(f"Deleted index {path}.")
    return 0


def cmd_doctor(args):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    try:
        store = Store.open(args.index)
        check("index", True, f"{len(store.chunks)} chunks at {store.path}" if store.exists
              else f"none yet at {store.path} (run ingest)")
    except DocQAError as e:
        store = Store(Path(args.index))
        check("index", False, str(e))
    embed = store.meta.get("embed_model", DEFAULT_EMBED_MODEL)
    check("python >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0])
    pkgs = "faiss-cpu numpy pypdf python-docx langchain-text-splitters langchain-ollama"
    if not embed.startswith("ollama:") and embed != "hash":
        pkgs += " langchain-huggingface sentence-transformers"
    for pkg in pkgs.split():
        try:
            __import__({"faiss-cpu": "faiss", "python-docx": "docx"}.get(pkg, pkg).replace("-", "_"))
            check(f"package {pkg}", True)
        except Exception as e:
            check(f"package {pkg}", False, f"pip install {pkg} ({type(e).__name__})")
    try:
        import ollama
        models = [m.model for m in ollama.Client(host=args.ollama_url, timeout=3).list().models]
        check("ollama server", True, args.ollama_url)
        wanted = [args.model] + ([embed[7:]] if embed.startswith("ollama:") else [])
        for w in wanted:
            have = any(m == w or m.split(":")[0] == w for m in models)
            check(f"ollama model '{w}'", have, "" if have else f"run: ollama pull {w}")
    except Exception as e:
        check("ollama server", False, f"{args.ollama_url} unreachable ({e}); start it with `ollama serve`")
    if args.json:
        emit({"ok": all(c["ok"] for c in checks), "checks": checks})
    else:
        for c in checks:
            print(f"[{'OK' if c['ok'] else 'FAIL'}] {c['check']}" +
                  (f": {c['detail']}" if c["detail"] else ""))
    return 0 if all(c["ok"] for c in checks) else 1


# CLI
def emit(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def log(args, msg):
    if not args.quiet:
        print(msg, file=sys.stderr)


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index", default=DEFAULT_INDEX, help="index folder (env DOCQA_INDEX)")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    common.add_argument("-q", "--quiet", action="store_true", help="no progress logs")
    llm = argparse.ArgumentParser(add_help=False)
    llm.add_argument("--model", default=DEFAULT_LLM, help="Ollama model (env DOCQA_MODEL)")
    llm.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="env OLLAMA_HOST")

    p = argparse.ArgumentParser(prog="docqa.py", description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def cmd(name, func, text, uses_llm=False):
        s = sub.add_parser(name, parents=[common, llm] if uses_llm else [common], help=text)
        s.set_defaults(func=func)
        return s

    s = cmd("ingest", cmd_ingest, "add files or folders to the index")
    s.add_argument("paths", nargs="+", help=" ".join(sorted(SUPPORTED)))
    s.add_argument("--embed-model", help=f"for a new index (default {DEFAULT_EMBED_MODEL})")
    s.add_argument("--chunk-size", type=int, default=500)
    s.add_argument("--chunk-overlap", type=int, default=50)
    s.add_argument("--force", action="store_true", help="re-index unchanged files")
    s.add_argument("--absolute", action="store_true", help="store absolute paths")
    s = cmd("ask", cmd_ask, "answer a question with sources", True)
    s.add_argument("question")
    s.add_argument("-k", type=int, default=4, help="passages to use")
    s = cmd("summarize", cmd_summarize, "summarize one indexed file", True)
    s.add_argument("file", help="indexed file path or part of its name")
    s.add_argument("--words", type=int, default=250)
    s.add_argument("--batch-chars", type=int, default=6000, help="text per model call")
    s = cmd("search", cmd_search, "show the best-matching passages")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=4)
    cmd("info", cmd_info, "show what is indexed")
    cmd("reset", cmd_reset, "delete the index").add_argument("--yes", action="store_true")
    cmd("doctor", cmd_doctor, "check the environment", True)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DocQAError as e:
        if getattr(args, "json", False):
            emit({"error": str(e)})
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

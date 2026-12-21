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

__version__ = "0.1.0"


# Config
DEFAULT_INDEX = os.environ.get("DOCQA_INDEX", ".docqa_index")
DEFAULT_EMBED_MODEL = os.environ.get("DOCQA_EMBED_MODEL", "ollama:nomic-embed-text")
DEFAULT_LLM = os.environ.get("DOCQA_MODEL", "llama3")
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not DEFAULT_OLLAMA_URL.startswith("http"):
    DEFAULT_OLLAMA_URL = "http://" + DEFAULT_OLLAMA_URL
SUPPORTED = {".pdf", ".docx", ".csv", ".txt", ".md"}
INDEX_FILE, CHUNKS_FILE, META_FILE = "index.faiss", "chunks.jsonl", "meta.json"
FORMAT_VERSION = 1

PROMPT = """You are a careful assistant. Answer the question using ONLY the
numbered context passages below. Cite passages like [1] or [2]. If the answer
is not in the context, say "I could not find this in the documents."

Context:
{context}

Question: {question}
Answer:"""


class DocQAError(Exception):
    """An error with a message meant for the user (no traceback)."""


# Loaders: each returns a list of (text, metadata) "pages"
def load_pdf(path: Path):
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [((page.extract_text() or ""), {"page": i})
            for i, page in enumerate(reader.pages, start=1)]


def load_docx(path: Path):
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return [("\n".join(parts), {})]


def load_csv(path: Path):
    out = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            text = "\n".join(f"{k}: {v}" for k, v in row.items() if k)
            out.append((text, {"row": i}))
    return out


def load_text(path: Path):
    return [(path.read_text(encoding="utf-8", errors="replace"), {})]


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".csv": load_csv,
           ".txt": load_text, ".md": load_text}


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


def source_name(path: Path, absolute=False) -> str:
    if not absolute:
        try:
            return os.path.relpath(path)
        except ValueError:  # other drive on Windows
            pass
    return str(path.resolve())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_pages(pages, source, chunk_size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                              chunk_overlap=overlap)
    chunks = []
    for text, meta in pages:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append({"text": piece, "source": source, **meta})
    return chunks


# Embeddings
class HashEmbeddings:
    """Bag-of-words hashing embedder. TEST USE ONLY (offline smoke test)."""

    def __init__(self, dim=256):
        self.dim = dim

    def _one(self, text):
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._one(t) for t in texts]

    def embed_query(self, text):
        return self._one(text)


def get_embeddings(model_name: str):
    """'hash' (tests), 'ollama:<model>' (local Ollama), else a Hugging Face model."""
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
        raise DocQAError(f"Embedding failed ({e}). For Ollama embeddings run `ollama serve` "
                         "and `ollama pull nomic-embed-text`; see `doctor`.") from e


def to_matrix(vectors):
    import numpy as np
    m = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms  # unit vectors, so inner product == cosine similarity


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
        tmp = {name: self.path / (name + ".tmp")
               for name in (INDEX_FILE, CHUNKS_FILE, META_FILE)}
        faiss.write_index(self.index, str(tmp[INDEX_FILE]))
        with open(tmp[CHUNKS_FILE], "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        tmp[META_FILE].write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        for name, t in tmp.items():  # meta last, so a crash leaves no "valid" half-index
            if name != META_FILE:
                os.replace(t, self.path / name)
        os.replace(tmp[META_FILE], self.path / META_FILE)

    def search(self, embeddings, query, k):
        self.require()
        q = to_matrix([embed(embeddings.embed_query, query)])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [dict(self.chunks[i], score=round(float(s), 4))
                for s, i in zip(scores[0], ids[0]) if i >= 0]


def cite(c):
    loc = (f" p.{c['page']}" if "page" in c else
           f" row {c['row']}" if "row" in c else "")
    return f"{c['source']}{loc}"


# Commands
def cmd_ingest(args):
    store = Store.open(args.index)
    model = store.meta.get("embed_model") or args.embed_model
    if store.exists and args.embed_model_given and args.embed_model != model:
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
            chunks = split_pages(LOADERS[ext](path), source,
                                 args.chunk_size, args.chunk_overlap)
        except Exception as e:
            report["failed"].append({"file": source, "error": str(e)})
            continue
        if not chunks:
            report["failed"].append({"file": source, "error": "no extractable text "
                                     "(scanned PDF? OCR is not supported)"})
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
        print(f"Added {len(report['added'])}, updated {len(report['updated'])}, "
              f"skipped {len(report['skipped'])} unchanged, failed {len(report['failed'])}. "
              f"Index now holds {len(store.chunks)} chunks in {args.index}")
        for f in report["failed"]:
            print(f"  FAILED {f['file']}: {f['error']}", file=sys.stderr)
    return 1 if report["failed"] and not (report["added"] or report["updated"]
                                          or report["skipped"]) else 0


def cmd_search(args):
    store = Store.open(args.index)
    store.require()
    hits = store.search(get_embeddings(store.meta["embed_model"]), args.query, args.k)
    if args.json:
        emit({"query": args.query, "results": hits})
        return 0
    for n, h in enumerate(hits, 1):
        print(f"[{n}] {cite(h)}  (score {h['score']})\n{h['text'].strip()}\n")
    return 0


def call_llm(prompt, args):
    if args.model == "fake":  # TEST USE ONLY
        return "FAKE ANSWER based on [1]."
    try:
        from langchain_ollama import OllamaLLM
    except ImportError as e:
        raise DocQAError("Missing package langchain-ollama; run "
                         "`pip install -r requirements.txt`") from e
    llm = OllamaLLM(model=args.model, base_url=args.ollama_url, temperature=0)
    try:
        return llm.invoke(prompt)
    except Exception as e:
        raise DocQAError(f"Ollama call failed ({e}). Is `ollama serve` running and "
                         f"is the model pulled (`ollama pull {args.model}`)? "
                         "Run `docqa.py doctor` to check.") from e


def cmd_ask(args):
    store = Store.open(args.index)
    store.require()
    hits = store.search(get_embeddings(store.meta["embed_model"]), args.question, args.k)
    context = "\n\n".join(f"[{n}] ({cite(h)})\n{h['text'].strip()}"
                          for n, h in enumerate(hits, 1))
    answer = call_llm(PROMPT.format(context=context, question=args.question), args).strip()
    sources = [{"n": n, "source": h["source"], "page": h.get("page"),
                "row": h.get("row"), "score": h["score"]}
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
        print(f"Index: {store.path}\nEmbedding model: {info['embed_model']}\n"
              f"Files: {len(info['files'])}, chunks: {info['total_chunks']}")
        for name, n in info["files"].items():
            print(f"  {name}  ({n} chunks)")
    return 0


def cmd_reset(args):
    path = Path(args.index)
    if not path.exists():
        print(f"Nothing to reset at {path}.")
        return 0
    if not (path / META_FILE).exists():  # safety: never rm -rf an arbitrary folder
        raise DocQAError(f"{path} does not look like a docqa index; refusing to delete it.")
    if not args.yes:
        raise DocQAError(f"This deletes {path}. Re-run with --yes to confirm.")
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
    pkgs = [("faiss", "faiss-cpu"), ("numpy", "numpy"), ("pypdf", "pypdf"),
            ("docx", "python-docx"), ("langchain_text_splitters", "langchain-text-splitters"),
            ("langchain_ollama", "langchain-ollama")]
    if not embed.startswith("ollama:") and embed != "hash":
        pkgs += [("langchain_huggingface", "langchain-huggingface"),
                 ("sentence_transformers", "sentence-transformers")]
    for mod, pkg in pkgs:
        try:
            __import__(mod)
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
    common.add_argument("--index", default=DEFAULT_INDEX,
                        help="index folder (default: %(default)s, env DOCQA_INDEX)")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    common.add_argument("-q", "--quiet", action="store_true", help="no progress logs")

    llm = argparse.ArgumentParser(add_help=False)
    llm.add_argument("--model", default=DEFAULT_LLM,
                     help="Ollama model (default: %(default)s, env DOCQA_MODEL)")
    llm.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL,
                     help="Ollama server (default: %(default)s, env OLLAMA_HOST)")

    p = argparse.ArgumentParser(prog="docqa.py", description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", parents=[common], help="add files or folders to the index")
    s.add_argument("paths", nargs="+", help=f"files or folders ({', '.join(sorted(SUPPORTED))})")
    s.add_argument("--embed-model", default=None,
                   help=f"embedding model for a NEW index (default: {DEFAULT_EMBED_MODEL})")
    s.add_argument("--chunk-size", type=int, default=500)
    s.add_argument("--chunk-overlap", type=int, default=50)
    s.add_argument("--force", action="store_true", help="re-index files even if unchanged")
    s.add_argument("--absolute", action="store_true", help="store absolute paths as sources")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("ask", parents=[common, llm], help="answer a question with sources")
    s.add_argument("question")
    s.add_argument("-k", type=int, default=4, help="passages to retrieve (default 4)")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("search", parents=[common], help="show the best-matching passages")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=4)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("info", parents=[common], help="show what is indexed")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("reset", parents=[common], help="delete the index")
    s.add_argument("--yes", action="store_true", help="confirm deletion")
    s.set_defaults(func=cmd_reset)

    s = sub.add_parser("doctor", parents=[common, llm], help="check the environment")
    s.set_defaults(func=cmd_doctor)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.cmd == "ingest":
        args.embed_model_given = args.embed_model is not None
        args.embed_model = args.embed_model or DEFAULT_EMBED_MODEL
    try:
        return args.func(args)
    except DocQAError as e:
        if getattr(args, "json", False):
            emit({"error": str(e)})
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

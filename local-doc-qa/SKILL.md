---
name: local-doc-qa
description: >-
  Use when the user asks to search, query, summarise or "chat with" their own
  PDF, DOCX, CSV, TXT or Markdown files, wants answers with sources from files
  on disk, or needs document Q&A that stays private. Answers with page-level
  citations, fully offline, using a local FAISS index and a local Ollama model.
version: 0.2.0
summary: Private, offline Q&A over your PDFs, DOCX and CSVs, with cited sources.
tags: [rag, ollama, faiss, local-llm, document-qa, pdf, offline, privacy]
keywords: [retrieval augmented generation, semantic search, chat with pdf, llama3]
license: MIT
compatibility: Works with any agent that can run shell commands (Claude Code, Codex, Gemini CLI, Cursor, local LLM agents). Requires Python 3.11+, the packages in requirements.txt, and a local Ollama server with an LLM and nomic-embed-text pulled.
metadata:
  author: Swayam0804
---

# Local document Q&A

`scripts/docqa.py` is one self-contained CLI. Documents and the index never
leave this machine. Embeddings and answers both come from the local Ollama
server, so no cloud service or API key is involved.

Every command accepts `--index DIR` (default `./.docqa_index`) and `--json` for machine-readable output.
Prefer `--json` when you will parse the result.

## Workflow

1. **Check the setup** (first use, or when something fails):
   `python scripts/docqa.py doctor`
   If packages are missing, tell the user to run `pip install -r requirements.txt`.
   If Ollama is down or the model is missing, tell them to run `ollama serve` /
   `ollama pull llama3` and `ollama pull nomic-embed-text`. Do not install software yourself without asking.
2. **Index the documents** the user names (files or folders, recursive):
   `python scripts/docqa.py ingest path/to/file.pdf path/to/folder`
   Ingest *adds* to the index. Unchanged files are skipped and changed files are
   re-indexed, so it is safe to re-run.
3. **Answer the question**, choosing one route:
   - **Whole-document questions** (summarize it, main topic, overview, key
     points, "what is this file about"): `python scripts/docqa.py summarize
     "<file name or part of it>" --json`. It reads every chunk of that one file
     (map-reduce with the local model) and returns `summary` with page tags, plus
     `file`, `pages` and `chunks`. Run `info` first if you need the exact name.
     Search-based `ask` only sees a few passages, so it misses these questions.
   - **Specific questions:** `python scripts/docqa.py ask "question" --json` asks the local Ollama model
     and returns `answer` plus `sources` (file, page or row, score).
   - `python scripts/docqa.py search "question" -k 5 --json` returns the best
     passages only. Use this when Ollama is not available, or when you would
     rather write the answer yourself from the passages.
4. **Cite sources** in your reply as `file p.N` (PDF) or `file row N` (CSV),
   taken from the output. Never cite a passage that was not returned.

## Other commands

- `info` lists indexed files, chunk counts and the embedding model.
- `reset --yes` deletes the index. Only run it when the user asks to start over.

## Options worth knowing

| Option | Command | Default |
| --- | --- | --- |
| `--model NAME` | ask, summarize, doctor | `llama3` (env `DOCQA_MODEL`) |
| `--words N` | summarize | 250 |
| `--batch-chars N` | summarize | 6000 characters per model call |
| `-k N` | ask, search | 4 |
| `--embed-model NAME` | ingest (new index only) | `ollama:nomic-embed-text` (env `DOCQA_EMBED_MODEL`); a Hugging Face model name also works after `pip install -r requirements-hf.txt` |
| `--chunk-size`, `--chunk-overlap` | ingest | 500, 50 |
| `--force` | ingest | re-index even unchanged files |

The embedding model is fixed when an index is created. To switch models, run
`reset --yes` and ingest again.

## Edge cases

- Exit code 2 means a user-facing error; the message (or `{"error": ...}` with
  `--json`) says what to do. Relay it rather than retrying blindly.
- Scanned PDFs without a text layer produce "no extractable text". OCR is not
  supported.
- If `ask` answers "I could not find this in the documents" and the question is
  about a whole file, use `summarize`. Otherwise run `search` with a larger `-k`
  or a rephrased query before telling the user it is absent.
- `summarize` takes one model call per ~6,000 characters, so a long PDF can
  take a few minutes on a CPU. Tell the user before you start one.
- If `summarize` says several files match, pick one from the list it prints.
- Answers come only from indexed text, so check `info` if a file seems ignored.

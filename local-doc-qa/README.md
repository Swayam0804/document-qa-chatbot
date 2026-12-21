# local-doc-qa

[![skill tests](https://github.com/Swayam0804/document-qa-chatbot/actions/workflows/skill-tests.yml/badge.svg)](https://github.com/Swayam0804/document-qa-chatbot/actions/workflows/skill-tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-green.svg)

Ask questions about your own PDFs, Word files, CSVs and notes, and get answers
with the file and page they came from. Everything runs on your machine: a FAISS
index on disk, and embeddings plus answers from a local Ollama model. No API
keys, no cloud.

It works as a plain CLI, and as an agent skill (`SKILL.md`) for any agent that
can run shell commands: Claude Code, Codex, Gemini CLI, Cursor, or an agent on
a local LLM.

<!-- Demo GIF: record ~20 s of `ingest` then `ask` in a terminal (e.g. with
     asciinema + agg, or ScreenToGif on Windows), save as docs/demo.gif -->
![demo](docs/demo.gif)

## Quickstart (5 minutes)

1. Install [Ollama](https://ollama.com/download) and pull two models:
   ```bash
   ollama pull llama3            # answers (any Ollama chat model works)
   ollama pull nomic-embed-text  # embeddings
   ```
2. Install the Python packages (Python 3.11+, no PyTorch needed):
   ```bash
   cd local-doc-qa
   pip install -r requirements.txt
   python scripts/docqa.py doctor
   ```
3. Index some documents and ask a question:
   ```bash
   python scripts/docqa.py ingest ~/Documents/handbook.pdf ~/Documents/policies/
   python scripts/docqa.py ask "How many days of leave do new joiners get?"
   ```

Example output (illustrative):

```
New joiners get 18 days of paid leave per year, pro-rated in the first year [1].

Sources:
  [1] handbook.pdf p.14  (score 0.71)
  [2] policies/leave.docx  (score 0.64)
```

For questions about a whole document, such as its main topic or an overview,
use `summarize`. `ask` only sees the few best-matching passages:

```bash
python scripts/docqa.py summarize "LECTURE 3"    # file name or part of it
python scripts/docqa.py summarize handbook --words 150 --json
```

`summarize` sends the file to the model in parts of about 6,000 characters,
takes notes on each part, and then combines the notes into one summary that
keeps page tags such as `(p.4)`.

## Use it from an AI agent

- **Claude Code:** copy the `local-doc-qa` folder to `~/.claude/skills/` (or
  `.claude/skills/` in a project). Then ask "what does my handbook say about leave?".
- **Other skill-aware agents:** put the folder wherever the agent loads skills
  from. `SKILL.md` follows the open [Agent Skills](https://agentskills.io) format.
- **Any other agent or local LLM:** tell it to run `python scripts/docqa.py search
  "<question>" --json` and answer from the returned passages, or `ask --json`
  for a ready answer with sources.

## Features

- PDF (with page numbers), DOCX (paragraphs and tables), CSV (with row numbers), TXT and Markdown.
- Incremental indexing: new files are added, unchanged files are skipped by SHA-256, changed files are re-indexed.
- Every answer lists its sources, so you can check it.
- `summarize` covers a whole file, for overview and "main topic" questions.
- `--json` on every command for scripts and agents.
- `search` returns passages without calling an LLM, so an agent can write the answer itself.
- `doctor` checks packages, the Ollama server, both models and the index.
- No pickle: the index is `index.faiss` + `chunks.jsonl` + `meta.json`, written atomically.
- 6 dependencies, one self-contained script under 20 KB.

## Commands

| Command | What it does |
| --- | --- |
| `ingest PATH...` | Add files or folders to the index |
| `ask "QUESTION"` | Retrieve passages and answer with the local LLM, with sources |
| `summarize FILE` | Summarize one whole indexed file (map-reduce), with page tags |
| `search "QUERY"` | Show the best-matching passages and scores |
| `info` | List indexed files and the embedding model |
| `reset --yes` | Delete the index |
| `doctor` | Check the environment |

Shared options: `--index DIR` (default `./.docqa_index`, env `DOCQA_INDEX`),
`--json`, `-q`. Environment variables: `DOCQA_MODEL`, `DOCQA_EMBED_MODEL`, `OLLAMA_HOST`.

To use a Hugging Face embedding model instead of Ollama, run
`pip install -r requirements-hf.txt` and ingest into a new index with
`--embed-model sentence-transformers/all-MiniLM-L6-v2`.

## Benchmark

`bench/` has a 6-document test corpus (fictional handbook, offer letter,
product spec, security policy, quarterly report and staff CSV) and 20
questions with the expected file and fact.

```bash
python bench/bench.py            # full run: retrieval + answers (needs Ollama)
python bench/bench.py --no-llm   # retrieval only, fast
```

It reports retrieval hit@1, hit@4 and MRR, how often the right file is cited,
how often the answer contains the expected fact, and the median answer time,
and saves per-question details to `bench/results.json`.

| Metric | nomic-embed-text + llama3 | Keyword-hash baseline |
| --- | --- | --- |
| Retrieval hit@1 | _run bench.py_ | 12/20 (60%) |
| Retrieval hit@4 | _run bench.py_ | 19/20 (95%) |
| Retrieval MRR | _run bench.py_ | 0.76 |
| Correct file cited | _run bench.py_ | n/a |
| Answer contains expected fact | _run bench.py_ | n/a |
| Median answer time | _run bench.py_ | n/a |

The baseline row uses the test-only hashing embedder (`--embed-model hash`), so it
shows what plain keyword overlap achieves without a neural model.

## How it works

1. Load each file into text "pages" (PDF page, CSV row, or whole file).
2. Split into 500-character chunks with 50 overlap (`RecursiveCharacterTextSplitter`).
3. Embed with Ollama `nomic-embed-text`, normalise, and store in a FAISS inner-product index (cosine similarity).
4. For a question, retrieve the top `k` chunks, number them, and prompt the Ollama model to answer only from them and cite `[n]`.

## Tests

```bash
python tests/smoke_test.py
```

The smoke test runs offline in a few seconds, and GitHub Actions runs it on
Linux, macOS and Windows on every push. It uses the test-only hashing embedder
and a fake LLM, and it generates a small PDF and DOCX at run time. That way it
checks the real loaders, the on-disk index, incremental ingest, citations and
reset without downloading any models.

## Limitations

- No OCR, so scanned PDFs without a text layer are skipped with a message.
- One embedding model per index. Run `reset` to change it.
- `IndexFlatIP` is exact search. That's fine up to hundreds of thousands of chunks.

## Origin

This project started as a Flask web app with the same RAG pipeline. That app is
still at the root of this repository. The skill fixes its main limits: each
upload replaced the index, answers had no sources, and the index was loaded
with pickle.

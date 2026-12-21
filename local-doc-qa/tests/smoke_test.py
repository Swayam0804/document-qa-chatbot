#!/usr/bin/env python3
"""Offline smoke test for scripts/docqa.py.

Uses the test-only 'hash' embedder and the 'fake' LLM, so it needs no model
downloads and no Ollama server. It still exercises the real loaders, the FAISS
index on disk, incremental ingest, search, ask with sources, info and reset.
A PDF and a DOCX are generated at run time, so the package ships only text.

Run:  python tests/smoke_test.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "scripts" / "docqa.py"
SAMPLES = HERE / "samples"


def make_pdf(path, pages):
    """Write a minimal valid PDF with one line of text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    Path(path).write_bytes(out)


def make_docx(path):
    import docx
    d = docx.Document()
    d.add_paragraph("The refund policy allows returns within 30 days of purchase.")
    d.add_paragraph("Refunds are paid to the original payment method.")
    d.save(str(path))


def run(*args, ok=True):
    r = subprocess.run([sys.executable, str(SCRIPT), *args, "--index", INDEX],
                       capture_output=True, text=True, encoding="utf-8")
    if ok and r.returncode != 0:
        sys.exit(f"FAILED: {' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r


def run_json(*args):
    return json.loads(run(*args, "--json").stdout)


def check(cond, msg):
    if not cond:
        sys.exit(f"FAILED: {msg}")
    print(f"ok  {msg}")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    INDEX = str(tmp / "idx")
    docs = tmp / "docs"
    docs.mkdir()
    make_pdf(docs / "handbook.pdf", ["Office hours are 9 to 5 on weekdays.",
                                     "The VPN password rotates every 90 days."])
    make_docx(docs / "policy.docx")

    r = run_json("ingest", str(SAMPLES), "--embed-model", "hash", "-q")
    check(len(r["added"]) == 3 and r["total_chunks"] > 0, "ingest folder of txt/md/csv")
    first_total = r["total_chunks"]

    r = run_json("ingest", str(docs), "-q")
    check(len(r["added"]) == 2 and r["total_chunks"] > first_total,
          "second ingest ADDS to the index (pdf + docx)")

    r = run_json("ingest", str(SAMPLES), "-q")
    check(len(r["skipped"]) == 3 and not r["added"], "unchanged files are skipped")

    info = run_json("info")
    check(len(info["files"]) == 5 and info["embed_model"] == "hash", "info lists 5 files")

    r = run_json("search", "VPN password rotates", "-k", "2")
    top = r["results"][0]
    check(top["source"].endswith("handbook.pdf") and top["page"] == 2,
          "search finds the PDF passage on page 2")

    r = run_json("search", "Chen Wei Security team", "-k", "1")
    check(r["results"][0].get("row") == 3, "search finds the CSV row")

    r = run_json("ask", "How long is the refund window?", "--model", "fake")
    check(r["answer"] and any(s["source"].endswith("policy.docx") for s in r["sources"]),
          "ask returns an answer with file sources")

    r = run("ask", "Which planet is the largest?", "--model", "fake")
    check("Sources:" in r.stdout and "solar_system.txt" in r.stdout,
          "ask prints a Sources list in text mode")

    r = run_json("summarize", "handbook", "--model", "fake", "--batch-chars", "60")
    check(r["file"].endswith("handbook.pdf") and r["pages"] == "1-2" and r["model_calls"] > 1,
          "summarize maps over a file's chunks and reports its pages")

    r = run_json("summarize", "policy.docx", "--model", "fake")
    check(r["summary"] and r["model_calls"] == 1, "summarize a short file in one call")

    r = run("summarize", "no-such-file", "--model", "fake", ok=False)
    check(r.returncode == 2 and "0 indexed files match" in r.stderr,
          "summarize lists indexed files when nothing matches")

    r = run("ingest", str(SAMPLES), "--embed-model", "other-model", ok=False)
    check(r.returncode == 2, "refuses to mix embedding models in one index")

    r = run("reset", ok=False)
    check(r.returncode == 2 and Path(INDEX).exists(), "reset without --yes does nothing")
    run("reset", "--yes")
    check(not Path(INDEX).exists(), "reset --yes deletes the index")

    r = run("ask", "anything", "--model", "fake", ok=False)
    check(r.returncode == 2 and "No documents indexed" in r.stderr,
          "ask on an empty index gives a clear error")

print("\nAll smoke tests passed.")

#!/usr/bin/env python3
"""Accuracy and speed benchmark for local-doc-qa.

Measures, on a folder of documents and a CSV of questions:
  - retrieval: hit@1, hit@k and MRR (is the right file among the passages?)
  - answers (needs Ollama): correct file cited, answer contains the expected
    fact, and median / p90 answer time
  - ingest time, file and chunk counts

Usage, from the local-doc-qa folder with Ollama running:
    python bench/bench.py                           # bundled corpus, 20 questions
    python bench/bench.py --docs my_docs --questions my_questions.csv
    python bench/bench.py --no-llm                  # retrieval only, fast
    python bench/bench.py --embed-model hash --model fake   # offline pipeline check (CI)

questions.csv columns: question, expected_file, expected_answer (optional).
Results are printed as a Markdown table and saved to bench/results.json.
"""
import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCQA = HERE.parent / "scripts" / "docqa.py"


def docqa(index, *args):
    start = time.perf_counter()
    r = subprocess.run([sys.executable, str(DOCQA), *args, "--index", index, "--json", "-q"],
                       capture_output=True, text=True, encoding="utf-8")
    elapsed = time.perf_counter() - start
    if r.returncode != 0:
        sys.exit(f"docqa {args[0]} failed:\n{r.stdout}{r.stderr}")
    return elapsed, json.loads(r.stdout)


def rank_of(expected, sources):
    """1-based rank of the first source whose file name matches, else None."""
    for n, src in enumerate(sources, 1):
        if Path(src).name.lower() == expected.lower():
            return n
    return None


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--docs", default=str(HERE / "corpus"))
    p.add_argument("--questions", default=str(HERE / "questions.csv"))
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--model", default=None, help="Ollama LLM (default: docqa's default)")
    p.add_argument("--embed-model", default=None, help="embedding model (default: docqa's)")
    p.add_argument("--no-llm", action="store_true", help="skip ask, measure retrieval only")
    p.add_argument("--out", default=str(HERE / "results.json"))
    args = p.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("No questions found.")
    model_args = ["--model", args.model] if args.model else []

    with tempfile.TemporaryDirectory() as tmp:
        index = str(Path(tmp) / "idx")
        ingest_args = ["ingest", args.docs]
        if args.embed_model:
            ingest_args += ["--embed-model", args.embed_model]
        t_ingest, ing = docqa(index, *ingest_args)
        _, info = docqa(index, "info")

        per_q, hit1, hitk, rr, cited, correct, lat = [], 0, 0, 0.0, 0, 0, []
        for r in rows:
            q, exp = r["question"], r["expected_file"]
            _, s = docqa(index, "search", q, "-k", str(args.k))
            rank = rank_of(exp, [h["source"] for h in s["results"]])
            hit1 += rank == 1
            hitk += rank is not None
            rr += 1 / rank if rank else 0
            item = {"question": q, "expected_file": exp, "retrieval_rank": rank}
            if not args.no_llm:
                t, a = docqa(index, "ask", q, "-k", str(args.k), *model_args)
                ok_src = rank_of(exp, [x["source"] for x in a["sources"]]) is not None
                fact = (r.get("expected_answer") or "").strip().lower()
                ok_ans = bool(fact) and fact in a["answer"].lower()
                cited += ok_src
                correct += ok_ans
                lat.append(t)
                item.update(answer=a["answer"], cited_ok=ok_src, answer_ok=ok_ans,
                            seconds=round(t, 2))
            per_q.append(item)
            mark = "OK  " if rank else "MISS"
            print(f"{mark} rank={rank or '-'}  {q[:70]}", file=sys.stderr)

    n = len(rows)
    summary = {
        "files": len(info["files"]), "chunks": info["total_chunks"],
        "embed_model": info["embed_model"], "llm": None if args.no_llm else (args.model or "default"),
        "questions": n, "k": args.k, "ingest_seconds": round(t_ingest, 2),
        "hit_at_1": hit1 / n, "hit_at_k": hitk / n, "mrr": round(rr / n, 3),
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
    }
    lines = ["| Metric | Result |", "| --- | --- |",
             f"| Corpus | {summary['files']} files, {summary['chunks']} chunks |",
             f"| Embedding model | {summary['embed_model']} |",
             f"| Ingest time | {t_ingest:.1f} s |",
             f"| Retrieval hit@1 | {pct(hit1, n)} |",
             f"| Retrieval hit@{args.k} | {pct(hitk, n)} |",
             f"| Retrieval MRR | {rr / n:.2f} |"]
    if lat:
        p90 = sorted(lat)[max(0, int(round(0.9 * len(lat))) - 1)]
        summary.update(cited_correct=cited / n, answer_correct=correct / n,
                       median_seconds=round(statistics.median(lat), 2), p90_seconds=round(p90, 2))
        lines += [f"| LLM | {summary['llm']} |",
                  f"| Correct file cited | {pct(cited, n)} |",
                  f"| Answer contains expected fact | {pct(correct, n)} |",
                  f"| Answer time, median / p90 | {statistics.median(lat):.1f} s / {p90:.1f} s |"]
    print("\n".join(lines))
    Path(args.out).write_text(json.dumps({"summary": summary, "questions": per_q},
                                         indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

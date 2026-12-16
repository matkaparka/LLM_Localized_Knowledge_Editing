"""Reconstruct the published test inputs and run fixed retrieval policies.

Without --run this command only reads public source data and S2 fingerprints.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import unicodedata

STREAMS = tuple(f"T{i}" for i in range(6))
POLICIES = (("mp", 800), ("mp", 754), ("bge", 790))
PREFIXES = ("neutral", "contextual")
INSTRUCTION = ("Answer the final question with only the shortest correct answer, such as a name, "
               "date, number or phrase. Do not explain or repeat the question.")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def match_key(text):
    s = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(s.split()).strip(" \t\n.,;:!?\"'\x60“”‘’()[]")


def answer(row):
    a = row.get("ans")
    return a if isinstance(a, str) and a.strip() else row.get("object")


def reconstruct(data, source, names):
    design = json.loads((data / "design.json").read_bytes())
    bank = json.loads(gzip.decompress((data / "fresh.json.gz").read_bytes()))
    wanted = {r["uid"] for name in names for kind in ("edits", "old") for r in bank[name][kind]}
    demos = {(r["query"], r["gold"]): set() for n in names for r in bank[n]["demonstrations"]}
    demo_hashes = {q for q, _ in demos}
    found = {}
    for step, name in enumerate(sorted(design["source_files"])):
        check(Path(name).name == name and name.startswith("wiki_big_edit_"), "Bad source filename")
        content = (source / name).read_bytes()
        check(hashlib.sha256(content).hexdigest() == design["source_files"][name],
              "Source checksum mismatch " + name)
        rows = json.loads(content)
        del content
        for uid in wanted:
            s, i, h = uid.split(":")
            if int(s) != step:
                continue
            r = rows[int(i)]
            raw = json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8")
            check(hashlib.sha1(raw).hexdigest()[:12] == h, "Source row changed")
            found[uid] = r
        for r in rows:
            if isinstance(r.get("update"), str) and sha(r["update"]) in demo_hashes:
                a = answer(r)
                if isinstance(a, str):
                    key = sha(r["update"]), sha(match_key(a))
                    if key in demos:
                        demos[key].add((r["update"].strip(), a.strip()))
        del rows
    check(all(len(x) == 1 for x in demos.values()), "Missing or ambiguous demonstration")
    for name in names:
        src = bank[name]
        shots = [next(iter(demos[r["query"], r["gold"]])) for r in src["demonstrations"]]
        records, requests = [], []
        for j, prefix in enumerate(PREFIXES):
            for i, r in enumerate(src["edits"]):
                row = found[r["uid"]]
                a = answer(row)
                check(sha(match_key(a)) == r["gold"] and sha(row["update"]) == r["queries"][0],
                      "Incorrect record")
                if j == 0:
                    records.append((row["update"], a))
                body = row["rephrase"]
                q = design["prefixes"][r["prefix"]][j] + design["tail"] + body
                check(sha(body) == r["queries"][1] and sha(q) == r["queries"][2+j], "Edit query")
                requests.append(dict(prefix=prefix, kind="edit", i=i, body=body, question=q, gold=a))
            for i, r in enumerate(src["old"]):
                row = found[r["uid"]]
                body, a = row["loc"], row["loc_ans"]
                check(sha(body) == r["query"] and sha(match_key(a)) == r["gold"], "Old question")
                q = design["prefixes"][i % 4][j] + design["tail"] + body
                requests.append(dict(prefix=prefix, kind="loc", i=i, body=body, question=q, gold=a))
        check((len(shots), len(records), len(requests)) == (2, 240, 4480), "Unexpected stream")
        yield name, shots, records, requests


def prompt(shots, question, record=None):
    examples = [*shots] if record is None else [*shots, record]
    context = "".join(f"Q: {q.strip()}\nA: {a.strip()}\n" for q, a in examples)
    return f"{context}Q: {question.strip()}\nA:"


def fp32(x):
    return struct.unpack("!f", struct.pack("!f", x))[0]


def decisions(hits):
    for enc, threshold in POLICIES:
        for side in ("full", "body"):
            idx, score = hits[enc + "_" + side]
            yield f"{enc}_{threshold}_{side}", idx, fp32(score) >= fp32(threshold / 1000)


def evaluate(shots, records, requests, scores, generate, chat=False, ungated=False):
    """Answers are immediately converted to correctness and token counts."""
    subset = [(i, r) for i, r in enumerate(requests) if not chat or r["prefix"] == "contextual"]
    instruction = INSTRUCTION if chat else None
    baseline = generate([prompt(shots, r["question"]) for _, r in subset], instruction)
    rows, pending = [], []
    for (i, r), (text, n) in zip(subset, baseline, strict=True):
        baseline_ok = match_key(text) == match_key(r["gold"])
        hits = {tag: entries[i] for tag, entries in scores.items()}
        row = dict(kind=r["kind"], prefix=r["prefix"], index=r["i"], base=baseline_ok,
                   base_n=n, hits=hits, answers={})
        rows.append(row)
        if r["kind"] == "loc" and not baseline_ok:
            continue
        needed = {idx for _, idx, admit in decisions(hits) if admit or ungated}
        for idx in sorted(needed):
            pending.append((row, idx, r, prompt(shots, r["question"], records[idx])))
    conditional = generate([item[-1] for item in pending], instruction)
    for (row, idx, r, _), (text, n) in zip(pending, conditional, strict=True):
        row["answers"][str(idx)] = [match_key(text) == match_key(r["gold"]), n]
    return rows


def summarize(rows):
    counts = {}
    for r in rows:
        if r["kind"] == "loc" and not r["base"]:
            continue
        for label, idx, admit in decisions(r["hits"]):
            k = (r["prefix"], r["kind"], label)
            c = counts.setdefault(k, Counter())
            ok = r["answers"][str(idx)][0] if admit else r["base"]
            c["n"] += 1
            c["admitted"] += admit
            c["correct"] += ok
            if r["kind"] == "edit":
                c["target_first"] += idx == r["index"]
            else:
                c["damage"] += not ok
    return [dict(prefix=p, kind=k, policy=l, **c) for (p, k, l), c in counts.items()]


def run(args, streams):
    from backend import Generator, search, torch
    check(torch.cuda.is_available(), "A CUDA device is required")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    scores = {}
    for name, _, records, requests in streams:
        scores[name] = {}
        for encoder in ("mp", "bge"):
            scores[name].update(search(getattr(args, encoder), encoder, records, requests))
            torch.cuda.empty_cache()
    large = args.run == "7b"
    generator = Generator(args.weights, large)
    groups = {}
    for name, shots, records, requests in streams:
        for chat in ([False, True] if large else [False]):
            mode = "chat" if chat else "completion"
            rows = evaluate(shots, records, requests, scores[name], generator,
                            chat=chat, ungated=not large)
            report = summarize(rows)
            for r in report:
                key = mode, r["prefix"], r["kind"], r["policy"]
                check(r["n"] > 0, "Undefined old-question panel")
                num = r["damage"] if r["kind"] == "loc" else r["correct"]
                groups.setdefault(key, []).append(100 * num / r["n"])
            check(len(report) == (12 if chat else 24), "No eligible cases in a panel")
            out = {"checkpoint": args.run, "mode": mode, "stream": name, "counts": report, "rows": rows}
            encoded = json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
            (args.out / f"{name}_{mode}.json.gz").write_bytes(gzip.compress(encoded, mtime=0))
    summary = [dict(mode=m, prefix=p, kind=k, policy=l, streams=len(v),
                    metric="damage" if k == "loc" else "accuracy",
                    mean_percent=math.fsum(v) / len(v)) for (m, p, k, l), v in groups.items()]
    (args.out / "rates.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="S2 data directory")
    parser.add_argument("--source", type=Path, required=True, help="Local WikiBigEdit release directory")
    parser.add_argument("--stream", choices=STREAMS, help="One stream only. Default is all six.")
    parser.add_argument("--run", choices=["0.6b", "7b"], help="Explicitly enable generation")
    for name in ("weights", "mpnet", "bge", "out"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.run and not all([args.weights, args.mpnet, args.bge, args.out]):
        parser.error("--run requires --weights, --mpnet, --bge and a new --out directory")
    streams = list(reconstruct(args.data, args.source, [args.stream] if args.stream else STREAMS))
    for name, shots, records, requests in streams:
        print(name, "examples", len(shots), "updates", len(records), "requests", len(requests))
    if args.run:
        run(args, streams)


if __name__ == "__main__":
    main()

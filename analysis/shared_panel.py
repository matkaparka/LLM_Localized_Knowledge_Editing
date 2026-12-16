"""Additional descriptive sensitivity analysis, designed after the checkpoint sensitivity protocol.

Pair old questions only where both generators answered the same prefixed question
correctly without retrieval. This changes the population. Retain the original
checkpoint-specific results as the main diagnostic. No test or policy selection.

Use replay(fresh, routing, generator) with the three decoded anonymous S2 files.
For a stand-alone CSV on stdout, pass --data <S2 data directory>. Run synthetic
checks with --test. This script has no dependency on the original model runs.
"""
from __future__ import annotations

from collections import Counter
import math
import struct

STREAMS = tuple(f"T{i}" for i in range(6))
PREFIXES = ("neutral", "contextual")
CONFIGS = (("bge", 790), ("mp", 800), ("mp", 754))
MODES = ("full", "body")
RATE_KEYS = ("pct_damage_06b", "pct_damage_7b", "pp_damage_difference")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def f32(score):
    require(type(score) in (int, float) and math.isfinite(score) and abs(score) <= 1.001,
            "Invalid cosine or threshold")
    return struct.unpack("!f", struct.pack("!f", score))[0]


def old_rows(rows):
    result = {}
    for row in rows:
        if row["kind"] == "edit":
            continue
        key = row["prefix"], row["uid"]
        require(row["kind"] == "loc" and key not in result, "Unknown or duplicate old row")
        result[key] = row
    return result


def match(source, first, second):
    """Build each intersection before using any answers generated with records."""
    gold = {"loc:" + str(i): v["gold"] for i, v in enumerate(source["old"])}
    original = old_rows(first["rows"])
    later = old_rows(second)
    require(set(later) == {(p, uid) for p in PREFIXES for uid in gold}, "Incomplete 7B screen")
    screens = first["screens"]
    require(set(screens) == set(PREFIXES) and all(len(v) == len(gold) for v in screens.values()),
            "Incomplete 0.6B screen")
    expected = {(p, uid) for p in PREFIXES for i, (uid, target) in enumerate(gold.items())
                if screens[p][i] == target}
    require(set(original) == expected, "Retained 0.6B questions disagree with screen")
    panels = {}
    for prefix in PREFIXES:
        n0 = n7 = 0
        common = []
        for uid, label in gold.items():
            key = prefix, uid
            right = later[key]
            right_known = right["base_hash"] == label
            n7 += right_known
            if key not in original:
                continue
            left = original[key]
            require(left["base_hash"] == label, "Invalid 0.6B baseline")
            require(left["question_sha256"] == right["question_sha256"], "Different questions")
            n0 += 1
            if right_known:
                common.append((left, right, label))
        require(common, "No shared baseline-correct old questions")
        panels[prefix] = n0, n7, common
    return panels


def outcome(row, label, encoder, cutoff, mode, original):
    """Return top-one ID, admission, and whether this previously correct answer was lost."""
    stem = encoder + "_" + mode
    idx = row[stem + "_idx"]
    require(type(idx) is int and 0 <= idx < 240, "Retrieved record index")
    admit = f32(row[stem + "_sim"]) >= cutoff
    if not admit:
        return idx, False, False
    if original:
        answer = row[stem + "_hash"]
    else:
        require(str(idx) in row["answers"], "Missing admitted 7B answer")
        answer = row["answers"][str(idx)]
    require(isinstance(answer, str) and answer, "Missing answer hash")
    return idx, True, answer != label


def compare(panel, encoder, milli, mode):
    n0, n7, common = panel
    n = len(common)
    cutoff = f32(milli / 1000)
    cells = Counter()
    changed = gate = 0
    for left, right, label in common:
        i, a, lost0 = outcome(left, label, encoder, cutoff, mode, True)
        j, b, lost7 = outcome(right, label, encoder, cutoff, mode, False)
        cells[lost0, lost7] += 1
        changed += i != j
        gate += a != b
    only0, only7 = cells[True, False], cells[False, True]
    both = cells[True, True]
    return dict(n_06b=n0, n_7b=n7, n_shared=n,
                count_only_06b_wrong=only0, count_only_7b_wrong=only7, count_both_wrong=both,
                count_both_correct=cells[False, False], count_damage_06b=only0 + both,
                count_damage_7b=only7 + both, count_damage_difference=only7 - only0,
                pct_damage_06b=100 * (only0 + both) / n, pct_damage_7b=100 * (only7 + both) / n,
                pp_damage_difference=100 * (only7 - only0) / n,
                count_top1_changed=changed, count_admission_changed=gate)


def combine(streams):
    """Sum counts but average unrounded stream rates, including the 7B minus 0.6B gap."""
    return {k: (math.fsum(s[k] for s in streams) / len(streams)
                if k in RATE_KEYS else sum(s[k] for s in streams)) for k in streams[0]}


def replay(inputs, first, second):
    require(set(first) == set(second) == set(STREAMS), "Unexpected stream inventory")
    require(all(len(inputs[s]["old"]) == 2000 and len(inputs[s]["edits"]) == 240
                for s in STREAMS), "Unexpected stream size")
    panels = {s: match(inputs[s], first[s], second[s]) for s in STREAMS}
    result = []
    for encoder, milli in CONFIGS:
        for prefix in PREFIXES:
            for mode in MODES:
                by_stream = {s: compare(panels[s][prefix], encoder, milli, mode) for s in STREAMS}
                by_stream["equal_stream"] = combine(list(by_stream.values()))
                for s, values in by_stream.items():
                    result.append(dict(config=f"{encoder}_{milli}", prefix=prefix, mode=mode,
                                       stream=s, **values))
    return result


def self_test():
    """Synthetic example with disjoint exclusions, a gate tie and all four paired cells."""
    from copy import deepcopy
    from unittest import TestCase
    test = TestCase()
    source = dict(old=[dict(gold="right") for _ in range(6)])
    original = dict(screens={p: ["right"] * 5 + ["wrong"] for p in PREFIXES}, rows=[])
    later = []
    for p in PREFIXES:
        for i in reversed(range(6)):
            row = dict(kind="loc", uid=f"loc:{i}", prefix=p, question_sha256=f"{p}.{i}",
                       base_hash="right", mp_body_idx=0, mp_body_sim=0.800)
            if i < 5:
                original["rows"].append(dict(row, mp_body_hash="wrong" if i in (0, 2) else "right"))
            new = dict(row, answers={"0": "wrong" if i in (1, 2) else "right"})
            if i == 4:
                new.update(base_hash="wrong", answers={})
            if i == 3:
                new.update(mp_body_sim=0.799, answers={})
            later.append(new)
    panel = match(source, original, later[::-1])["contextual"]
    a = compare(panel, "mp", 800, "body")
    test.assertEqual((a["n_06b"], a["n_7b"], a["n_shared"]), (5, 5, 4))
    for key in ("only_06b_wrong", "only_7b_wrong", "both_wrong", "both_correct", "admission_changed"):
        test.assertEqual(a["count_" + key], 1)
    test.assertEqual(a["pp_damage_difference"], 0.0)
    b = compare((1, 1, panel[2][:1]), "mp", 800, "body")
    summary = combine([a, b])
    test.assertEqual(summary["n_shared"], 5)
    test.assertEqual(summary["pct_damage_06b"], 75.0)
    test.assertEqual(summary["pct_damage_7b"], 25.0)
    test.assertEqual(summary["pp_damage_difference"], -50.0)
    for invalid in (later[:-1], later + [later[0]]):
        test.assertRaises(ValueError, match, source, original, invalid)
    altered = deepcopy(later)
    altered[-1]["question_sha256"] = "different"
    test.assertRaises(ValueError, match, source, original, altered)
    missing = deepcopy(panel)
    missing[2][0][1]["answers"] = {}
    test.assertRaises(ValueError, compare, missing, "mp", 800, "body")
    none = [dict(r, base_hash="wrong") for r in later]
    test.assertRaises(ValueError, match, source, original, none)
    print("Shared-panel synthetic checks passed.")


def main():
    import argparse
    import csv
    import gzip
    import json
    from pathlib import Path
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--test", action="store_true")
    choice.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.test:
        self_test()
        return
    datasets = [json.loads(gzip.decompress((args.data / (name + ".json.gz")).read_bytes()))
                for name in ("fresh", "routing", "generator")]
    rows = replay(*datasets)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".10f") if k in RATE_KEYS else v for k, v in row.items()})


if __name__ == "__main__":
    main()

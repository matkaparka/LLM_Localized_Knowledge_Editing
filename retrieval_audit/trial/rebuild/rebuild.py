"""Offline reconstruction of sixteen frozen evaluation inputs. See README.md."""
import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct
import unicodedata
import zlib

HERE = Path(__file__).resolve().parent
CHECKS = "d40dfd0a9bf2225a220806b66bb1086e6a3d85f0c7128c1246e381d5595568b6"
STREAMS = [f"D{i}" for i in range(4)] + [f"T{i}" for i in range(12)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def compressed(data):
    # Fix every header byte, including the original OS byte, across Python versions.
    encoder = zlib.compressobj(6, zlib.DEFLATED, -15)
    content = encoder.compress(data) + encoder.flush()
    return (bytes.fromhex("1f8b080000000000000a") + content +
            struct.pack("<II", zlib.crc32(data), len(data)))


def norm(s):
    if not s:
        return ""
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split()).strip(' \t\n.,;:!?"\'\x60“”‘’()[]')


@dataclass(frozen=True, slots=True)
class Row:
    uid: str
    subject: str
    subject_id: str
    relation: str
    relation_id: str
    update: str
    answer: str
    rephrase: str
    personas: str
    loc: str
    loc_ans: str

    @property
    def key(self):
        return self.subject_id, self.relation_id


def source_rows(directory, manifest, selected=None):
    for step, (name, expected) in enumerate(sorted(manifest["source"]["source_files"].items())):
        content = (directory / name).read_bytes()
        require(sha(content) == expected, f"Source hash mismatch for {name}")
        data = json.loads(content)
        del content
        for i, record in enumerate(data):
            if selected is not None and (step, i) not in selected:
                continue
            s = {k: v if isinstance(v, str) and v.strip() else "" for k, v in record.items()}
            answer = s["ans"] or s["object"]
            if not (s["subject_id"] and s["relation_id"] and s["update"] and answer):
                continue
            ref = json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
            uid = f"{step}:{i}:{hashlib.sha1(ref).hexdigest()[:12]}"
            yield Row(uid, s["subject"], s["subject_id"], s["relation"], s["relation_id"],
                      s["update"], answer, s["rephrase"], s["personas"], s["loc"], s["loc_ans"])
        del data


def local_metadata():
    def checked(name, digest):
        content = (HERE / name).read_bytes()
        require(sha(content) == digest, f"Metadata hash mismatch for {name}")
        return gzip.decompress(content) if name.endswith(".gz") else content

    checks = json.loads(checked("checks.json", CHECKS))
    meta = json.loads(checked("manifest.json", checks["manifest_sha256"]))
    slots = json.loads(checked("selection.json.gz", checks["selection_sha256"]))
    flags = checked("history.bin.gz", checks["history_sha256"])
    require(set(slots) == set(STREAMS), "Incomplete stream set")
    require(len(flags) == meta["source"]["rows"] and max(flags) < 32, "Bad exclusion flags")
    locators = {}
    donor_map = {}
    for name, g in slots.items():
        ids = [uid for uid, j in g["targets"]]
        paired = {j for uid, j in g["targets"]}
        require(len(paired) == 100 and min(paired) >= 100 and max(paired) < 1200, "Pair positions")
        donor_map[name] = {k: g[k] for k in ("loc_hidden", "shots")}
        require(list(map(len, [ids, g["other"], g["shots"], g["loc_hidden"]])) == [100, 1100, 2, 1000],
                "Bad role counts")
        for uid in ids + g["other"] + g["shots"] + g["loc_hidden"]:
            require(re.fullmatch(r"[0-7]:\d+:[a-f0-9]{12}", uid), "Bad source locator")
            step, row, _ = uid.split(":")
            p = (int(step), int(row))
            require(p not in locators, "Duplicated source row")
            locators[p] = uid
    require(len(locators) == meta["sample"]["selected_uids"], "Source count mismatch")
    require(sha(compressed(canonical(donor_map))) == meta["donor_sha256"],
            f"Donor digest mismatch, verify zlib version ({zlib.ZLIB_RUNTIME_VERSION})")
    return checks, meta, slots, flags, locators


def reconstruct(slots, rows):
    def record(e):
        return {k: getattr(e, k) for k in ("uid", "subject_id", "subject", "relation_id",
                                           "relation", "update", "answer")}

    for name in STREAMS:
        s = slots[name]
        other = [rows[uid] for uid in s["other"]]
        edits = []
        for uid, j in s["targets"]:
            row = rows[uid]
            match = other[j-100]
            if row.subject_id == match.subject_id:
                kind = "same_subject"
                require(row.relation_id != match.relation_id, "Same fact")
            else:
                kind = "same_relation"
                require(row.relation_id == match.relation_id, "Unmatched relation")
            require(norm(row.answer) != norm(match.answer), "Repeated answer in designated pair")
            edits.append(dict(record(row), rephrase=row.rephrase, personas=row.personas,
                              pair_type=kind, competitor_idx=j))
        require(Counter(e["pair_type"] for e in edits) == {"same_subject":25, "same_relation":75},
                "Incorrect matching counts")
        yield name, dict(name=name, edits=edits, distractors=list(map(record, other)),
                         shots=[[rows[u].update, rows[u].answer] for u in s["shots"]],
                         loc_hidden=[[rows[u].loc, rows[u].loc_ans] for u in s["loc_hidden"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Local folder of eight original WikiBigEdit JSON files")
    parser.add_argument("--out", type=Path, help="Write verified streams here. Omit to verify in memory")
    parser.add_argument("--self-test", action="store_true", help="Check metadata even without WikiBigEdit")
    parser.add_argument("--resample", type=Path, metavar="TOKENIZER_JSON",
                        help="Also reconstruct the candidate set and repeat the selection")
    args = parser.parse_args()
    checks, meta, slots, flags, locators = local_metadata()
    print("Metadata, exclusion flags and 35,232 unique row references verified.")
    if args.source is None:
        if not args.self_test or args.out or args.resample:
            parser.error("Supply the directory of source files or use --self-test alone.")
        return
    if args.resample:
        from resample import repeat
        recomputed = repeat(source_rows(args.source, meta), flags, meta, checks, args.resample)
        require(recomputed == slots, "Selection disagrees with the role map")
        print("Historical exclusions and deterministic selection reproduced.")
    rows = {e.uid: e for e in source_rows(args.source, meta, locators)}
    require(set(rows) == set(locators.values()), "Source UID mismatch")
    output = {}
    for name, stream in reconstruct(slots, rows):
        file = name + ".json.gz"
        data = canonical(stream)
        require(sha(data) == checks["canonical_payload_sha256"][file], f"JSON hash mismatch for {file}")
        blob = compressed(data)
        require(sha(blob) == meta["files"][file],
                f"gzip hash mismatch for {file} after matching JSON. Check zlib ({zlib.ZLIB_RUNTIME_VERSION})")
        output[file] = blob
    output["manifest.json"] = (HERE / "manifest.json").read_bytes()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in output.items():
            p = args.out / name
            require(not p.exists() or p.read_bytes() == data, f"Refusing to replace different file {name}")
        for name, data in output.items():
            p = args.out / name
            if not p.exists():
                with p.open("xb") as f:
                    f.write(data)
            require(p.read_bytes() == data, f"Readback failed for {name}")
    print("All 16 canonical JSON payloads and gzip SHA-256 values verified.")
    print("Manifest SHA-256", checks["manifest_sha256"])


if __name__ == "__main__":
    main()

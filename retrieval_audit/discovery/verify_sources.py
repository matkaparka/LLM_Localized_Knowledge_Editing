"""Optional source check. Reads local public inputs, writes no text or files."""
import argparse
import gzip
import hashlib
import json
import unicodedata
from pathlib import Path
from fresh import check, QUESTIONS

DATA = Path(__file__).resolve().parent / "data"


def get(file):
    p = DATA / file
    return json.loads(gzip.decompress(p.read_bytes()) if file.endswith(".gz") else p.read_bytes())


def fingerprint(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def answer(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return fingerprint(" ".join(s.split()).strip(" \t\n.,;:!?\"'\x60“”‘’()[]"))


def inputs(directory):
    design = get("design.json")
    fresh = get("fresh.json.gz")
    route = get("routing.json.gz")
    alternate = get("generator.json.gz")
    chat = get("short.json.gz")
    history = get("history.json.gz")
    names = sorted(design["source_files"])
    required = set()
    examples = set()
    history_old = set()
    for stream in fresh.values():
        for k in ("old", "probes", "edits"):
            required.update(x["uid"] for x in stream[k])
        for x in stream["demonstrations"]:
            examples.add((x["query"], x["gold"]))
    for stream in history.values():
        required.update(stream["pairs"])
        history_old.update(stream["queries"][i] for i in stream["loc"])

    by_uid = {}
    for step, file in enumerate(names):
        raw = (directory / file).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == design["source_files"][file], "Different release " + file)
        rows = json.loads(raw)
        del raw
        for uid in required:
            s, i, h = uid.split(":")
            if int(s) == step:
                r = rows[int(i)]
                blob = json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8")
                check(hashlib.sha1(blob).hexdigest()[:12] == h, "UID mismatch " + uid)
                by_uid[uid] = r
        for r in rows:
            if history_old and isinstance(r.get("loc"), str):
                history_old.discard(fingerprint(r["loc"])[:32])
            if examples and isinstance(r.get("update"), str):
                ans = r.get("ans") if isinstance(r.get("ans"),str) and r["ans"].strip() else r.get("object")
                if isinstance(ans, str):
                    examples.discard((fingerprint(r["update"]), answer(ans)))
        del rows
        print("Checked", file)
    check(not examples and not history_old, "Unresolved demonstration or historical old query")

    subjects = set()
    for name, stream in fresh.items():
        questions = {}
        for x in stream["edits"]:
            r = by_uid[x["uid"]]
            check(r["subject_id"] not in subjects, "Reused subject")
            subjects.add(r["subject_id"])
            check(design["step_to_original"][x["step"]] == int(x["uid"].split(":")[0]), "Window mismatch")
            prefixes = design["prefixes"][x["prefix"]]
            texts = [r["update"], r["rephrase"],
                     *(p+design["tail"]+r["rephrase"] for p in prefixes), r["personas"]]
            check(list(map(fingerprint, texts)) == x["queries"], "Question mismatch")
            ans = r.get("ans") if isinstance(r.get("ans"),str) and r["ans"].strip() else r.get("object")
            check(answer(ans) == x["gold"], "Target mismatch")
            for q, t in zip(QUESTIONS, texts):
                questions[x["uid"], q] = fingerprint(t)
        for x in stream["probes"] + stream["old"]:
            r = by_uid[x["uid"]]
            check(fingerprint(r["loc"]) == x["query"], "Locality query mismatch")
            if "gold" in x:
                check(answer(r["loc_ans"]) == x["gold"], "Old reference mismatch")
        for i, x in enumerate(stream["old"]):
            body = by_uid[x["uid"]]["loc"]
            for q,p in zip(("neutral","contextual"),design["prefixes"][i%4]):
                questions["loc:"+str(i),q] = fingerprint(p+design["tail"]+body)
        if name in route:
            for x in route[name]["rows"] + alternate[name] + chat[name]:
                check(x["question_sha256"] == questions[x["uid"],x["prefix"]], "Routing input mismatch")
    for stream in history.values():
        for uid, group in stream["pairs"].items():
            for kind, i in group.items():
                key = {"upd":"update", "reph":"rephrase", "pers":"personas"}[kind]
                check(fingerprint(by_uid[uid][key])[:32] == stream["queries"][i], "Historical input mismatch")
    print("Verified", len(required), "distinct source UIDs and", len(subjects), "fresh subjects.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    inputs(p.parse_args().directory)

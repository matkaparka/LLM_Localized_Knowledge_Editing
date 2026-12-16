"""Portable offline replay of threshold choice, stream comparisons and diagnostic checks."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import io
import json
import math

import calibration
import fresh
import generator
import shared_panel
import history
import routing
from fresh import check, f32, clean
from verify_sources import get

ROOT = Path(__file__).resolve().parent


def compare(saved, observed):
    if isinstance(saved, dict):
        check(isinstance(observed,dict) and saved.keys() == observed.keys(), "Changed keys")
        for key in saved:
            compare(saved[key], observed[key])
    elif isinstance(saved, list):
        check(len(saved) == len(observed), "Changed list")
        for x, y in zip(saved, observed):
            compare(x,y)
    elif isinstance(saved, float):
        check(math.isclose(saved, observed, abs_tol=1e-9), "Numerical mismatch")
    else:
        check(saved == observed, "Value mismatch")


def screen(stream, hashes):
    check(len(hashes) == len(stream["old"]) == 2000, "Screen size")
    return {"loc:"+str(i): target["gold"] for i,(target,h) in enumerate(zip(stream["old"], hashes))
            if target["gold"] == h}


def validate_fresh(data):
    streams = {}
    check(set(data) == set(fresh.DEV+fresh.TEST), "Stream inventory changed")
    for name, src in data.items():
        check(len(src["thresholds"]) == 240 and len(src["probes"]) == 1000, "Wrong bank size")
        check(all(t >= f32(.90) for t in src["thresholds"]), "Memory floor")
        bank = dict(name=name, edits=src["edits"],loc_hidden=src["old"])
        stream = fresh.validate_stream(name, dict(name=name, rows=src["rows"]), bank)
        old = screen(src,src["screens"])
        check(set(stream["old"]) == set(old), "Old panel differs")
        gold = {x["uid"]:x["gold"] for x in src["edits"]}
        gold.update(old)
        for row in src["rows"]:
            label = gold[row["uid"]]
            for field in ("base", "kt", "strict", "mp", "bge"):
                check(row[field] == int(row[field+"_hash"] == label), "Incorrect answer bit")
            for field in ("kt", "strict"):
                check(row[field+"_fire"] or row[field+"_hash"] == row["base_hash"], "Inactive memory")
            if row["mp_idx"] == row["bge_idx"]:
                check(row["mp_hash"] == row["bge_hash"], "Shared retrieval mismatch")
        streams[name] = stream
    fresh.disjoint(streams)
    return streams


def checked_route(src, main, run):
    result = {p: {"edit":[], "loc":[]} for p in routing.P}
    edits = {x["uid"]:x for x in src["edits"]}
    order = {uid:i for i,uid in enumerate(edits)}
    panels = {p:screen(src,run["screens"][p]) for p in routing.P}
    planned = {(uid,p) for p in routing.P for uid in set(edits)|set(panels[p])}
    body = {}
    calls = 0
    for r in run["rows"]:
        uid, p, kind = r["uid"], r["prefix"], r["kind"]
        planned.remove((uid,p))
        if kind == "edit":
            label = edits[uid]["gold"]
            ref = main["edits"][uid]
            check(r["base_hash"] == ref[p]["base_hash"], "Baseline differs")
            check(edits[uid]["queries"][fresh.QUESTIONS.index(p)] == r["question_sha256"], "Template changed")
        else:
            label = panels[p][uid]
            check(kind=="loc" and r["base_hash"] == label, "Old panel denominator")
        cooked = {"idx":order.get(uid,-1), "base":label == r["base_hash"]}
        by_index, reused = {}, set()
        for engine in fresh.RETRIEVERS:
            for side in routing.Q:
                tag = engine+"_"+side
                j, score, y = (r[tag+"_"+x] for x in ("idx","sim","hash"))
                check(0 <= j < 240 and -1.001 <= score <= 1.001, "Invalid rank or cosine")
                check(by_index.setdefault(j,y)==y, "Retrieved prompt changed")
                if side == "body":
                    check(body.setdefault((uid,engine),(j,score)) == (j,score), "Body retrieval changed")
                if kind == "edit":
                    x = ref[p if side=="full" else "reph"]
                    check((x[engine+"_idx"],x[engine+"_sim"]) == (j,score), "Unmatched retrieval")
                    if side=="full":
                        check(x[engine+"_hash"] == y, "Generated answer changed")
                        reused.add(j)
                cooked[tag] = (j,f32(score),y==label)
        calls += len(set(by_index)-reused)
        result[p][kind].append(cooked)
    check(not planned and calls == run["extra_retrieval_calls"], "Routing grid incomplete")
    a,b = (set(panels[p]) for p in routing.P)
    return result, dict(neutral=len(a),contextual=len(b),both=len(a&b),extra_retrieval_calls=calls,
                        neutral_only=len(a-b),contextual_only=len(b-a),candidates=len(src["old"]))


def checked_history(data):
    result = {}
    checks = {}
    check(set(data) == {s+str(i) for i in range(8) for s in ("C","D")}, "Historical stream count")
    for name, src in data.items():
        top, ids, own, bits, a = (src[k] for k in ("top","ids","own","bits","anchors"))
        n = len(top)
        check(len(ids)==len(own)==len(src["queries"])==n, "Historical inventory")
        check(all(len(v)==n and set(v)<=set("01") for v in bits.values()), "Corrupt outcome array")
        check(all(bits["none"][i]=="1" and own[i]==-1 for i in src["loc"]), "Bad denominator")
        check(all(len(t)==3 and 1.001>=t[0]>=t[1]>=t[2]>=-1.001 for t in top), "Unsorted hits")
        check(all(len(set(ix))==3 and 0<=min(ix)<=max(ix)<len(src["pairs"]) for ix in ids), "Bad IDs")
        assigned = list(src["loc"])
        for group in src["pairs"].values():
            assigned.extend(group.values())
        check(sorted(assigned)==list(range(n)), "Question assignment")
        # Replaying 0.50 also checks the anchor counts and scores at the three higher gates.
        for k in (1,2):
            for t in (500,600,700,800):
                key = f"rag:{k}:{t/1000:.1f}"
                gate = history.gate_counts(top,k,t)
                counts, matches = a[key]
                check(all(int(c)==v for c,v in zip(counts,gate,strict=True)), "Gate count mismatch")
                # The stored IDs belong to a top-three call. Ties at a smaller
                # boundary may be resolved differently by top-one or top-two.
                # The anchor stores the own-hit bit from the respective call.
                for m,u,ix,v,ties in zip(matches,own,ids,gate,top,strict=True):
                    if int(m) != (u in ix[:v]):
                        check(v > 0 and ties[v-1] == ties[v], "Own hit mismatch without a tie")
                if t > 500:
                    arms = [bits["none"],bits["rag:1:0.5"],bits["rag:2:0.5"]]
                    check("".join(arms[v][i] for i,v in enumerate(gate)) == bits[key], "Replay mismatch")
        checks[name] = dict(n=n, replayed=6*n, loc=len(src["loc"]), edits=len(src["pairs"]),
                             active_first_ties=sum(v[0]==v[1] and v[0]>=f32(.7) for v in top),
                             active_second_ties=sum(v[1]==v[2] and v[1]>=f32(.7) for v in top))
        result[name] = (src, top)
    check(sum(x["n"] for x in checks.values())==70913, "Historical sample mismatch")
    return result, checks


def subset(data, names):
    return {name:data[name] for name in names}


def reconstructions():
    design = get("design.json")
    new = get("fresh.json.gz")
    streams = validate_fresh(new)
    choices = fresh.select(subset(streams,fresh.DEV), {})
    compare(design["fresh_choice"],clean(subset(choices,design["fresh_choice"])))
    test = fresh.evaluate_streams(subset(streams,fresh.TEST),choices)
    route, panels = {}, {}
    first = get("routing.json.gz")
    for name,r in first.items():
        route[name],panels[name] = checked_route(new[name],streams[name],r)
    check(set(route)==set(fresh.TEST), "Routing cases incomplete")
    routed = routing.compute(route)
    second = get("generator.json.gz")
    for name,rows in second.items():
        check(sum(len(x["answers"]) for x in rows)==design["generator_check"]["conditioned_responses"][name],
              "Different number of conditioned responses")
    sensitivity = generator.replay(new,first,second)
    chat = get("short.json.gz")
    for name,rows in chat.items():
        check(sum(len(x["answers"]) for x in rows)==design["short_check"]["conditioned_responses"][name],
              "Different number of chat responses")
    sensitivity.update(generator.short_check(new,first,second,chat))
    joint = shared_panel.replay(new,first,second)
    sensitivity["generator_shared"] = [
        {k:format(v,".10f") if isinstance(v,float) else v for k,v in row.items()} for row in joint]
    raw, checks = checked_history(get("history.json.gz"))
    olddev = subset(raw,["D"+str(i) for i in range(8)])
    oldtest = subset(raw,["C"+str(i) for i in range(8)])
    grid = []
    sub = {s:history.matched(src,"all") for s,(src,top) in olddev.items()}
    for k in (1,2):
        for t in history.GRID:
            rows = history.by_stream(olddev,history.arm_bits(olddev,k,t),sub)
            grid.append(dict(k=k,milli=t,**history.aggregate(rows)))
    old_choices = {tag:history.choose(grid,k) for tag,k in [("top1",1),("top2",2),("combined",None)]}
    compare(design["historical_choice"],old_choices)
    old = {scope:history.summarize(oldtest,old_choices,scope) for scope in history.SCOPES}
    old["development"] = history.summarize(olddev,old_choices,"all")
    local = {"historical":{s:calibration.per(s,*calibration.project(*oldtest[s])) for s in oldtest},
             "fresh":{s:calibration.per(s,*calibration.fresh(new[s])) for s in fresh.TEST}}
    return dict(settings=clean(choices), fresh=clean(test), routing=routed, panels=panels,
                history=old, grid=grid, checks=checks, calibration=local, sensitivity=sensitivity)


def table(rows):
    output = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    w = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return output.getvalue()


def key_summary(data, metrics):
    return {k:data[k] for k in metrics if k in data}


def export(result):
    files = {}
    out = defaultdict(list)
    settings = result["settings"]
    grid = [x for rows in settings["grid"].values() for x in rows] + settings["memory_candidates"]
    for z in grid:
        row = key_summary(z,["engine","milli","reph","damage","within_budget"])
        row["selected"] = z in (settings["retrieval"],settings["memory"])
        for stream,c in z["counts"].items():
            row.update({stream+"_"+k:v for k,v in c.items()})
        out["fresh_grid"].append(row)

    test = result["fresh"]
    for label,v in test["arms"].items():
        tag = dict(arm=label, engine=v["engine"], milli=v["milli"])
        rows = v["streams"]
        for name,t in rows.items():
            out["fresh_performance"].append(dict(**tag, stream=name, n=t["n"], n_loc=t["n_loc"],
                damaged=t["damaged"], old_active=t["old_active"], **t["rates"]))
            for q,d in t["decomposition_counts"].items():
                out["fresh_errors"].append(dict(**tag, stream=name, question=q, n=t["n"], **d))
        n, n_loc, bad, activated = (sum(t[k] for t in rows.values()) for k in ("n","n_loc","damaged","old_active"))
        out["fresh_performance"].append(dict(**tag, stream="equal_stream", n=n, n_loc=n_loc,
            damaged=bad, old_active=activated, **v["mean"]))
    for field in ("primary","fixed_comparison","transferred_comparison"):
        v = test[field]
        for name,row in v["streams"].items():
            out["fresh_gaps"].append(dict(comparison=field,stream=name,**row))
        out["fresh_gaps"].append(dict(comparison=field,stream="equal_stream",**v["means"],**v.get("test",{})))

    files["routing.csv"] = routing.csv_output(result["routing"])
    for name,row in result["panels"].items():
        out["routing_panels"].append(dict(stream=name,**row))
    for name,row in result["checks"].items():
        out["historical_checks"].append(dict(stream=name,**row))
    for g in result["grid"]:
        z = dict(g)
        z["over_budget_streams"] = " ".join(z["over_budget_streams"])
        out["historical_grid"].append(z)
    for scope, block in result["history"].items():
        for arm,v in block["arms"].items():
            for name,r in [*v["streams"].items(), ("equal_stream", v["mean"])]:
                out["historical_performance"].append(dict(scope=scope,arm=arm,config=v["config"],stream=name,
                      **key_summary(r,("n","n_loc","n_reph",*history.MEASURES))))
        for arm,v in block["comparisons"].items():
            out["historical_gaps"].append(dict(scope=scope,arm=arm,crossing_fraction=v["crossing_fraction"],
                **v["delta_retrieval_minus_memory"]))

    for sample, streams in result["calibration"].items():
        for name, block in streams.items():
            for policy, cell in block.items():
                tag = dict(sample=sample,stream=name,policy=policy)
                for fold in cell["folds"]:
                    out["calibration_folds"].append(dict(**tag,**fold))
                out["calibration"].append(dict(**tag,bad=cell["wrong"],over=int(cell["damage"]>2),
                    **{k:v for k,v in cell.items() if k not in ("folds","wrong","n_edits")}))
        for policy,v in calibration.summarize(streams).items():
            out["calibration"].append(dict(sample=sample,stream="equal_stream",policy=policy,**v))
    out.update(result["sensitivity"])
    for key, rows in out.items():
        files[key+".csv"] = table(rows)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Write all CSVs to a new directory.")
    args = parser.parse_args()
    check(__debug__,"Run Python without optimization")
    for name,h in json.loads((ROOT/"manifest.json").read_bytes()).items():
        path = (ROOT/name).resolve()
        check(ROOT in path.parents and hashlib.sha256(path.read_bytes()).hexdigest()==h, "Checksum mismatch "+name)
    result = reconstructions()
    files = export(result)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
    for name,payload in files.items():
        raw = payload.encode("utf-8")
        check(raw==(ROOT/"tables"/name).read_bytes(), "Replay differs in "+name)
        if args.output:
            (args.output/name).write_bytes(raw)
    print("Verified",len(files),"tables across 16 historical and 8 fresh streams.")
    print("Primary difference in gaps (percentage points)",
          result["fresh"]["primary"]["means"]["contextual_minus_reph"])
    print("Two-sided paired sign-flip test",result["fresh"]["primary"]["test"])


if __name__ == "__main__":
    main()

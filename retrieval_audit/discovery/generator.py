"""Checkpoint sensitivity on the same edits, with checkpoint-specific old panels."""
from collections import Counter, defaultdict
from math import fsum
from string import hexdigits

from fresh import TEST, QUESTIONS, f32, check
from routing import CONFIGS, P, Q, summarize

KINDS = ("edit", "loc")
CUT = {k: f32(k/1000) for _, k in CONFIGS}
ENGINES = ("mp", "bge")
ALL = [(e, t, q) for e, t in CONFIGS for q in Q]


def digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in hexdigits for c in s)


def hit(row, encoder, mode):
    key = encoder+"_"+mode
    idx = row[key+"_idx"]
    sim = f32(row[key+"_sim"])
    check(type(idx) is int and 0 <= idx < 240 and abs(sim) <= 1.001, "Invalid rank or cosine")
    return idx, sim


def required(row):
    return {str(j) for e,t,q in ALL for j,s in [hit(row,e,q)] if s >= CUT[t]}


def decide(row, label, target, original):
    base = row["base_hash"] == label
    if not original:
        answers = row["answers"]
        check(set(answers) == required(row), "Missing or unused retrieval responses")
        check(all(digest(v) for v in answers.values()), "Malformed answer digest")
    states = {}
    for e,t,q in ALL:
        j, sim = hit(row,e,q)
        admit = sim >= CUT[t]
        correct = base
        if admit:
            observed = row[e+"_"+q+"_hash"] if original else answers[str(j)]
            correct = observed == label
        states[e,t,q] = (j, admit, correct)
    return target, base, states


def stream(src, rows, old, prefixes=P):
    labels = {r["uid"]:r["gold"] for r in src["edits"]}
    indices = {k:i for i,k in enumerate(labels)}
    edits = {r["uid"]:r for r in src["edits"]}
    labels.update({"loc:"+str(i):r["gold"] for i,r in enumerate(src["old"])})
    check(len(indices)==240 and len(labels)==2240, "Wrong number of candidates")
    expected = {(p,k) for p in prefixes for k in labels}
    original = {(x["prefix"],x["uid"]):x for x in old["rows"] if x["prefix"] in prefixes}
    data, original_data, compared = (defaultdict(list) for _ in range(3))
    panels = {p:set() for p in prefixes}
    bodies = {}
    for row in rows:
        uid, p, kind = row["uid"],row["prefix"],row["kind"]
        key = (p,uid)
        check(key in expected, "Duplicate or unknown record")
        expected.remove(key)
        check(digest(row["question_sha256"]) and digest(row["base_hash"]), "Malformed fingerprints")
        check(kind == ("edit" if uid in indices else "loc"), "Invalid population")
        label = labels[uid]
        target = indices.get(uid, -1)
        if kind == "edit":
            check(row["question_sha256"] == edits[uid]["queries"][QUESTIONS.index(p)], "Wrong edit")
        for e in ENGINES:
            hit(row,e,"full")
            j,s = hit(row,e,"body")
            previous_j, previous_s = bodies.setdefault((uid,e),(j,s))
            check(j == previous_j and abs(previous_s-s)<=1e-5 and
                  all((previous_s>=CUT[t])==(s>=CUT[t]) for a,t in CONFIGS if a==e),
                  "Inconsistent retrieval for the same body")
        old_row = original.pop(key, None)
        if old_row is not None:
            check(old_row["question_sha256"] == row["question_sha256"], "Unmatched prompts")
            compared[p,kind].append((old_row,row))
            original_data[p,kind].append(decide(old_row,label,target,True))
        else:
            check(kind == "loc", "Unmatched update")
        if kind == "loc":
            if row["base_hash"] != label:
                check(not row["answers"], "Unscreened old question has retrieval answers")
                continue
            panels[p].add(uid)
        data[p,kind].append(decide(row,label,target,False))
    check(not expected and not original, "Incomplete stream")
    if prefixes == ("contextual",):
        check(panels["contextual"], "Empty old panel")
        return data,original_data,compared,dict(candidates=2000, contextual=len(panels["contextual"]))
    a,b = (panels[p] for p in P)
    panel = dict(candidates=2000,neutral=len(a),contextual=len(b),both=len(a&b),
                 neutral_only=len(a-b),contextual_only=len(b-a))
    check(a and b, "Empty old panel")
    return data,original_data,compared,panel


def changes(c,a,b):
    c["identity_changed"] += a[0] != b[0]
    c["reopened"] += b[1] and not a[1]
    c["closed"] += a[1] and not b[1]
    c["repaired"] += b[2] and not a[2]
    c["new_error"] += a[2] and not b[2]
    c["correct_both"] += a[2] and b[2]
    c["wrong_both"] += not (a[2] or b[2])
    if (a[:2] == b[:2]) or not (a[1] or b[1]):
        check(a[2] == b[2], "Identical prompts produced different outcomes")


def compare(records,e,t,kind):
    c = Counter()
    n = len(records)
    for target,base,states in records:
        c["base_correct"] += base
        for q in Q:
            j,admit,correct = states[e,t,q]
            own = j == target
            c[q+"_correct"] += correct
            c[q+"_admit"] += admit
            for choice,decision in (("admit",admit),("abstain",not admit)):
                c[q+"_"+choice+"_correct"] += decision and correct
                c[q+"_"+choice+"_wrong"] += decision and not correct
            if kind == "edit":
                c[q+"_rank1"] += own
                c[q+"_own_admit"] += own and admit
                c[q+"_own_block"] += own and not admit
                c[q+"_other_admit"] += not own and admit
                c[q+"_wrong_other_top1"] += not own and not correct
                c[q+"_wrong_blocked"] += own and not admit and not correct
                c[q+"_wrong_admitted"] += own and admit and not correct
            else:
                check(base, "Wrong denominator")
                c[q+"_damage"] += not correct
        changes(c, states[e,t,"full"], states[e,t,"body"])
    c["net_correct"] = c["body_correct"]-c["full_correct"]
    if kind == "loc":
        c["net_damage"] = c["body_damage"]-c["full_damage"]
    check(c["net_correct"] == c["repaired"]-c["new_error"], "Net change mismatch")
    for q in Q:
        if kind == "edit":
            errors = sum(c[q+"_wrong_"+k] for k in ("other_top1","blocked","admitted"))
            check(c[q+"_correct"]+errors == n, "Incomplete error decomposition")
        else:
            check(c[q+"_correct"]+c[q+"_damage"] == n, "Wrong damage count")
    return dict(n=n,counts=dict(c),rates={k:100*v/n for k,v in c.items()})


def agreement(pairs,e,t,q,kind):
    # Use every request retained in the first retrieval log, even if
    # the new checkpoint fails the no-record screen on that request.
    c = Counter()
    largest = 0.0
    for before,after in pairs:
        j,s = hit(before,e,q)
        k,v = hit(after,e,q)
        diff = abs(s-v)
        largest = max(largest,diff)
        same = (s>=CUT[t]) == (v>=CUT[t])
        c["n_top1_same"] += j == k
        c["n_gate_same"] += same
        c["n_both_same"] += j == k and same
        c["n_sim_outside_tol"] += diff > 1e-5
    return dict(n_all=240 if kind=="edit" else 2000,n_compared=len(pairs),**c,max_abs_delta=largest)


def totals(rows):
    return {k:(max if k=="max_abs_delta" else sum)(r[k] for r in rows) for k in rows[0]}


def emit_rates(values):
    return {"pct_"+k:format(v,".10f") for k,v in values.items()}


def diagnostics(panels, compared, data, prefixes=P):
    result = defaultdict(list)
    for name,v in [*panels.items(), ("total",totals(list(panels.values())))]:
        result["generator_panels"].append(dict(stream=name,**v))
    for e,t in CONFIGS:
        for p in prefixes:
            for kind in KINDS:
                tag = dict(config=e+"_"+str(t),prefix=p,kind=kind)
                for q in Q:
                    match = {s:agreement(compared[s][p,kind],e,t,q,kind) for s in TEST}
                    for name,x in [*match.items(),("total",totals(list(match.values())))]:
                        rates = {k:100*x["n_"+k]/x["n_compared"] for k in
                                 ("top1_same","gate_same","both_same")}
                        result["generator_agreement"].append(dict(**tag,mode=q,stream=name,
                            **dict(x,max_abs_delta=format(x["max_abs_delta"],".10f")),**emit_rates(rates)))
                blocks = {s:compare(data[s][p,kind],e,t,kind) for s in TEST}
                for name,x in [*blocks.items(),("equal_stream",summarize(list(blocks.values())))]:
                    over = {}
                    if kind == "loc":
                        chosen = blocks.values() if name=="equal_stream" else [x]
                        over = {q+"_over2_streams":sum(k["rates"][q+"_damage"]>2 for k in chosen)
                                for q in Q}
                    result["generator_routing"].append(dict(**tag,stream=name,n=x["n"],
                        **{"count_"+k:v for k,v in x["counts"].items()},**emit_rates(x["rates"]),**over))
    return result


def point(rows, ref, new):
    n_edit = len(rows["edit"])
    n_old = len(rows["loc"])
    c = Counter()
    for kind in KINDS:
        for _,_,states in rows[kind]:
            a,b = states[ref][2],states[new][2]
            c[kind+"_correct"] += b
            c[kind+"_gains"] += b and not a
            c[kind+"_losses"] += a and not b
    errors = n_old - c["loc_correct"]
    return dict(n_edit=n_edit, n_old=n_old, correct=c["edit_correct"], damaged=errors,
                repairs=c["edit_gains"], regressions=c["edit_losses"],
                old_repairs=c["loc_gains"], old_regressions=c["loc_losses"],
                delta_correct=c["edit_gains"]-c["edit_losses"],
                delta_damaged=c["loc_losses"]-c["loc_gains"],
                accuracy_pct=100*c["edit_correct"]/n_edit, damage_pct=100*errors/n_old,
                delta_accuracy_pp=100*(c["edit_gains"]-c["edit_losses"])/n_edit,
                delta_damage_pp=100*(c["loc_losses"]-c["loc_gains"])/n_old,
                over2_streams=int(100*errors>2*n_old))


def grid(data,checkpoint,prefixes=P):
    # Every policy has a comparison against the same encoder's full-query
    # reference. A separate row isolates the final change in cutoff.
    pairs = [(e,800 if e=="mp" else 790,"full",t,q) for e,t,q in ALL]
    pairs.append(("mp",800,"body",754,"body"))
    for p in prefixes:
        for e,rt,rq,t,q in pairs:
            rows = {}
            for s in TEST:
                x = {k:data[s][p,k] for k in KINDS}
                rows[s] = point(x,(e,rt,rq),(e,t,q))
            means = {k:fsum(v[k] for v in rows.values())/len(rows)
                     if k.endswith(("_pct","_pp")) else sum(v[k] for v in rows.values())
                     for k in rows[TEST[0]]}
            for name,row in [*rows.items(),("equal_stream",means)]:
                yield dict(checkpoint=checkpoint,prefix=p,stream=name,encoder=e,
                           reference_mode=rq,reference_milli=rt,mode=q,milli=t,
                           **{k:format(v,".10f") if isinstance(v,float) else v for k,v in row.items()})


def tally(c, n, correct):
    check(type(n)==int and 1<=n<=24, "Invalid decoded length")
    c["n"] += 1
    c["count_at_24"] += n==24
    c["count_exact"] += correct
    c["count_exact_at_24"] += correct and n==24


def lengths(inputs, raw, chat):
    """Separate actual response lengths from outcomes replayed under policy choices."""
    counts = defaultdict(lambda:{s:Counter(n=0,count_at_24=0,count_exact=0,count_exact_at_24=0)
                                 for s in TEST})
    for s in TEST:
        labels = {r["uid"]:r["gold"] for r in inputs[s]["edits"]}
        labels.update({"loc:"+str(i):r["gold"] for i,r in enumerate(inputs[s]["old"])})
        for fmt,rows in (("raw",raw[s]),("chat",chat[s])):
            for row in rows:
                p, kind = row["prefix"], row["kind"]
                gold = labels[row["uid"]]
                known = row["base_hash"] == gold
                check(set(row["answers"])==set(row["n_gen"]), "Response length inventory")
                for k in (kind,"all"):
                    tally(counts[fmt,p,k,"base","",""][s], row["base_n"], known)
                    cond = counts[fmt,p,k,"conditional","",""][s]
                    for j, observed in row["answers"].items():
                        tally(cond,row["n_gen"][j],observed==gold)
                if kind == "loc" and not known:
                    continue
                for e,t,q in ALL:
                    j,v = hit(row,e,q)
                    length,correct = row["base_n"], known
                    if v >= CUT[t]:
                        length = row["n_gen"][str(j)]
                        correct = row["answers"][str(j)] == gold
                    tally(counts[fmt,p,kind,"policy",e+"_"+str(t),q][s],length,correct)
    for (fmt,p,k,call,config,mode),streams in sorted(counts.items()):
        for s in (*TEST,"equal_stream"):
            selected = list(streams.values()) if s=="equal_stream" else [streams[s]]
            count = totals(selected)
            rates = [100*r["count_at_24"]/r["n"] for r in selected if r["n"]]
            values = dict(format=fmt,prefix=p,stream=s,kind=k,call=call,**count,
                          pct_at_24=format(fsum(rates)/len(rates),".10f") if rates else "",
                          pct_at_24_pooled=format(100*count["count_at_24"]/count["n"],".10f") if rates else "",
                          n_defined_streams=len(rates))
            if config:
                values.update(config=config,mode=mode)
            yield values


def short_check(inputs, first, raw, chat):
    check(set(chat)==set(TEST), "Chat inventory")
    selected = ("contextual",)
    panels, compared, new = {},{},{}
    for s in TEST:
        new[s],_,compared[s],panels[s] = stream(inputs[s],chat[s],first[s],selected)
        baseline = {r["uid"]:r for r in raw[s] if r["prefix"]=="contextual"}
        for row in chat[s]:
            original = baseline[row["uid"]]
            check(original["question_sha256"]==row["question_sha256"], "Chat question changed")
            for e,t,q in ALL:
                i,a = hit(original,e,q)
                j,b = hit(row,e,q)
                check(i==j and a==b, "Chat retrieval score or rank changed")
    tables = dict(short_grid=list(grid(new,"7B_chat",selected)),
                  short_routing=diagnostics(panels,compared,new,selected)["generator_routing"],
                  generator_lengths=[],generator_policy_lengths=[])
    for row in lengths(inputs,raw,chat):
        key = "generator_policy_lengths" if row["call"]=="policy" else "generator_lengths"
        tables[key].append(row)
    return tables


def replay(inputs, first, second):
    check(set(first)==set(second)==set(TEST), "Generator streams changed")
    panels, compared, new, original = {},{},{},{}
    for s in TEST:
        new[s],original[s],compared[s],panels[s] = stream(inputs[s],second[s],first[s])
    tables = diagnostics(panels,compared,new)
    tables["generator_grid"] = [*grid(original,"0.6B"),*grid(new,"7B")]
    return tables

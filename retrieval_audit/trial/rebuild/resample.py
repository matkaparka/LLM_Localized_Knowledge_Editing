"""Optional selection replay. Invoke with rebuild.py --resample TOKENIZER_JSON."""
from collections import Counter, defaultdict
import hashlib
import re

from rebuild import STREAMS, norm, require, sha


def terms(text):
    return tuple(re.findall(r"\w+", norm(text)))


STOP = set("""was with which has and a for from did between the are once have at by time new what where how
who this does is about that you when university high school college year city ministry department united
states station district government county company state national club river team""".split())


def content(subject):
    return {t for t in terms(subject) if len(t) >= 3 and not t.isdigit() and t not in STOP}


def allowed(question, answer):
    return (question and answer and question.strip() == question and answer.strip() == answer and
            3 <= len(question) <= 320 and len(answer) <= 75 and norm(question) and norm(answer) and
            norm(answer) not in norm(question) and
            not any(x in question + answer for x in ("\n", "\r", "\t", "<|", "|>", "Q:", "A:")))


def frame(source_rows, flags, manifest, checks):
    rows = list(source_rows)
    seen, anchors, excluded = set(), set(), set()
    keys = Counter()
    loc_answers = {}
    for e, flag in zip(rows, flags, strict=True):
        if flag & 1:
            anchors.add(e.subject_id)
        if flag:
            excluded.add(e.subject_id)
        for i, text in enumerate((e.update, e.rephrase, e.personas, e.loc), 1):
            if flag & (1 << i):
                seen.add(norm(text))
        keys[e.key] += 1
        if e.loc and e.loc_ans:
            q, a = norm(e.loc), norm(e.loc_ans)
            if loc_answers.setdefault(q, a) != a:
                loc_answers[q] = ""
    require(len(anchors) == checks["prior_anchor_ids"], "Prior subject count")
    require(len(seen) == checks["prior_raw_texts"], "Prior text count")
    require(len(seen) + checks["prior_nonmatching_texts"] == manifest["source"]["excluded_text_count"],
            "Prior text total")
    names = {norm(e.subject) for e in rows if e.subject_id in excluded}
    require(len(excluded) == manifest["source"]["excluded_ids"] and
            len(names) == manifest["source"]["excluded_names"], "Historical exclusions")
    candidates = [e for e in rows if e.subject_id not in excluded and norm(e.subject) not in names]
    require(len(candidates) == manifest["sample"]["eligible_by_exclusion"], "Candidate count")
    require(not any(norm(q) in seen for e in candidates for q in (e.update, e.rephrase, e.personas, e.loc)),
            "Historical text overlap")
    return candidates, keys, loc_answers


def repeat(source_rows, flags, manifest, checks, tokenizer_path):
    from tokenizers import Tokenizer
    require(sha(tokenizer_path.read_bytes()) == manifest["tokenizer"], "Tokenizer SHA-256 differs")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def length(s):
        return len(tokenizer.encode(s, add_special_tokens=False).ids)

    def h(*args):
        s = "\x1f".join(map(str, (manifest["seed"],) + args)).encode()
        return int.from_bytes(hashlib.sha256(s).digest()[:8], "big")

    def slots(role, n, *salt):
        return sorted(((g, i) for g in STREAMS for i in range(n)), key=lambda x: h(role, *salt, *x))

    candidates, keys, loc_answers = frame(source_rows, flags, manifest, checks)
    updates, targets = [], set()
    for e in candidates:
        s = norm(e.subject)
        if (len(s) < 6 or keys[e.key] != 1 or len(norm(e.answer)) < 3 or norm(e.answer) in s or
                not allowed(e.update, e.answer) or s not in norm(e.update) or
                length(e.update) > 48 or length(e.answer) > 16):
            continue
        updates.append(e)
        if (all(allowed(q, e.answer) and s in norm(q) and length(q) <= 80
                for q in (e.rephrase, e.personas)) and
                len({norm(e.update), norm(e.rephrase), norm(e.personas)}) == 3):
            targets.add(e.uid)
    require(len(updates) == manifest["sample"]["update_pool"] and
            len(targets) == manifest["sample"]["target_pool"], "Token or QA filter counts")

    updates.sort(key=lambda e: h("target", e.uid))
    by_id, by_token = defaultdict(list), defaultdict(list)
    vocab = {e.uid: content(e.subject) for e in updates}
    for e in updates:
        by_id[e.subject_id].append(e)
        for t in vocab[e.uid]:
            by_token[e.relation_id, t].append(e)

    used, names, texts = set(), set(), set()

    def available(e):
        return e.subject_id not in used and norm(e.subject) not in names

    def claim(e, questions):
        used.add(e.subject_id)
        names.add(norm(e.subject))
        require(not texts.intersection(questions), "Duplicate text")
        texts.update(questions)

    pairs = {g: [] for g in STREAMS}
    others = {g: [] for g in STREAMS}
    examples = {g: [] for g in STREAMS}
    old = {g: [] for g in STREAMS}
    for kind, size in (("same_subject", 25), ("same_relation", 75)):
        remaining = slots("slot", size, kind)
        for t in updates:
            if t.uid not in targets or not available(t):
                continue
            tq = {norm(t.update), norm(t.rephrase), norm(t.personas)}
            if tq & texts:
                continue

            def permitted(d):
                if (not available(d) or norm(d.answer) == norm(t.answer) or
                        norm(d.update) in texts or norm(d.update) in tq):
                    return False
                if kind == "same_subject":
                    return (d.subject_id == t.subject_id and norm(d.subject) == norm(t.subject) and
                            d.relation_id != t.relation_id)
                return (d.subject_id != t.subject_id and norm(d.subject) != norm(t.subject) and
                        d.relation_id == t.relation_id)

            if kind == "same_subject":
                pool = [d for d in by_id[t.subject_id] if permitted(d)]
                if not pool:
                    continue
                match = min(pool, key=lambda d: h("pair", t.uid, d.uid))
            else:
                words = vocab[t.uid]
                pool = {d.uid: d for w in sorted(words) for d in by_token[t.relation_id, w] if permitted(d)}
                if not pool:
                    continue

                def distance(d):
                    x = vocab[d.uid]
                    return -len(words & x) / len(words | x), h("pair", t.uid, d.uid)

                match = min(pool.values(), key=distance)
            g, _ = remaining.pop()
            claim(t, tq)
            claim(match, [norm(match.update)])
            pairs[g].append((t.uid, match.uid))
            others[g].append(match.uid)
            if not remaining:
                break
        require(not remaining, "Insufficient competitor pairs")

    remaining = slots("index", 1000)
    for e in sorted(updates, key=lambda e: h("background", e.uid)):
        if not available(e) or norm(e.update) in texts:
            continue
        g, _ = remaining.pop()
        others[g].append(e.uid)
        claim(e, [norm(e.update)])
        if not remaining:
            break
    require(not remaining, "Insufficient index records")

    count = 0
    for e in sorted(updates, key=lambda e: h("shot", e.uid)):
        if not available(e) or norm(e.update) in texts or length(e.update) > 22 or length(e.answer) > 6:
            continue
        g = STREAMS[count % len(STREAMS)]
        examples[g].append(e.uid)
        claim(e, [norm(e.update)])
        count += 1
        if count == 2 * len(STREAMS):
            break
    require(count == 2 * len(STREAMS), "Insufficient examples")

    lookup = defaultdict(set)
    for s in names:
        seq = terms(s)
        if seq:
            lookup[seq[0]].add(seq)

    def mentions(text):
        seq = terms(text)
        return any(seq[i:i+len(x)] == x for i, key in enumerate(seq) for x in lookup.get(key, ()))

    remaining = slots("old", 1000)
    for e in sorted(candidates, key=lambda e: h("donor", e.uid)):
        if not available(e) or not norm(e.subject) or not allowed(e.loc, e.loc_ans):
            continue
        q = norm(e.loc)
        if (q in texts or not loc_answers.get(q) or mentions(e.loc) or
                length(e.loc) > 64 or length(e.loc_ans) > 16):
            continue
        g, _ = remaining.pop()
        old[g].append(e.uid)
        claim(e, [q])
        if not remaining:
            break
    require(not remaining, "Insufficient locality records")
    require(len(used) == len(names) == manifest["sample"]["unique_subjects_including_donors"] and
            len(texts) == manifest["sample"]["normalized_texts"], "Unexpected subject or text overlap")

    results = {}
    for g in STREAMS:
        other = sorted(others[g], key=lambda uid: h("indexorder", g, uid))
        positions = {uid: i + 100 for i, uid in enumerate(other)}
        target = [[uid, positions[d]] for uid, d in sorted(pairs[g], key=lambda p: h("targetorder", g, p[0]))]
        results[g] = dict(targets=target, other=other, shots=examples[g], loc_hidden=old[g])
    return results

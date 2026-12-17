"""Equal-stream scoring and development selection. Adapted from the frozen analysis."""
from collections import Counter
from fractions import Fraction
from itertools import product
import struct
import math
import re

DEV = ("D0", "D1")
TEST = tuple(f"T{i}" for i in range(6))
QUESTIONS = ("upd", "reph", "neutral", "contextual", "pers")
MIXES = ("mix10", "mix50")
METRICS = (*QUESTIONS, "all_three", "controlled", *MIXES, "damage")
RETRIEVERS = ("mp", "bge")
MEMORIES = ("kt", "strict")
GRID = (*range(500, 1001, 2), 1010)
CAP = 2
N_EDITS = 240


def check(condition, message):
    if not condition:
        raise ValueError(message)


def f32(x):
    return struct.unpack('!f', struct.pack('!f', x))[0]


def clean(obj):
    """Round once, for output only. All decisions use rational arithmetic."""
    if isinstance(obj, Fraction):
        return round(float(obj), 10)
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def avg(values):
    values = list(values)
    check(len(values) > 0, 'Empty mean')
    return sum(values, Fraction()) / len(values)


def pct(n, total):
    return Fraction(100 * n, total)


def bit(v):
    return type(v) in (int, bool) and v in (0, 1)


def validate_stream(name, data, bank, expected_n=N_EDITS):
    check(data['name'] == name == bank['name'], f'{name}: wrong input stream')
    ids = [x['uid'] for x in bank['edits']]
    check(len(set(ids)) == len(ids) == expected_n, f'{name}: incomplete edit bank')
    order = {uid: i for i, uid in enumerate(ids)}
    edits = {uid: {} for uid in ids}
    old = {}
    for r in data['rows']:
        kind, uid = r['kind'], r['uid']
        check(isinstance(uid, str) and uid, f'{name}: invalid UID')
        check(all(bit(r[k]) for k in ('base', 'kt', 'strict', 'kt_fire', 'strict_fire',
                                      'mp', 'bge', 'mp_own', 'bge_own')), f'{name}: nonbinary outcome')
        if kind == 'loc':
            check(re.fullmatch(r'loc:(0|[1-9][0-9]*)', uid) and int(uid[4:]) < len(bank['loc_hidden'])
                  and uid not in old and r['base'] == 1, f'{name}: duplicate or invalid old item {uid}')
            old[uid] = r
        else:
            check(uid in edits and kind in QUESTIONS and kind not in edits[uid],
                  f'{name}: unexpected edit or duplicate pair {uid}/{kind}')
            edits[uid][kind] = r
        for engine in RETRIEVERS:
            sim = r[engine + '_sim']
            check(type(sim) in (int, float) and math.isfinite(sim) and -1.0001 <= sim <= 1.0001,
                  f'{name}: invalid cosine')
            r[engine + '_sim'] = f32(sim)
            i = r[engine + '_idx']
            check(type(i) is int and 0 <= i < expected_n, f'{name}: invalid index')
            check(r[engine + '_own'] == (i == order.get(uid)), f'{name}: own-hit inconsistency {uid}/{kind}')
    check(old and all(set(group) == set(QUESTIONS) for group in edits.values()),
          f'{name}: old panel empty or incomplete matched edits')
    return {'edits': edits, 'old': old}


def disjoint(streams):
    seen = set()
    for name, stream in streams.items():
        overlap = seen.intersection(stream['edits'])
        check(not overlap, f'{name}: edit UID reused across streams')
        seen.update(stream['edits'])


def score(row, engine, cutoff=None):
    if engine in RETRIEVERS and row[engine+'_sim'] < cutoff:
        return row['base']
    return row[engine]


def candidate(streams, engine, milli=None):
    cut = None if milli is None else f32(milli / 1000)
    dev = {}
    for name, stream in streams.items():
        groups, old = stream['edits'], stream['old']
        hits = sum(score(g['reph'], engine, cut) for g in groups.values())
        damaged = sum(1 - score(row, engine, cut) for row in old.values())
        dev[name] = dict(correct_reph=hits, n=len(groups), damaged=damaged, n_loc=len(old))
    acc = avg(pct(x['correct_reph'], x['n']) for x in dev.values())
    damage = avg(pct(x['damaged'], x['n_loc']) for x in dev.values())
    return dict(engine=engine, milli=milli, reph=acc, damage=damage, within_budget=damage <= CAP,
                counts=dev)


def choose(entries, pref):
    eligible = [e for e in entries if e['within_budget']]
    def key(e):
        # For each retriever only, prefer the larger threshold after ties.
        priority = -pref.index(e['engine'])
        tail = (priority, e['milli'] or 0)
        return (e['reph'], -e['damage'], *tail) if eligible else (-e['damage'], e['reph'], *tail)
    return max(eligible or entries, key=key)


def select(streams, provenance):
    check(tuple(sorted(streams)) == DEV, 'Selection requires exactly D0 and D1')
    disjoint(streams)
    grid = {m: [candidate(streams, m, t) for t in GRID] for m in RETRIEVERS}
    winners = {m: choose(grid[m], (m,)) for m in RETRIEVERS}
    memory = [candidate(streams, m) for m in MEMORIES]
    return dict(development=provenance,
                units='percent, milli is threshold times 1000', cap=CAP,
                grid=grid, memory_candidates=memory, by_retriever=winners,
                retrieval=choose(list(winners.values()), RETRIEVERS), memory=choose(memory, MEMORIES))


def explain(row, engine, cutoff, counts):
    """Partition wrong answers by top-1 rank, rejection of the own hit, or generation."""
    y = score(row, engine, cutoff)
    counts['wrong'] += 1-y
    if engine in RETRIEVERS:
        own = row[engine + '_own']
        passed = row[engine + '_sim'] >= cutoff
        counts['other_top1'] += int(not own)
        counts['own_blocked'] += int(own and not passed)
        counts['own_admitted'] += int(own and passed)
        counts['wrong_other_top1'] += int(not own and not y)
        counts['wrong_blocked'] += int(own and not passed and not y)
        counts['wrong_admitted'] += int(own and passed and not y)
        counts['wrong_blocked_correct_if_admitted'] += int(own and not passed and not y and row[engine])
        counts['other_admitted'] += int(not own and passed)
        counts['other_blocked'] += int(not own and not passed)
    elif engine in MEMORIES:
        fire = row[engine+'_fire']
        counts['fired'] += fire
        counts['wrong_fired'] += int(fire and not y)
        counts['wrong_no_fire'] += int(not fire and not y)
    return y


def summarize_stream(stream, engine, milli=None):
    cut = None if milli is None else f32(milli / 1000)
    groups, old = stream['edits'], stream['old']
    n, n_loc = len(groups), len(old)
    hits, dist = Counter(), {k: Counter() for k in QUESTIONS}
    for group in groups.values():
        flags = {k: explain(group[k], engine, cut, dist[k]) for k in QUESTIONS}
        hits.update(flags)
        hits['all_three'] += int(all(flags[k] for k in ('upd', 'reph', 'pers')))
        hits['controlled'] += int(all(flags[k] for k in ('reph', 'neutral', 'contextual')))
    for k in QUESTIONS:
        d = dist[k]
        check(d['wrong'] == n-hits[k], 'Wrong answer count mismatch')
        if engine in RETRIEVERS:
            check(d['other_top1']+d['own_blocked']+d['own_admitted'] == n
                  and d['wrong_other_top1']+d['wrong_blocked']+d['wrong_admitted'] == d['wrong'],
                  'Failure counts do not partition retrieved questions')
    acc = {k: pct(v, n) for k, v in hits.items()}
    acc['mix10'] = (9*acc['reph']+acc['pers']) / 10
    acc['mix50'] = (acc['reph']+acc['pers']) / 2
    damaged = sum(1-score(r, engine, cut) for r in old.values())
    acc['damage'] = pct(damaged, n_loc)
    exposure = (sum(r[engine+'_fire'] for r in old.values()) if engine in MEMORIES else
                sum(r[engine+'_sim'] >= cut for r in old.values()) if engine in RETRIEVERS else 0)
    return dict(n=n, n_loc=n_loc, damaged=damaged, old_active=exposure, hits=hits, rates=acc,
                within_budget=acc['damage'] <= CAP, decomposition_counts=dist)


def summarize(streams, engine, milli=None):
    rows = {name: summarize_stream(v, engine, milli) for name, v in streams.items()}
    means = {k: avg(r['rates'][k] for r in rows.values()) for k in METRICS}
    dist = {}
    first = next(iter(rows.values()))
    for k in QUESTIONS:
        dist[k] = {feature: avg(pct(r['decomposition_counts'][k][feature], r['n']) for r in rows.values())
                   for feature in first['decomposition_counts'][k]}
    return dict(engine=engine, milli=milli, streams=rows, mean=means, within_budget=means['damage'] <= CAP,
                over_budget_streams=[s for s, v in rows.items() if not v['within_budget']],
                mean_decomposition=dist, mean_old_active=avg(pct(v['old_active'], v['n_loc']) for v in rows.values()))


def exact_sign_flip(differences):
    """All 64 paired stream sign assignments, ties included. Exact rational comparisons."""
    check(len(differences) == 6, 'Primary test requires all six paired streams')
    observed = abs(sum(differences))
    extreme = sum(abs(sum(v*s for v, s in zip(differences, signs))) >= observed
                  for signs in product((-1, 1), repeat=6))
    return dict(extreme=extreme, assignments=64, p_two_sided=Fraction(extreme, 64))


def compare(retrieval, memory, primary=False):
    gaps = {}
    for stream in TEST:
        r = retrieval['streams'][stream]['rates']
        m = memory['streams'][stream]['rates']
        delta = {k: r[k] - m[k] for k in METRICS}
        delta['contextual_minus_reph'] = delta['contextual'] - delta['reph']
        delta['neutral_minus_reph'] = delta['neutral'] - delta['reph']
        delta['contextual_minus_neutral'] = delta['contextual'] - delta['neutral']
        gaps[stream] = delta
    result = dict(streams=gaps, means={k: avg(d[k] for d in gaps.values()) for k in gaps[TEST[0]]})
    if primary:
        values = [d['contextual_minus_reph'] for d in gaps.values()]
        result['test'] = exact_sign_flip(values)
        result['definition'] = '(retrieval - memory) contextual minus (retrieval - memory) reph'
        result['nonzero_streams'] = sum(x != 0 for x in values)
        result['both_test_means_within_budget'] = retrieval['within_budget'] and memory['within_budget']
    return result


def evaluate_streams(streams, selected):
    check(tuple(sorted(streams)) == TEST, 'Do not drop test streams')
    retr, mem = selected['retrieval'], selected['memory']
    arms = {m: summarize(streams, m, x['milli']) for m, x in selected['by_retriever'].items()}
    arms.update({m: summarize(streams, m) for m in MEMORIES})
    arms['fixed_mp080'] = summarize(streams, 'mp', 800)
    arms['transfer_mp0754'] = summarize(streams, 'mp', 754)
    arms['base'] = summarize(streams, 'base')
    a, b = arms[retr['engine']], arms[mem['engine']]
    main = compare(a, b, primary=True)
    main['both_dev_means_within_budget'] = retr['within_budget'] and mem['within_budget']
    return dict(units='percent and percentage points, p_two_sided in 0..1',
                picked_retrieval=retr, picked_memory=mem, arms=arms,
                primary=main, fixed_comparison=compare(arms['fixed_mp080'], arms['kt']),
                transferred_comparison=compare(arms['transfer_mp0754'], arms['kt']))

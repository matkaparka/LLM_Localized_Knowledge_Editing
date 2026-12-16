"""Five-fold regression check using the damage on local old questions."""
from functools import lru_cache
from statistics import mean
import hashlib
import struct


def cut(t):return struct.unpack('f',struct.pack('f',t/1000))[0]


def project(src,top):
    at=src['bits']
    get=lambda j:(top[j][0],int(at['rag:1:0.7'][j]),int(at['none'][j]))
    return {i:get(i) for i in src['loc']},[[get(group[key]) for key in ('upd','reph','pers')] for group in src['pairs'].values() if len(group)==3]


def fresh(z):
    known={};edit={}
    for r in z['rows']:
        score=(r['mp_sim'],r['mp'],r['base'])
        if r['kind']=='loc':
            known[int(r['uid'].split(':')[-1])]=score
        else:
            edit.setdefault(r['uid'],{})[r['kind']]=score
    return known,[[e[k] for k in ('upd','reph','pers')] for e in edit.values()]


def per(name,known,edits):
    assert known and all(k[-1] for k in known.values())
    order=sorted(known,key=lambda i:hashlib.sha256(f'ipm-budget-v1|{name}|{i}'.encode()).digest())
    def answer(r,t):return r[1] if r[0]>=cut(t) else r[2]
    def errors(ids,t):return sum(not answer(known[i],t) for i in ids)
    @lru_cache(None)
    def score_edits(t):
        triples=[[answer(q,t) for q in e] for e in edits]
        return dict(original=100*mean(a for a,b,c in triples),
                    ordinary=100*mean(b for a,b,c in triples),
                    persona=100*mean(c for a,b,c in triples),
                    all_three=100*mean(all(x) for x in triples))
    def policy(start,budget=None):
        folds=[]
        for f in range(5):
            hold=order[f::5]
            train=sorted(set(order)-set(hold))
            assert hold and set(hold).isdisjoint(train)
            if budget is None:
                t=start
            else:
                # The only old questions that can fail are those changed by an accepted top hit.
                # Monotone prefix of a sorted score list; floor target*n allowed.
                hits=sorted([known[i][0] for i in train if not known[i][1] and known[i][0]>=cut(start)],reverse=True)
                allowed=budget*len(train)//100
                t=next(x for x in [*range(start,1001,2),1010] if len(hits)<=allowed or hits[allowed]<cut(x))
                assert errors(train,t)<=allowed
                if t>start: assert errors(train,1000 if t==1010 else t-2)>allowed
            folds.append(dict(fold=f,threshold=t/1000,calibration=len(train) if budget else 0,
                          starting_retrievals=sum(known[i][0]>=cut(start) for i in train) if budget else 0,
                          cal_damage=errors(train,t) if budget else None,held=len(hold),bad=errors(hold,t),
                          **score_edits(t)))
        bad=sum(z['bad'] for z in folds)
        return dict(folds=folds,n=len(known),n_edits=len(edits),wrong=bad,damage=100*bad/len(known),
                    **{k:mean(z[k] for z in folds) for k in ['threshold','original','ordinary','persona','all_three','calibration','starting_retrievals']})
    return dict(historical=policy(800),fine=policy(754),local2=policy(754,2),buffer1=policy(754,1))


def summarize(data):
    out={}
    for k in ('historical','fine','local2','buffer1'):
        rows=[d[k] for d in data.values()]
        out[k]=dict(**{n:mean(z[n] for z in rows) for n in ('threshold','damage','original','ordinary','persona','all_three','calibration','starting_retrievals')},
                    n=sum(z['n'] for z in rows),bad=sum(z['wrong'] for z in rows),over=sum(z['damage']>2 for z in rows))
    return out

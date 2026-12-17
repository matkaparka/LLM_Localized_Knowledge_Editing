"""Adjacent comparisons for the template-removal diagnostic."""
from collections import Counter
import math
import csv
import io
from fresh import check, f32

P = ("neutral", "contextual")
Q = ("full", "body")
CONFIGS = (("bge", 790), ("mp", 800), ("mp", 754))


def paired(rows,kind,enc,milli):
    n=len(rows)
    threshold=f32(milli/1000)
    c=Counter()
    for row in rows:
        states={}
        base=row['base']
        c['base_correct']+=base
        for mode in Q:
            idx,sim,raw=row[enc+'_'+mode]
            admit=sim>=threshold
            correct=raw if admit else base
            own=idx==row['idx']
            states[mode]=(idx,admit,correct)
            c[mode+'_correct']+=correct
            c[mode+'_admit']+=admit
            if kind=='edit':
                c[mode+'_rank1']+=own
                c[mode+'_own_admit']+=(own and admit)
                c[mode+'_own_block']+=(own and not admit)
                c[mode+'_other_admit']+=(not own and admit)
                c[mode+'_missed_gain']+=(not admit and not base and raw)
            else:
                check(base,'old panel must start correct')
                c[mode+'_damage']+=not correct
        ia,aa,ca=states['full']
        ib,ab,cb=states['body']
        c['identity_changed']+=ia!=ib
        c['reopened']+=(ab and not aa)
        c['closed']+=(aa and not ab)
        c['repaired']+=(cb and not ca)
        c['new_error']+=(ca and not cb)
        c['correct_both']+=(ca and cb)
        c['wrong_both']+=(not ca and not cb)
        if not aa and not ab:
            check(ca==cb,'both abstained but answer changed')
        if ia==ib and aa==ab:
            check(ca==cb,'unchanged prompt result inconsistent')
    c['net_correct']=c['body_correct']-c['full_correct']
    check(c['net_correct']==c['repaired']-c['new_error'],'net imbalance')
    check(n==sum(c[k] for k in ('repaired','new_error','correct_both','wrong_both')),'bad pair table')
    for mode in Q:
        if kind=='edit':
            check(c[mode+'_rank1']==c[mode+'_own_admit']+c[mode+'_own_block'],'own decomposition')
            check(c[mode+'_admit']==c[mode+'_own_admit']+c[mode+'_other_admit'],'admission decomposition')
        else:
            check(c[mode+'_correct']+c[mode+'_damage']==n,'damage denominator')
    return dict(n=n,counts=dict(c),rates={k:100*v/n for k,v in c.items()})


def summarize(streams):
    n=len(streams)
    check(n>0,'no streams')
    keys=list(streams[0]['rates'])
    check(all(set(r['rates'])==set(keys) for r in streams),'inconsistent metrics')
    counts={k:sum(r['counts'][k] for r in streams) for k in keys}
    rates={k:math.fsum(r['rates'][k] for r in streams)/n for k in keys}
    return dict(n=sum(r['n'] for r in streams),counts=counts,rates=rates)


def compute(data):
    result={}
    for enc,milli in CONFIGS:
        label=enc+'_'+str(milli)
        result[label]={}
        for p in P:
            result[label][p]={}
            for kind in ('edit','loc'):
                streams={name:paired(data[name][p][kind],kind,enc,milli) for name in data}
                result[label][p][kind]=dict(streams=streams,equal_stream=summarize(list(streams.values())))
    return result


def csv_output(results):
    rows=[]
    for label,conditions in results.items():
        for p,kinds in conditions.items():
            for kind,r in kinds.items():
                for name,x in [*r['streams'].items(),('equal_stream',r['equal_stream'])]:
                    rows.append(dict(config=label,prefix=p,kind=kind,stream=name,n=x['n'],
                        **{'count_'+k:v for k,v in x['counts'].items()},
                        **{'pct_'+k:format(v,'.10f') for k,v in x['rates'].items()}))
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()

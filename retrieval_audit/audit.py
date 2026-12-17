"""Post-protocol deterministic call accounting. No further inference."""
import analyze as a
import hashlib
from collections import defaultdict,Counter
from itertools import product
from statistics import mean
a.data=defaultdict(dict)
for st in a.D+a.S:a.load(st)
for model,e in product(a.models.values(),a.encs):
    out=Counter()
    for s in a.S:
        for j,(start,stop) in enumerate([(0,200),(200,1200)]):
            t=Counter()
            jobs=[]
            for f,b in zip(a.data[model,e,'full'][s][start:stop],a.data[model,e,'body'][s][start:stop]):
                assert f['i']==b['i']
                diff=Counter();vals={}
                for q,c in ((f,-1),(b,1)):
                    diff[q['k']]+=c*q['band']
                    vals[q['k']]=q['delta']*(-1 if j else 1)
                t['n']+=1;t['all']+=len(diff)
                t['total_band']+=f['band']+b['band']
                t['unique_band']+=len({q['k'] for q in (f,b) if q['band']})
                t['base_correct']+=int(f['base']==1)
                t['body_band_base_wrong']+=int(not b['base'] and b['band'])
                t['body_band_base_correct']+=int(b['base'] and b['band'])
                t['both_same']+=int(f['band'] and b['band'] and f['k']==b['k'])
                t['both_changed']+=int(f['band'] and b['band'] and f['k']!=b['k'])
                t['same']+=int(f['k']==b['k'])
                t['body_same_loss']+=int(f['k']==b['k'] and b['band'] and b['delta']==-1)
                t['same_eff']+=int(f['k']==b['k'])*(b['delta']*b['band']-f['delta']*f['band'])*(-1 if j else 1)
                t['body_band']+=int(b['band'])
                t['body_hit']+=int(b['band'] and b['hit'])
                t['full_hit']+=int(f['band'] and f['hit'])
                t['from_band_above']+=int(f['band'] and b['high'])
                t['from_band_below']+=int(f['band'] and not b['low'])
                t['from_below_band']+=int(not f['low'] and b['band'])
                t['from_above_band']+=int(f['high'] and b['band'])
                t['from_miss_to_admit']+=int(not f['high'] and b['high'])
                t['from_admit_to_miss']+=int(f['high'] and not b['high'])
                t['same_both_correcttop']+=int(f['hit'] and b['hit'])
                u,v=(0,1) if j else (-b['base'],1-b['base'])
                for k,coeff in diff.items():
                    t['need']+=abs(coeff)
                    t['lower']+=min(coeff*u,coeff*v);t['upper']+=max(coeff*u,coeff*v)
                    t['observed']+=coeff*vals[k]
                    if coeff:
                        # Order fixed from identifiers only. No consultation of answers.
                        order=hashlib.sha256(f"{s}/{f['i']}/{k}".encode('ascii')).digest()
                        jobs.append((order,min(coeff*u,coeff*v),max(coeff*u,coeff*v),coeff*vals[k]))
            assert t['upper']-t['lower']==t['need']==t['total_band']-2*t['both_same']
            assert t['lower']<=t['observed']<=t['upper'] and t['need']<=t['all']
            lo=t['lower'];hi=t['upper'];used=0
            for _,lb,ub,value in sorted(jobs):
                if lo>0 or hi<0 or lo==hi:break
                lo+=value-lb;hi+=value-ub;used+=1
            assert lo<=t['observed']<=hi and a.sign(lo)==a.sign(hi)==a.sign(t['observed'])
            assert used<=len(jobs)==t['need']
            t['until_sign']=used
            a.save('audit_stream',dict(model=model,encoder=e,stream=s,panel='D' if j else 'A',**t))
    for p in ['A','D','AD']:
        rr=[r for r in a.rows['audit_stream'] if r['model']==model and r['encoder']==e and r['panel'] in p]
        a.save('audit_totals',dict(model=model,encoder=e,panel=p,**{k:sum(r[k] for r in rr) for k in rr[0] if k not in ('model','encoder','stream','panel') and (p!='AD' or k in ('all','total_band','unique_band','need','until_sign','n'))}))
del a.rows['panels']

# Exploratory reweighting motivated by the observed routing counts.
# Change only the mixture of update probes. Baseline-correct old panels stay fixed.
from fractions import Fraction
for model,e,mode in product(a.models.values(),a.encs,('full','body')):
    streams=[]
    for s in a.S:
        q=a.data[model,e,mode][s]
        def net(xx):return Fraction(100*sum(v['delta']*v['band'] for v in xx),len(xx))
        streams.append((net(q[:100]),net(q[100:200]),-net(q[200:])))
    for s,(x,y,d) in zip(a.S+['mean'],streams+[tuple(mean(xx) for xx in zip(*streams))]):
        t=(d-x)/(y-x) if y!=x else None
        a.save('mix',dict(model=model,encoder=e,search=mode,stream=s,plain_pp=float(x),persona_pp=float(y),damage_pp=float(d),cross=float(t) if t is not None else '',interior=int(t is not None and 0<t<1),choose_low_plain=int(x>d),choose_low_half=int((x+y)/2>d),choose_low_persona=int(y>d)))
a.write()

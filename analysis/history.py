"""Historical threshold sensitivity, replayed from frozen correctness bits and similarities."""
from statistics import mean
from fresh import check, f32

KT = "kt:1000:0.02:0.90"
COARSE = "rag:1:0.8"
BASE = "none"
SCOPES = ("all", "exclude_april_flags", "exclude_feb2_and_april")
GRID = tuple(range(700, 801, 2))
MEASURES = ("original", "ordinary", "persona", "all_three", "mix10", "mix50", "damage", "selection_ordinary")


def gate_counts(top, k, t):
    """Historical retrieval uses cosine >= cutoff. The scalar is compared in FP32."""
    cut = f32(t/1000)
    if k==1:
        return bytes(int(v[0]>=cut) for v in top)
    check(k==2, 'bad k')
    return bytes(int(v[0]>=cut)+int(v[1]>=cut) for v in top)


def reconstruct(bits, count):
    """Each cardinality gives one historical model prompt, assuming the prefix certificate."""
    src = [bits['none'],bits['rag:1:0.7'],bits['rag:2:0.7']]
    return ''.join(src[c][i] for i,c in enumerate(count))


def matched(src,scope):
    flags=set(src['flags'])
    rows=[]
    eligible=[]
    check(scope in SCOPES,'unknown scope')
    for uid, group in src['pairs'].items():
        if scope=='exclude_april_flags' and uid in flags:
            continue
        if scope=='exclude_feb2_and_april' and uid.startswith(('1:','4:')):
            continue
        if 'reph' in group:
            eligible.append(group['reph'])
        if len(group)==3:
            rows.append(tuple(group[k] for k in ('upd','reph','pers')))
    check(rows and eligible, f'empty subgroup {scope}')
    return rows,eligible


def metrics(ok, loc, subset):
    rows, eligible=subset
    n=len(rows)
    count=[0,0,0,0]
    for i,j,k in rows:
        u,r,p=(ok[t]=='1' for t in (i,j,k))
        count[0]+=u
        count[1]+=r
        count[2]+=p
        count[3]+=(u and r and p)
    u,r,p,all_three=(100*v/n for v in count)
    return dict(n=n,n_loc=len(loc),n_reph=len(eligible),
                original=u,ordinary=r,persona=p,all_three=all_three,
                mix10=.9*r+.1*p,mix50=(r+p)/2,
                damage=100*sum(ok[t]=='0' for t in loc)/len(loc),
                selection_ordinary=100*sum(ok[t]=='1' for t in eligible)/len(eligible))


def aggregate(rows):
    check(len(rows)==8,'expected 8 streams')
    avg={k:mean(r[k] for r in rows.values()) for k in MEASURES}
    sizes={k:sum(r[k] for r in rows.values()) for k in ('n','n_reph','n_loc')}
    return dict(**sizes,**avg,within_budget=avg['damage']<=2.0,
                over_budget_streams=[s for s,r in rows.items() if r['damage']>2.0])


def arm_bits(data, k, t):
    return {s:reconstruct(src['bits'],gate_counts(top,k,t)) for s,(src,top) in data.items()}


def by_stream(data, bits, subs):
    return {s:metrics(ok,data[s][0]['loc'],subs[s]) for s,ok in bits.items()}


def choose(grid,k=None):
    candidates=[r for r in grid if k is None or r['k']==k]
    feasible=[r for r in candidates if r['damage']<=2.0]
    if feasible:
        return min(feasible,key=lambda r:(-r['selection_ordinary'],r['damage'],r['k'],r['milli']))
    return min(candidates,key=lambda r:(r['damage'],-r['selection_ordinary'],r['k'],r['milli']))


def contrast(r, m):
    """One stream or two equal-stream means. Deltas in percentage points."""
    d={k:r[k]-m[k] for k in MEASURES}
    left,right=d['ordinary'],d['persona']
    x=left/(left-right) if left!=right and left*right<=0 else None
    return dict(delta_retrieval_minus_memory=d,crossing_fraction=x,
                coincide_all_mixes=left==right==0)


def pair_summary(r,m):
    paired={s:contrast(r['streams'][s], m['streams'][s]) for s in r['streams']}
    main=contrast(r['mean'],m['mean'])
    direction={}
    for key in MEASURES:
        vals=[v['delta_retrieval_minus_memory'][key] for v in paired.values()]
        loo=[mean(vals[:i]+vals[i+1:]) for i in range(len(vals))]
        direction[key]=dict(positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),
                            tied=sum(v==0 for v in vals),leave_one_stream_out=[min(loo),max(loo)])
    return dict(**main,paired_streams=paired,directions=direction)


def summarize(data, choices,scope):
    subs={s:matched(src,scope) for s,(src,top) in data.items()}
    arms={}
    for label,a in [('coarse',COARSE),('memory',KT),('baseline',BASE)]:
        rows=by_stream(data,{s:src['bits'][a] for s,(src,_) in data.items()},subs)
        arms[label]=dict(config=a,mean=aggregate(rows),streams=rows)
    for name,r in choices.items():
        k,t=r['k'],r['milli']
        rows=by_stream(data,arm_bits(data,k,t),subs)
        arms[name]=dict(config=f'rag:{k}:{t/1000:.3f}',mean=aggregate(rows),streams=rows)
    return dict(arms=arms,comparisons={k:pair_summary(arms[k],arms['memory']) for k in ['coarse',*choices]})

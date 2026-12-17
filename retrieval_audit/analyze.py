"""Recompute the new study from routing scores and normalized answer hashes. Python 3.11+."""
import json,gzip,csv,random,math,struct,hashlib,statistics,itertools,sys
from pathlib import Path
from fractions import Fraction
from collections import defaultdict,Counter
from statistics import mean
H=Path(__file__).resolve().parent
T=H/'tables'
T.mkdir(exist_ok=True)
OUT=H/'trial'/'outputs'
def fp(x):return struct.unpack('f',struct.pack('f',x))[0]
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=digest(H/'trial'/'LOCK.json')
assert read(OUT/'env.json')['lock']==lock
D=['D'+str(i) for i in range(4)]
S=['T'+str(i) for i in range(12)]
encs={'mp':(.754,.800),'bge':(.744,.790)}
models={'writer':'7B','qwen':'0.6B'}
policies=['never','always','top','gap','lsmv']
rows=defaultdict(list)
def save(name,row):rows[name].append(row)
def write():
    for name,records in rows.items():
        with (T/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(records)
def sign(v):
    return (v>0)-(v<0)
def sig(xs,direction):
    a=sum(x*direction>0 for x in xs); b=sum(x*direction<0 for x in xs)
    return a,b,len(xs)-a-b,sum(math.comb(a+b,i) for i in range(a,a+b+1))/2**(a+b)
def perc(v,p):
    a=(len(v)-1)*p;i=int(a)
    return v[i]+(v[i+1]-v[i])*(a-i)
def ci(v):
    rng=random.Random(20261217)
    xs=sorted(sum(rng.choices(v,k=len(v)))/len(v) for _ in range(50000))
    return mean(v),perc(xs,.025),perc(xs,.975)
def load(st):
    allr={}
    for e in encs:
        d=read(OUT/(e+'_'+st+'.json.gz'))
        assert d['lock']==lock
        for mode in ('full','body'):
            r=allr[e,mode]=d['routes'][mode]
            assert len(r)==1200
            for i,(k,s,rank) in enumerate(r):
                assert 0<=k<1200 and len(s)==10 and sorted(s,reverse=True)==s and all(math.isfinite(x) and x==fp(x) for x in s)
                assert (i<200 and 1<=rank<=1200 and (rank==1)==(k==i%100)) or (i>=200 and rank==0)
    gs=None
    for a,model in models.items():
        d=read(OUT/(a+'_'+st+'.json.gz'))
        assert d['lock']==lock
        gold=d['gold'];base=d['base'];strata=d['strata']
        assert gs is None or gs==(gold,strata)
        gs=gold,strata
        assert len(gold)==len(base)==1200 and len(strata)==100
        assert Counter(s[0] for s in strata)=={'same_subject':25,'same_relation':75}
        assert all(100<=int(k)<1200 for _,k in strata)
        def valid(h):return len(h)==64 and int(h,16)>=0
        assert all(valid(h) for h in gold) and all(valid(h) and 0<n<=24 for h,n in base)
        eligible=[i for i in range(1200) if i<200 or gold[i]==base[i][0]]
        assert len(eligible)>200
        cond={(i,k):h for i,k,h,n in d['cond'] if valid(h) and 0<n<=24}
        assert len(cond)==len(d['cond']) and set(cond)=={(i,r[i][0]) for i in eligible for r in allr.values()}
        save('panels',dict(model=model,stream=st,old=len(eligible)-200,baseline_calls=len(base),conditional_calls=len(cond),baseline_limit=sum(n==24 for _,n in base),conditional_limit=sum(n==24 for _,_,_,n in d['cond'])))
        for (e,mode),r in allr.items():
            l,h=map(fp,encs[e]); pp=[]
            for i in eligible:
                k,s,rank=r[i];v=statistics.pstdev(s)
                match=int(base[i][0]==gold[i]); y=int(cond[i,k]==gold[i])
                pp.append(dict(i=i,k=k,top=s[0],gap=s[0]-s[9],lsmv=s[0]*v,high=int(s[0]>=h),low=int(s[0]>=l),band=int(l<=s[0]<h),tie=int(s[0]==s[1]),hit=int(rank==1),rank=rank,base=match,delta=y-match,old=i>=200,form='old' if i>=200 else ('plain' if i<100 else 'persona'),kind='old' if i>=200 else strata[i%100][0],competitor=int(i<200 and k==strata[i%100][1])))
            data[model,e,mode][st]=pp
def metrics(p):
    A=p[:200];B=p[200:]
    def count(q,t):return sum(x[t] for x in q)
    def delta(q,t):return sum(x[t]*x['delta'] for x in q)
    res=dict(E=len(A),O=len(B),E_band=count(A,'band'),O_band=count(B,'band'),E_net=delta(A,'band'),O_loss=-delta(B,'band'),
             E_repair=sum(x['band']*(x['delta']==1) for x in A),E_lose=sum(x['band']*(x['delta']==-1) for x in A),
             A_h=count(A,'base')+delta(A,'high'),A_l=count(A,'base')+delta(A,'low'),D_h=-delta(B,'high'),D_l=-delta(B,'low'),
             E_h=count(A,'high'),E_l=count(A,'low'),O_h=count(B,'high'),O_l=count(B,'low'),rank1=count(A,'hit'),comp=count(A,'competitor'),ties=count(p,'tie'))
    assert res['A_l']-res['A_h']==res['E_net'] and res['D_l']-res['D_h']==res['O_loss']>=0
    return res
def group(vs):return {k:sum(r[k] for r in vs) for k in vs[0]}
def compare(model,e):
    key=dict(model=model,encoder=e)
    info={}
    for mode in ('full','body'):
        b=data[model,e,mode]
        info[mode]={s:metrics(b[s]) for s in D+S}
        for s,row in info[mode].items():save('counts',dict(**key,search=mode,stream=s,**row))
        for part,ss in [('dev',D),('test',S)]:
            rr=[info[mode][s] for s in ss]
            av={t+'_pct':mean(100*r[t]/r[n] for r in rr) for n,ts in [('E',['E_band','A_h','A_l','E_net']),('O',['O_band','D_h','D_l','O_loss'])] for t in ts}
            save('pooled',dict(**key,search=mode,split=part,**group(rr),**av))
        for t in ['plain','persona','same_subject','same_relation']:
            subset=[x for s in S for x in b[s][:200] if x['form']==t or x['kind']==t]
            save('subgroups',dict(**key,search=mode,group=t,n=len(subset),target_first=sum(x['hit'] for x in subset),matched_first=sum(x['competitor'] for x in subset),in_band=sum(x['band'] for x in subset),gain=sum(x['band']*x['delta'] for x in subset),A_h=sum(x['base']+x['high']*x['delta'] for x in subset),A_l=sum(x['base']+x['low']*x['delta'] for x in subset)))
    p={}
    for task,field,n,direction in [('A','E_net','E',-1),('D','O_loss','O',1)]:
        v=[]; mov=Counter()
        for s in S:
            a=info['full'][s];b=info['body'][s]
            assert a[n]==b[n]
            v.append(100*(b[field]-a[field])/b[n])
            z=0
            for x,y in zip(data[model,e,'full'][s],data[model,e,'body'][s]):
                if x['old']!=(task=='D'):continue
                assert x['i']==y['i'] and x['base']==y['base']
                same=x['k']==y['k']
                if same:assert x['delta']==y['delta']
                code='both' if x['band'] and y['band'] else 'exit' if x['band'] else 'enter' if y['band'] else 'outside'
                ef=(y['band']*y['delta']-x['band']*x['delta'])*(1 if task=='A' else -1)
                z+=ef;mov[(code,same,'n')]+=1;mov[(code,same,'effect')]+=ef
                mov[(code,same,'b_repair')]+=int(y['band'] and y['delta']>0)
                mov[(code,same,'b_lose')]+=int(y['band'] and y['delta']<0)
            assert z==b[field]-a[field]
            save('paired',dict(**key,task=task,stream=s,n=b[n],change_full=a[field],change_body=b[field],interaction=z,points=v[-1]))
        for code,same in itertools.product(['both','exit','enter','outside'],[True,False]):
            save('movement',dict(**key,task=task,case=code,same_top=int(same),**{m:mov[code,same,m] for m in ['n','effect','b_repair','b_lose']}))
        wins,loss,tie,p[task]=sig(v,direction)
        avg,lo,hi=ci(v)
        save('interaction',dict(**key,endpoint=task,mean_pp=avg,lower=lo,upper=hi,favour=wins,oppose=loss,ties=tie,one_sided_p=p[task]))
    save('conjunction',dict(**key,primary=int(model=='7B' and e=='mp'),p_joint=max(p.values())))
    forecast(key,info)

def forecast(key,info):
    body=group([info['body'][s] for s in D]);full=group([info['full'][s] for s in D])
    for m in ('band','body_constant','full_constant','full_observed'):
        z=[]
        for s in S:
            b=info['body'][s];f=info['full'][s]
            v=[];obs=[]
            for a,n,t in [('E_net','E','E_band'),('O_loss','O','O_band')]:
                if m=='band':p=Fraction(body[a],body[t])*Fraction(b[t],b[n]) if body[t] else Fraction(0)
                else:
                    g=dict(body_constant=body,full_constant=full,full_observed=f)[m];p=Fraction(g[a],g[n])
                v.append(p);obs.append(Fraction(b[a],b[n]))
            A,B=v;u,w=obs
            q=dict(**key,method=m,stream=s,pred_a=100*float(A),pred_d=100*float(B),a=100*float(u),d=100*float(w),right_a=int(sign(A)==sign(u)),right_d=int(sign(B)==sign(w)),recommend_low=int(A>B),choose_low=int(u>w),correct=int((u>w)==(A>B)),abs_a=100*float(abs(A-u)),abs_d=100*float(abs(B-w)),abs_u=100*float(abs(A-B-u+w)))
            save('predictions',q);z.append(q)
        counts={k:sum(r[k] for r in z) for k in ['right_a','right_d','recommend_low','choose_low','correct']}
        save('forecast',dict(**key,method=m,**counts,**{k:mean(r[k] for r in z) for k in ['abs_a','abs_d','abs_u']}))
def fit(data,method):
    if method in ('never','always'):return math.inf if method=='never' else -math.inf
    scale=math.lcm(*(len(data[s])-200 for s in D))
    vals=sorted(((x[method],x['delta'] if not x['old'] else 0, -x['delta']*(scale//(len(data[s])-200)) if x['old'] else 0) for s in D for x in data[s]),reverse=True)
    best=(0,0,0,math.inf)
    net=loss=n=0
    for c,items in itertools.groupby(vals,lambda x:x[0]):
        for _,a,d in items:
            n+=1;net+=a;loss+=d
        if 50*loss<=len(D)*scale:best=max(best,(net,-loss,-n,c))
        else:break
    return best[-1]
def policies_for(key,b):
    for m in policies:
        c=fit(b,m)
        for part,ss in [('dev',D),('test',S)]:
            q=[]
            for s in ss:
                p=b[s]; n=len(p)-200
                take=lambda x: x.get(m,0)>=c
                E=p[:200];O=p[200:]
                correct=sum(x['base']+x['delta']*take(x) for x in E)
                loss=-sum(x['delta']*take(x) for x in O)
                z=dict(**key,policy=m,cutoff=c,stream=s,eligible=n,correct=correct,damage=loss,e_admit=sum(map(take,E)),o_admit=sum(map(take,O)),A=100*correct/200,D=100*loss/n,over=int(50*loss>n))
                save('policy_stream',z);q.append(z)
            save('policies',dict(**key,policy=m,cutoff=c,split=part,**{t:mean(r[t] for r in q) for t in ['A','D']},**{t:sum(r[t] for r in q) for t in ['e_admit','o_admit','correct','damage','over']}))
            if part=='dev' and m!='always':assert mean(r['D'] for r in q)<=2+1e-10
if __name__=='__main__':
    data=defaultdict(dict)
    for st in D+S:load(st)
    for model,e in itertools.product(models.values(),encs):
        compare(model,e)
        for mode in ('full','body'):
            policies_for(dict(model=model,encoder=e,search=mode),data[model,e,mode])
    write()
    for row in rows['interaction']:print(*row.values())
    print('Verified all answer panels, routes, interaction identities, and calibration constraints.')

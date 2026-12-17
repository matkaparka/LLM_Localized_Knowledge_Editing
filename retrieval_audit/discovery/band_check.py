"""Exploratory reanalysis of retained MPNet outcomes. No new model calls.
Usage: python -B band_check.py
Results are pooled counts; settings and prompts share the same six test streams.
"""
import sys,csv,itertools
from pathlib import Path
dst=Path(__file__).resolve().parent
root=dst
sys.path.insert(0,str(root))
from verify_sources import get
import generator
src,small,big,chat=[get(n+'.json.gz') for n in ['fresh','routing','generator','short']]
grid={}
for fname in ['generator_grid','short_grid']:
 with (root/'tables'/(fname+'.csv')).open(encoding='utf8',newline='') as f:
  for r in csv.DictReader(f):
   grid[r['checkpoint'],r['prefix'],r['stream'],r['encoder'],r['mode'],int(r['milli'])]=[int(r[k]) for k in ['correct','damaged']]
rows=[]
for t in generator.TEST:
 large,base,_,_=generator.stream(src[t],big[t],small[t])
 short,_,_,_=generator.stream(src[t],chat[t],small[t],('contextual',))
 for model,data in [('0.6B',base),('7B',large),('7B_chat',short)]:
  for prefix in (['contextual'] if model=='7B_chat' else ['neutral','contextual']):
   for mode in ['full','body']:
    row=dict(model=model,prefix=prefix,stream=t,search=mode)
    for task in ['edit','loc']:
     block=data[prefix,task]
     band=[]
     for k,b,st in block:
      j,hi,a=st['mp',800,mode]
      i,lo,c=st['mp',754,mode]
      assert j==i and (lo or not hi)
      if task=='loc':assert b
      if lo and not hi:
       assert b==a
       band.append((int(c)-int(a),st['mp',800,'full'][0]==st['mp',800,'body'][0]))
      else:assert c==a
     row[task+'_n']=len(block)
     row[task+'_new_admissions']=len(band)
     row[task+'_repaired']=sum(v==1 for v,_ in band)
     row[task+'_damaged']=sum(v==-1 for v,_ in band)
     row[task+'_damaged_same_top']=sum(v==-1 and same for v,same in band)
    row['net_edit_gain']=row['edit_repaired']-row['edit_damaged']
    h,l=[grid[model,prefix,t,'mp',mode,v] for v in (800,754)]
    assert l[0]-h[0]==row['net_edit_gain'] and l[1]-h[1]==row['loc_damaged']
    rows.append(row)
def write(name,records):
 with (dst/name).open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=records[0])
  writer.writeheader()
  writer.writerows(records)
write('by_stream.csv',rows)
tot=[]
for m,p in sorted(set((r['model'],r['prefix']) for r in rows)):
 pair=[[r for r in rows if r['model']==m and r['prefix']==p and r['search']==q] for q in ('full','body')]
 assert len(pair[0])==len(pair[1])==6
 for sub in pair:
  out={k:sub[0][k] for k in ('model','prefix','search')}
  out.update({k:sum(r[k] for r in sub) for k in list(sub[0])[4:]})
  tot.append(out)
  print(*[out[k] for k in ('model','prefix','search','edit_new_admissions','net_edit_gain','loc_n','loc_new_admissions','loc_damaged','loc_damaged_same_top')])
 print('streams, smaller gain / more damage',sum(a['net_edit_gain']>b['net_edit_gain'] for a,b in zip(*pair)),sum(a['loc_damaged']<b['loc_damaged'] for a,b in zip(*pair)))
write('pooled.csv',tot)

from fresh import summarize,compare
from fresh import validate_stream
test={k:validate_stream(k,dict(name=k,rows=src[k]["rows"]),dict(name=k,edits=src[k]["edits"],loc_hidden=src[k]["old"])) for k in generator.TEST}
res=compare(summarize(test,"bge",790),summarize(test,"kt"),True)
print('Prior primary contrast (two-sided)',float(res['test']['p_two_sided']),[int(v['contextual_minus_reph']*240/100) for v in res['streams'].values()])

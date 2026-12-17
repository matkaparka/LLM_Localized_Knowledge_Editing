from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import torch,transformers,time,hashlib,json,gzip,sys,platform,gc
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer
from common import norm,shots_text,fmt_prompt,context_with,FixedShapeGen,MeanPoolEncoder
from fetch_models import BGE,fetch,base
from questions import questions,NAMES
H=Path(__file__).resolve().parent
dest=H/'outputs'
dest.mkdir(exist_ok=True)
start=time.time()
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32=False
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return hashlib.sha256(norm(s).encode()).hexdigest()
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def dump(f,d):
    raw=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    t=f.with_suffix('.part')
    t.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0) if f.suffix=='.gz' else raw)
    t.replace(f)
def weights():
    tasks=[]
    for a,f in [('writer','writer_w.json'),('mp','mp_listing.json'),('qwen','qwen_listing.json')]:
        r=json.loads((H/f).read_bytes())
        allowed={'config.json','tokenizer.json','tokenizer_config.json','vocab.json','vocab.txt','special_tokens_map.json','merges.txt','generation_config.json','model.safetensors.index.json'}
        for item in r['files']:
            n=item['name']
            if n in allowed or (n.startswith('model') and n.endswith('.safetensors')):
                tasks.append((base/a,r['repo'],r['revision'],{n:item['lfs_sha256'] or item['blob_id']}))
    assert sum('safetensors' in next(iter(t[-1])) for t in tasks)==7
    tasks.append((base/'bge',*BGE))
    with ThreadPoolExecutor(5) as pool:list(pool.map(lambda q:fetch(*q),tasks))
def load(a,cls=AutoModel,dtype=torch.float32):
    t=AutoTokenizer.from_pretrained(base/a,local_files_only=True)
    m=cls.from_pretrained(base/a,dtype=dtype,local_files_only=True).eval().to('cuda')
    return m,t
@torch.inference_mode()
def route(a):
    m,tok=load(a)
    mp=MeanPoolEncoder(m,tok,'cuda',384,64)
    def encode(q):
        if a=='mp':return mp.encode(q)
        out=[]
        for i in range(0,len(q),64):
            x=tok(q[i:i+64],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            out.append(torch.nn.functional.normalize(m(**x).last_hidden_state[:,0].float(),dim=1))
        return torch.cat(out)
    for name in NAMES:
        f=dest/(a+'_'+name+'.json.gz')
        if f.exists():continue
        bank=read(H/'bank'/(name+'.json.gz'))
        rows=list(questions(bank))
        rec=bank['edits']+bank['distractors']
        assert len(rows)==len(rec)==1200 and len(bank['edits'])==100
        kb=encode([e['update'] for e in rec])
        r={}
        for mode,j in [('full',0),('body',1)]:
            scores=encode([x[j] for x in rows])@kb.T
            assert torch.isfinite(scores).all()
            ix=torch.argsort(scores,dim=1,stable=True,descending=True)
            top=scores.gather(1,ix[:,:10])
            ranks=(1+ix[:200].argsort(1)[torch.arange(200),torch.arange(200)%100]).tolist()
            r[mode]=list(zip(ix[:,0].tolist(),top.tolist(),ranks+[0]*1000))
        dump(f,dict(lock=lock,routes=r))
        print('routed',a,name,round(time.time()-start))
@torch.inference_mode()
def generate(a):
    m,t=load(a,AutoModelForCausalLM,torch.bfloat16)
    vocab=m.get_output_embeddings().weight.shape[0]
    stop=torch.zeros(vocab,dtype=torch.bool)
    for k in range(len(t)):
        try:stop[k]='\n' in t.decode([k],skip_special_tokens=False) or k==t.eos_token_id
        except Exception:continue
    assert stop[t.eos_token_id] and stop[t.encode('\n',add_special_tokens=False)[0]]
    wm=SimpleNamespace(tok=t,pad=t.pad_token_id,device='cuda',model=m,stop=stop,costs=defaultdict(float))
    runner=FixedShapeGen(wm,widths=(96,128,192,256,384,512,768,1024),batch=64,max_new=24)
    def answer(texts):
        if a=='writer':
            instr="Answer the final question with only the shortest correct answer, such as a name, date, number or phrase. Do not explain or repeat the question."
            chats=[[dict(role="system",content=instr),dict(role="user",content=q)] for q in texts]
            texts=t.apply_chat_template(chats,tokenize=False,add_generation_prompt=True)
        ids=t(texts,add_special_tokens=False,return_attention_mask=False)['input_ids']
        return [(key(v.text),v.n_gen) for v in runner.generate(ids)]
    for name in NAMES:
        f=dest/(a+'_'+name+'.json.gz')
        if f.exists():continue
        b=read(H/'bank'/(name+'.json.gz'))
        rec=[(r['update'],r['answer']) for r in b['edits']+b['distractors']]
        shots=shots_text(b['shots'])
        rows=list(questions(b))
        gold=[key(y) for q,body,y in rows]
        assert all(k!=key('') for k in gold)
        baseout=answer([fmt_prompt(q,shots) for q,body,y in rows])
        assert len(baseout)==1200
        routes=[v for enc in ('mp','bge') for v in read(dest/(enc+'_'+name+'.json.gz'))['routes'].values()]
        pairs=[(i,k) for i in range(len(rows)) if i<200 or baseout[i][0]==gold[i] for k in sorted({r[i][0] for r in routes})]
        assert any(i>=200 for i,k in pairs)
        cond=answer([fmt_prompt(rows[i][0],context_with(shots,rec,[k])) for i,k in pairs])
        assert len(cond)==len(pairs)
        dump(f,dict(lock=lock,gold=gold,base=baseout,cond=[[i,k,h,n] for (i,k),(h,n) in zip(pairs,cond)],strata=[[e['pair_type'],e['competitor_idx']] for e in b['edits']]))
        print('completed',a,name,len(cond),round(time.time()-start))
if __name__=='__main__':
    for f,h in json.loads((H/'LOCK.json').read_bytes()).items():assert sha(H/f)==h,f
    lock=sha(H/'LOCK.json')
    meta=dict(lock=lock,python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    print(meta)
    dump(dest/'env.json',meta)
    weights()
    for a in ('mp','bge','writer','qwen'):
        (route if a in ('mp','bge') else generate)(a)
        gc.collect()
        torch.cuda.empty_cache()
    assert len(list(dest.glob('*.json.gz')))==64
    for f in dest.glob('*.json.gz'):assert read(f)['lock']==lock
    print('COMPLETE',time.time()-start)

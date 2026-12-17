"""Vast.ai only. Download pinned public weight files. No token, no remote code."""
import json, os, hashlib, time
from pathlib import Path
from huggingface_hub import hf_hub_download

H = Path(__file__).resolve().parent
base = Path(os.getenv("FRESH_MODELS", "/workspace/ipmmodels"))
BGE = ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", {
 "model.safetensors":"c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
 "config.json":"09a8200d8a549a3b9dba53b67156ca26810cc720",
 "special_tokens_map.json":"a8b3208c2884c4efb86e49300fdd3dc877220cdf",
 "tokenizer.json":"688882a79f44442ddc1f60d70334a7ff5df0fb47",
 "tokenizer_config.json":"37fca74771bc76a8e01178ce3a6055a0995f8093",
 "vocab.txt":"fb140275c155a9c7c5a3b3e0e77a9e839594a938"})
def digest(file,h):
    if len(h)==64:
        with file.open('rb') as fd: return hashlib.file_digest(fd,'sha256').hexdigest()
    data=file.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()

def fetch(folder,repo,revision,hashes):
    for filename,h in hashes.items():
        path=folder/filename
        if not path.exists():
            for i in range(4):
                try:
                    hf_hub_download(repo,filename,revision=revision,token=False,local_dir=str(folder))
                    break
                except Exception:
                    if i==3:raise
                    time.sleep(4+i*5)
        if digest(path,h)!=h: raise ValueError('integrity '+filename)
    print("PIN VERIFIED",repo,revision,len(hashes),flush=True)

def ensure():
    for name,where in [('qwen',base/'qwen'),('mp',Path('/workspace/mpnet_pinned'))]:
        source=json.loads((H/(name+'_listing.json')).read_bytes())
        hashes={f['name']:f['lfs_sha256'] or f['blob_id'] for f in source['files'] if f['name'] in {
            'model.safetensors','vocab.txt','tokenizer.json','config.json','special_tokens_map.json',
            'tokenizer_config.json','merges.txt','vocab.json','generation_config.json'}}
        if 'model.safetensors' not in hashes:raise ValueError(name)
        fetch(where,source['repo'],source['revision'],hashes)
    fetch(base/'bge',*BGE)
if __name__=='__main__': ensure()

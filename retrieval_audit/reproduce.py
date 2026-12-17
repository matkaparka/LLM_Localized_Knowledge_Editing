"""Run the full offline check from the extracted release asset with Python 3.11+."""
from pathlib import Path
import hashlib,sys,subprocess,tempfile,shutil
if not __debug__:raise SystemExit('Keep Python assertions enabled')
H=Path(__file__).resolve().parent
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if not (H/'trial/outputs/env.json').exists():
        raise SystemExit('Use the complete derived-results archive. The code-only repository omits the responses.')
    expected={}
    for line in (H/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest,fn=line.split('  ',1)
        p=(H/fn).resolve()
        assert p.is_relative_to(H) and fn not in expected and h(p)==digest,fn
        expected[fn]=digest
    with tempfile.TemporaryDirectory() as d:
        b=Path(d)
        for fn in expected:
            if fn.startswith('tables/') or fn in ('discovery/pooled.csv','discovery/by_stream.csv'):continue
            (b/fn).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(H/fn,b/fn)
        for script in (['trial/rebuild/rebuild.py','--self-test'],['discovery/band_check.py'],['analyze.py'],['audit.py']):
            subprocess.run([sys.executable,'-B','-X','utf8',*script],check=True,cwd=b)
        for fn,digest in expected.items():
            assert h(b/fn)==digest,fn
        assert {p.relative_to(b).as_posix() for p in b.rglob('*.csv')}=={p for p in expected if p.endswith('.csv')}
        print('PASS. All release checksums verified. Tables independently regenerated in a temporary directory.')
if __name__=='__main__':main()

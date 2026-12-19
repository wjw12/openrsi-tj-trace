"""Regenerate the submission using archived per-block traces. Standard library."""
import json, math
from pathlib import Path
from bounds import budget

def read(n,stem):
    path=Path('data')/(stem+str(n)+'.jsonl')
    for s in path.read_text().splitlines():
        yield json.loads(s)

def loads(n):
    out={}
    for stem in ('','gpu'):
        for r in read(n,stem):
            key=(r['mod'],r['J'])
            assert r['N']==n and key not in out
            out[key]=budget(r)
    for r in read(n,'cpu'):
        v,e=out[-1,r['J']]
        assert abs(v-r['C'])<1.e-10
    return out

def main():
    s=dict(baseline={},clusters={})
    for n in (8,10,16):
        out=loads(n)
        table={}
        for m,name in enumerate(('Delta','Delta_mod')):
            table[name]={str(j):out[m,j][0]-out[-1,j][0] for j in (.4,.5)}
            print(n,name,table[name])
        s['baseline'][str(n)]=table
    out=loads(18)
    c=s['clusters']['18']={}
    c['method']='All-basis Chebyshev Frobenius traces, translation and reflection blocks, conditional binary64 residual bounds in method.md.'
    c['Delta']={}; c['Delta_mod']={}
    prev=None; changes=0
    print('J    Delta18    Delta18_mod    K18   bound(Delta)   bound(mod)   bound(K)')
    for j in (i/100 for i in range(30,101,5)):
        a,ea=out[0,j]; b,eb=out[1,j]; t,et=out[-1,j]
        delta=a-t; mod=b-t; K=a-b
        print(f'{j:.2f} {delta:.12f} {mod:.12f} {K:+.12f} {ea+et:.3g} {eb+et:.3g} {ea+eb:.3g}')
        assert ea+et<5e-8 and eb+et<5e-8 and delta+1e-6<.25
        assert abs(K)>2e-6
        c['Delta'][f'{j:.2f}']=[delta,5.e-8]
        c['Delta_mod'][f'{j:.2f}']=[mod,5.e-8]
        if prev is not None and prev*K<0: changes+=1
        prev=K
    assert changes==1
    c['sign_changes_on_grid']=0
    c['K_sign_changes_on_grid']=changes
    c['K_bracket']=[.36523,.36532]
    for r in map(json.loads,Path('data/ends.jsonl').read_text().splitlines()):
        key=(r['mod'],r['J'])
        assert r['N']==18 and key not in out
        out[key]=budget(r)
    c['K_at_ends']=[]
    for j in c['K_bracket']:
        a,ea=out[0,j]; b,eb=out[1,j]
        print('Direct',j,a-b,ea+eb)
        assert ea+eb<5e-8 and abs(a-b)>1e-6
        c['K_at_ends'].append([a-b,5.e-8])
    assert math.prod(t[0] for t in c['K_at_ends'])<0
    sub=Path('submission')
    sub.mkdir(exist_ok=True)
    (sub/'submission.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()

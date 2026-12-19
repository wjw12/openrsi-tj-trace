"""Rebuild integer matrices and verify reported block metadata and radii.

CPU replay requires NumPy and SciPy. --gpu also recomputes the squared norms
from the recorded coefficients. Default archive replay requires no solver.
"""
import argparse,json
from pathlib import Path
import numpy as np
from exact import hole,parent,certify,form
from enclosure import enclose

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    if args.gpu: from certified import gpu
    records=[json.loads(line) for line in Path('data/validated.jsonl').read_text().splitlines()]
    assert args.partial or len(records)==49
    count=0
    for mod in (1,0,-1):
        rows=[r for r in records if r['mod']==mod]
        if not rows:continue
        matrices=[hole(d,mod) if mod>=0 else parent(d) for d in range(9+(mod==-1))]
        for rec in rows:
            j=rec['j']
            enclose(rec)
            data=iter(rec['data'])
            for d,(E,A,blocks) in enumerate(matrices):
                R=certify(E,A,j)
                c=np.array(rec['coeff'][str(R)],dtype=np.float64)
                for (x,y),w,*proj in blocks:
                    B=form(j,R,*proj)
                    if mod==-1 and d<9:w*=2
                    values=next(data)
                    assert values[:7]==[d,x,y,w,B.shape[0],int(np.diff(B.indptr).max()),R]
                    if args.gpu:assert gpu(B,c)==values[-1]
                    count+=1
            assert next(data,None) is None
        print('model',mod,'points',len(rows),'cumulative blocks',count,flush=True)
    if not args.partial:
        from fine import assemble,DEN,POINTS
        fine=[json.loads(line) for line in Path('data/fine.jsonl').read_text().splitlines()]
        assert len(fine)==4 and {(r['mod'],r['j']) for r in fine}=={(m,j) for m in (0,1) for j in POINTS}
        for row in fine:
            assert row['den']==DEN
            enclose(row)
            m=row['mod']
            data=iter(row['data'])
            matrices=[hole(d,m) for d in range(9)]
            for head,B in assemble(matrices,row['j']):
                values=next(data)
                assert values[:7]==head
                if args.gpu:
                    c=np.array(row['coeff'][str(head[-1])],dtype=np.float64)
                    assert gpu(B,c)==values[-1]
                count+=1
            assert next(data,None) is None
        print('All 53 traces together have',count,'blocks.')
    print('Integer matrix dimensions, weights, row counts and exact radius tests passed.')
    if args.gpu:print('Every recorded norm matched exactly.')

if __name__=='__main__':main()

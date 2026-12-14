"""MLP-seed noise at a FIXED split: separates training noise from split variance.

C2 claims a sign pattern across redraws. If the residual's sign flips merely by
reseeding the head on the SAME split, the sign pattern carries no information
about split-to-split stability. This measures that directly."""
import sys,numpy as np,json
from pathlib import Path
sys.path.insert(0,'.'); H=Path('..').resolve(); sys.path.insert(0,str(H))
import multisplit_headline as m
from pareto_macro import _score_tables,_load_jsonl
out={}
for name,base,bcef,embp,mvp in m.POOLS:
    tr=_load_jsonl(H/base/"train.jsonl"); te=_load_jsonl(H/base/"test.jsonl")
    z=np.load(H/bcef,allow_pickle=True); models=[str(x) for x in z['models']]
    cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    s_tr,_,dtr=_score_tables(tr,models); s_te,_,dte=_score_tables(te,models)
    ntr=len(tr); nte=len(te)
    S=np.vstack([s_tr,s_te]); C=np.nan_to_num(S,nan=0.0); V=(~np.isnan(S)).astype(np.float32)
    F=np.load(H/embp).astype(np.float32)[:ntr+nte]
    dtr=np.array(dtr); dte=np.array(dte)
    rs=[]
    for sd in range(8):
        P=m.train_head(F[:ntr],F[ntr:],C[:ntr],V[:ntr],sd)
        st=m.stats(m.decompose(C[:ntr],dtr,C[ntr:],dte,P,cost))
        rs.append(st['resid']); print(f"  {name} head-seed {sd}: resid {st['resid']:+.3f}pp  gain {st['gain']:+.2f}  share {st['share']:.1f}%",flush=True)
    a=np.array(rs)
    print(f"=== {name} FIXED committed split, 8 head seeds: mean {a.mean():+.3f}  sd {a.std(ddof=1):.3f}  "
          f"range [{a.min():+.3f},{a.max():+.3f}]  n_negative {(a<0).sum()}/8  (published +{'1.71' if name=='LRB' else '0.73'})",flush=True)
    out[name]=dict(resids=[float(x) for x in a],mean=float(a.mean()),sd=float(a.std(ddof=1)),
                   n_neg=int((a<0).sum()))
Path('/tmp/seednoise.json').write_text(json.dumps(out,indent=1))

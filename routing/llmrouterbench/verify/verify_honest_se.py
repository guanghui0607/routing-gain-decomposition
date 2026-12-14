"""Honest significance for the verifier's MATH-500 accuracy gain.
The paper's SE 0.14 = seed_std/sqrt(50) over 50 reshuffles of the SAME 499 queries
-> correlated, deflates SE ~5x (the exact sin the paper condemns elsewhere).
Correct: a QUERY-LEVEL paired bootstrap of (verify_correct - bestsingle_correct) on a
single train/test split, which respects the actual sampling unit (queries)."""
import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
from collections import Counter
from sklearn.linear_model import LogisticRegression
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def norm(a):
    # None answers must stay None (mirrors verify_defer.py): mapping them to the
    # string "none" lets two failed/absent answers fake a consensus vote.
    return None if a is None else " ".join(str(a).split()).strip().lower()
def prep(path):
    rows=load(path); models=list(rows[0]['models'].keys())
    rows=[r for r in rows if all(m in r['models'] and all(k in r['models'][m] for k in('cost','answer','correct')) for m in models)]
    mc={m:np.mean([r['models'][m]['cost'] for r in rows]) for m in models}
    order=sorted(models,key=lambda m:mc[m]); return rows,models,order
def feats(ans):
    # None answers (failed/absent) are excluded from plurality/agreement.
    valid=[a for a in ans if a is not None]
    if not valid: return [0.0,0.0,1.0,0.0],None
    k=len(valid);cnt=Counter(valid);plur,pn=cnt.most_common(1)[0]
    share=pn/k;margin=(pn-(cnt.most_common(2)[1][1] if len(cnt)>1 else 0))/k
    distinct=len(cnt)/k;ent=-sum((c/k)*np.log(c/k+1e-9) for c in cnt.values())
    return [share,margin,distinct,ent],plur
def build(rows,order):
    pr=[]
    for r in rows:
        steps=[];ans=[]
        for i,m in enumerate(order):
            ans.append(norm(r['models'][m]['answer']))
            if i+1<2: continue
            f,plur=feats(ans); pc=0
            if plur is not None:
                for mm in order[:i+1]:
                    if norm(r['models'][mm]['answer'])==plur: pc=r['models'][mm]['correct'];break
            steps.append((f,plur,pc,i+1))
        pr.append((r,steps))
    return pr
def cascade(pr,idxs,clf,tau,order):
    corr=[]
    for i in idxs:
        r,steps=pr[i];done=False
        for f,plur,pc,nop in steps:
            if clf.predict_proba([f])[0,1]>=tau: corr.append(pc);done=True;break
        if not done: corr.append(r['models'][order[-1]]['correct'])
    return np.array(corr)
rows,models,order=prep(ROOT/"archive/paper_v2/math500_8m.jsonl"); pr=build(rows,order); N=len(rows)
accs={m:np.mean([r['models'][m]['correct'] for r in rows]) for m in models}
bsm=max(accs,key=accs.get)
rng=np.random.RandomState(0); idx=rng.permutation(N); h=N//2; tr,te=idx[:h],idx[h:]
Xtr=[];ytr=[]
for i in tr:
    for f,plur,pc,nop in pr[i][1]: Xtr.append(f);ytr.append(pc)
clf=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
for tau in [0.9,0.95]:
    vc=cascade(pr,te,clf,tau,order)
    bs=np.array([rows[i]['models'][bsm]['correct'] for i in te])
    pair=vc-bs; pt=pair.mean()*100
    # query-level paired bootstrap over the test queries
    B=10000; rb=np.random.RandomState(1)
    boot=[pair[rb.randint(0,len(pair),len(pair))].mean()*100 for _ in range(B)]
    lo,hi=np.percentile(boot,[2.5,97.5]); se=np.std(boot)
    print(f"tau={tau}: verify-bs diff = {pt:+.2f}pp  query-level bootstrap SE={se:.2f}  95% CI [{lo:+.2f},{hi:+.2f}]  {'SIG' if (lo>0 or hi<0) else 'n.s.'}")

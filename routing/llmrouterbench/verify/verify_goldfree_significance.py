"""FAITHFUL verify-and-defer cascade (matches apx:verify):
order cheap->strong; open 2 cheapest; compute plurality + agreement features over
the OPENED set; learned acceptor q>=tau -> commit plurality, else open next model,
recompute, repeat; if exhausted, fall back to strongest. Acceptor trained per-step
on train split. Test significance of the accurate operating point vs best-single."""
import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
from collections import Counter
from sklearn.linear_model import LogisticRegression

def load(p): return [json.loads(l) for l in open(p)]
def norm(a):
    # None answers must stay None (mirrors verify_defer.py): mapping them to the
    # string "none" lets two failed/absent answers fake a consensus vote.
    return None if a is None else " ".join(str(a).split()).strip().lower()

def prep(path):
    rows=load(path)
    models=list(rows[0]['models'].keys())
    rows=[r for r in rows if all(m in r['models'] and all(k in r['models'][m] for k in ('cost','answer','correct')) for m in models)]
    mc={m:np.mean([r['models'][m]['cost'] for r in rows]) for m in models}
    order=sorted(models,key=lambda m:mc[m])
    return rows,models,order

def features(opened_answers):
    # None answers (failed/absent) are excluded from plurality/agreement.
    valid=[a for a in opened_answers if a is not None]
    if not valid:
        return [0.0,0.0,1.0,0.0],None
    k=len(valid); cnt=Counter(valid)
    plur,pn=cnt.most_common(1)[0]
    share=pn/k
    margin=(pn-(cnt.most_common(2)[1][1] if len(cnt)>1 else 0))/k
    distinct=len(cnt)/k
    ent=-sum((c/k)*np.log(c/k+1e-9) for c in cnt.values())
    return [share,margin,distinct,ent],plur

def build_steps(rows,order):
    """For each row, for each step (open 2..M), record (features, plurality_correct).
    Returns per-row list of (feat, plur, plur_correct, opened_models)."""
    per_row=[]
    for r in rows:
        steps=[]
        ans=[]
        for i,m in enumerate(order):
            ans.append(norm(r['models'][m]['answer']))
            if i+1<2: continue
            feat,plur=features(ans)
            # is plurality correct? (plur is None when all opened answers are None)
            pc=0
            if plur is not None:
                for mm in order[:i+1]:
                    if norm(r['models'][mm]['answer'])==plur: pc=r['models'][mm]['correct']; break
            steps.append((feat,plur,pc))
        per_row.append((r,steps))
    return per_row

def run_cascade(per_row, idxs, clf, tau, order, models):
    correct=[]; cost=[]
    for i in idxs:
        r,steps=per_row[i]
        opened=2; committed=False
        for si,(feat,plur,pc) in enumerate(steps):
            q=clf.predict_proba([feat])[0,1]
            nopened=si+2
            if q>=tau:
                correct.append(pc)
                cost.append(sum(r['models'][m]['cost'] for m in order[:nopened]))
                committed=True; break
        if not committed:
            # exhausted -> fallback strongest (last in order)
            correct.append(r['models'][order[-1]]['correct'])
            cost.append(sum(r['models'][m]['cost'] for m in order))
    return np.array(correct), np.array(cost)

for path,name in [(ROOT/"archive/paper_v2/math500_8m.jsonl","MATH-500"),(ROOT/"archive/paper_v2/gsm8k_8m.jsonl","GSM8K")]:
    rows,models,order=prep(path)
    per_row=build_steps(rows,order)
    N=len(rows)
    # training data for acceptor: all (feat,pc) across rows/steps
    allX=[]; ally=[]
    for r,steps in per_row:
        for feat,plur,pc in steps: allX.append(feat); ally.append(pc)
    allX=np.array(allX); ally=np.array(ally)
    acc_single={m:np.mean([r['models'][m]['correct'] for r in rows]) for m in models}
    bs_model=max(acc_single,key=acc_single.get); bs=acc_single[bs_model]*100
    anyc=np.mean([max(r['models'][m]['correct'] for m in models) for r in rows])*100
    print(f"== {name} N={N} best-single={bs_model} {bs:.2f} any-correct {anyc:.2f} ==")
    # held-out: 50 seeds, train acceptor on row-half's steps, eval cascade on other half
    rng=np.random.RandomState(0)
    for tau in [0.7,0.8,0.9,0.95]:
        diffs=[]; accs=[]
        for s in range(50):
            idx=rng.permutation(N); h=N//2; tr,te=idx[:h],idx[h:]
            Xtr=[];ytr=[]
            for i in tr:
                for feat,plur,pc in per_row[i][1]: Xtr.append(feat); ytr.append(pc)
            if len(set(ytr))<2: continue
            clf=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
            vc,_=run_cascade(per_row,te,clf,tau,order,models)
            bste=np.array([rows[i]['models'][bs_model]['correct'] for i in te])
            diffs.append((vc.mean()-bste.mean())*100); accs.append(vc.mean()*100)
        d=np.array(diffs); a=np.array(accs)
        se=d.std()/np.sqrt(len(d))
        sig="SIG(+)" if d.mean()-1.96*se>0 else ("SIG(-)" if d.mean()+1.96*se<0 else "ns")
        print(f"   tau={tau}: verify {a.mean():.2f}  diff {d.mean():+.2f}+/-{d.std():.2f}pp (SE {se:.2f}) [{sig}]")
    print()

print("="*60)
print("IN-SAMPLE acceptor (acceptor trained on ALL data, then cascade on ALL) -- mirrors a Pareto trace without held-out:")
for path,name in [(ROOT/"archive/paper_v2/math500_8m.jsonl","MATH-500")]:
    rows,models,order=prep(path); per_row=build_steps(rows,order); N=len(rows)
    allX=[];ally=[]
    for r,steps in per_row:
        for feat,plur,pc in steps: allX.append(feat); ally.append(pc)
    clf=LogisticRegression(max_iter=1000).fit(allX,ally)
    acc_single={m:np.mean([r['models'][m]['correct'] for r in rows]) for m in models}
    bs_model=max(acc_single,key=acc_single.get); bs=acc_single[bs_model]*100
    print(f"  {name} bs={bs:.2f}")
    for tau in [0.5,0.6,0.7,0.8,0.85,0.9,0.92,0.95,0.97,0.99]:
        vc,cost=run_cascade(per_row,range(N),clf,tau,order,models)
        print(f"    tau={tau}: verify {vc.mean()*100:.2f} ({vc.mean()*100-bs:+.2f})  total$ {cost.sum():.2f}")

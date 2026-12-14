"""Information-emergence via the signal the VERIFIER uses: cross-model answer agreement,
traced over generation. At fraction f of each model's generated text, extract the
answer-so-far (last \boxed{}/number in the prefix; empty if not yet emitted). Among
models that HAVE emitted an answer, compute plurality share + coverage. Measure how
well these gold-free agreement features predict plurality-correctness (5-fold cross-fit
AUC). Early in generation few models have answered -> agreement is noise -> AUC ~0.5;
as answers complete -> agreement sharpens -> AUC climbs. This visualizes the routing
signal MATERIALIZING in the answer, absent in the query.
"""
import sys, json, re, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from collections import Counter
ROOT=Path(__file__).resolve().parents[3]
def load(p): return [json.loads(l) for l in open(p) if l.strip()]

BOX=re.compile(r'\\boxed\{')
NUM=re.compile(r'-?\d[\d,]*\.?\d*')
def _boxed(t):
    idxs=[m.start() for m in BOX.finditer(t)]
    if not idxs: return None
    i=idxs[-1]+7; depth=1; j=i
    while j<len(t) and depth>0:
        if t[j]=='{':depth+=1
        elif t[j]=='}':depth-=1
        j+=1
    return " ".join(t[i:j-1].split()).lower()
def answer_so_far(text, boxed_only=False):
    """Current answer from a text prefix. GSM8K: last \boxed{} else last number.
    MATH-500: \boxed{} ONLY (no numeric fallback) -- its answer is the final boxed
    expression, so any earlier number is a distractor; coverage stays ~0 until the
    derivation completes, which is exactly the emergence signature we report."""
    t=str(text); b=_boxed(t)
    if b is not None: return b
    if boxed_only: return ""
    nums=NUM.findall(t)
    return nums[-1].replace(',','') if nums else ""

def norm_stored(a):
    """Normalize a stored per-model 'answer' field to the same canonical form
    answer_so_far() emits (collapsed whitespace, lowercase, no thousands commas)."""
    return " ".join(str(a).split()).lower().replace(',','')

def run(path,name,boxed_only=False,stored_full=False):
    """stored_full=True: the file's 'text' is storage-clipped (400 chars), so the
    full-generation answer must come from the stored per-model 'answer' field
    (parsed from the COMPLETE generation before clipping, gold-checked). Used for
    GSM8K. Re-parsing clipped text as if it were the full generation silently
    yields wrong answers on ~84% of clipped rows (repo rule: no silent truncation).
    Intermediate-f cells still re-parse prefixes of the clipped text (the original
    generations were not committed), so they are approximate; f=0 (constant
    features) and f=1.0 (stored answers) are exact."""
    rows=load(path)
    rows=[r for r in rows if all('text' in v and 'correct' in v for v in r['models'].values())]
    models=list(rows[0]['models'].keys()); M=len(models)
    fracs=[0.0,0.1,0.25,0.5,0.75,1.0]
    print(f"== {name} (N={len(rows)}, M={M}) ==",flush=True)
    if stored_full:
        print("  CAVEAT: 'text' in this file is clipped to 400 chars in storage. "
              "f=1.0 uses the stored per-model 'answer' fields (exact, from the full "
              "generation) and f=0 is exact by construction; intermediate-f cells "
              "re-parse prefixes of the CLIPPED text and are therefore approximate "
              "(prefix fractions of the clipped, not original, generation).",flush=True)
    print(f"  {'gen fraction':>14} {'agree-feat AUC':>16} {'coverage':>10}")
    # gold plurality-correct label at FULL generation (fixed target)
    if stored_full:
        full_ans={m:[norm_stored(r['models'][m]['answer']) for r in rows] for m in models}
    else:
        full_ans={m:[answer_so_far(r['models'][m]['text'],boxed_only) for r in rows] for m in models}
    gold_plur=[]; 
    for i,r in enumerate(rows):
        ans=[full_ans[m][i] for m in models if full_ans[m][i]]
        if not ans: gold_plur.append(0); continue
        plur,_=Counter(ans).most_common(1)[0]
        # is plurality answer correct? a model with that answer that is correct
        ok=0
        for m in models:
            if full_ans[m][i]==plur and r['models'][m]['correct']==1: ok=1;break
        gold_plur.append(ok)
    gold_plur=np.array(gold_plur)
    for f in fracs:
        feats=[]; cov=[]
        for i,r in enumerate(rows):
            ans=[]
            for m in models:
                if f>=1.0:
                    # full generation: use the exact answer (stored field when text
                    # is storage-clipped; else re-parse of the full committed text)
                    a=full_ans[m][i]
                elif f>0:
                    t=str(r['models'][m]['text'])
                    a=answer_so_far(t[:max(1,int(len(t)*f))],boxed_only)
                else:
                    a=""  # f=0 = query only, no answer
                if a: ans.append(a)
            if not ans:
                feats.append([0,0,0,0]); cov.append(0); continue
            cnt=Counter(ans); plur,pn=cnt.most_common(1)[0]; k=len(ans)
            share=pn/k; margin=(pn-(cnt.most_common(2)[1][1] if len(cnt)>1 else 0))/k
            distinct=len(cnt)/k; coverage=k/M
            feats.append([share,margin,distinct,coverage]); cov.append(coverage)
        X=np.array(feats); y=gold_plur; covm=np.mean(cov)
        lab="query only" if f==0 else f"+{int(f*100)}% gen"
        # too few models have emitted a parseable answer -> sample too small for a
        # stable AUC (the MATH-500 intermediate cells in the paper are n/a for this)
        if f>0 and covm<0.02:
            print(f"  {lab:>14} {'n/a':>16} {covm:>10.2f}",flush=True); continue
        if len(np.unique(y))<2 or y.sum()<10 or (len(y)-y.sum())<10:
            print(f"  {lab:>14} {'n/a':>16} {covm:>10.2f}",flush=True); continue
        skf=StratifiedKFold(5,shuffle=True,random_state=0); P=np.zeros(len(y))
        for tr,te in skf.split(X,y):
            if len(np.unique(y[tr]))<2: P[te]=y[tr].mean(); continue
            clf=LogisticRegression(max_iter=1000).fit(X[tr],y[tr]); P[te]=clf.predict_proba(X[te])[:,1]
        try: auc=roc_auc_score(y,P)
        except: auc=float('nan')
        print(f"  {lab:>14} {auc:>16.3f} {covm:>10.2f}",flush=True)
    print(flush=True)

# GSM8K: 8m text is clipped to 400ch in storage (84% of clipped texts re-parse to a
# wrong answer). stored_full=True -> f=1.0 uses the stored 'answer' fields (exact);
# intermediate-f cells re-parse the clipped text and are printed with a caveat.
run(str(ROOT/'archive/paper_v2/gsm8k_8m.jsonl'),"GSM8K",stored_full=True)
# MATH-500: 8m text is clipped to 400ch (boxed answer lost); fulltext is the
# de-truncated trace. boxed_only=True -> answer = final \boxed{} only (no numeric
# fallback), so coverage stays ~0 until the derivation completes (paper Table tab:emergence).
run(str(ROOT/'archive/paper_v2/math500_fulltext.jsonl'),"MATH-500",boxed_only=True)

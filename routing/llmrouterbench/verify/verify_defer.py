"""Canonical, reproducible source for Table tab:verify-full (gold-free
verify-and-defer Pareto) and the GSM8K cost anchor in Section sec:verify.

Method (the router never sees gold):
  - order the 8 Bedrock models cheap->strong by mean per-query cost;
  - open the two cheapest, normalise their answers, and from the OPENED answers
    compute four gold-free agreement features (plurality share, vote margin,
    distinct fraction, answer entropy);
  - a logistic ACCEPTOR q(features), trained on the train split to predict
    whether the current plurality answer is correct, commits the plurality when
    q>=tau AND there is genuine agreement (the plurality answer is shared by
    >=2 opened models); otherwise it opens the next model and recomputes;
  - if the cascade is exhausted it falls back to the STRONGEST model opened.

Two fixes over the original (archived) acceptor, both of which were silently
wrong there:
  (1) genuine-consensus gate (plurality count >= 2). Free-form CODE answers
      (MBPP) are almost all distinct strings, so string "consensus" is an
      artefact; without this gate the acceptor commits the cheapest singleton
      and MBPP collapses far below best-single. With it, MBPP simply escalates
      to the strong model -- the honest statement that gold-free string
      agreement does not apply to free-form code.
  (2) all costs normalised to the FULL dataset, so the per-tau totals are
      directly comparable to the best-single dollar anchor (which is a
      full-dataset total). The acceptor is trained/evaluated on a 50/50 split
      and the reported total is scaled by N/len(test).

Run:  python3 verify_defer.py            # all four datasets, 50 seeds
"""
import json, argparse, numpy as np
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'archive/paper_v2'

def norm(s):
    return None if s is None else str(s).strip().lower().replace(' ','')

def feats_from(answers):
    """answers: normalized answer strings of opened models (non-None).
    Returns (features, plurality_answer, plurality_count)."""
    a=[x for x in answers if x is not None]
    if not a: return np.array([0,0,1,0.0]), None, 0
    c=Counter(a); tot=len(a); s=sorted(c.values(),reverse=True)
    share=s[0]/tot
    margin=(s[0]-(s[1] if len(s)>1 else 0))/tot
    distinct=len(c)/tot
    p=np.array(list(c.values()))/tot
    entropy=float(-(p*np.log(p+1e-12)).sum())
    plur,pc=c.most_common(1)[0]
    return np.array([share,margin,distinct,entropy]), plur, pc

def prep(rows, models, best_model):
    cost=np.array([np.mean([r['models'].get(m,{}).get('cost',0) for r in rows]) for m in models])
    order=list(np.argsort(cost))              # cheap->strong
    R=[]
    for r in rows:
        ans=[norm(r['models'].get(models[j],{}).get('answer')) for j in order]
        cst=[float(r['models'].get(models[j],{}).get('cost',0)) for j in order]
        ac={}
        for j in order:
            d=r['models'].get(models[j],{}); a=norm(d.get('answer'))
            if a is not None: ac[a]=max(ac.get(a,0),int(d.get('correct',0)))
        strong_correct=int(r['models'].get(models[order[-1]],{}).get('correct',0))
        bs_correct=int(r['models'].get(best_model,{}).get('correct',0))   # best-single per-query
        R.append((ans,cst,ac,strong_correct,bs_correct))
    return R, order

def run_split(train, test, taus):
    Xtr=[];ytr=[]
    for ans,cst,ac,_,_ in train:
        for depth in range(2,len(ans)+1):
            f,plur,pc=feats_from(ans[:depth])
            if plur is None: continue
            Xtr.append(f); ytr.append(ac.get(plur,0))
    Xtr=np.array(Xtr); ytr=np.array(ytr)
    clf=LogisticRegression(max_iter=3000)
    fit = len(set(ytr.tolist()))>1
    if fit: clf.fit(Xtr,ytr)
    out={}; percorrect={}
    for tau in taus:
        tot_cost=0.0; pc_list=[]
        for ans,cst,ac,strong_correct,bs_correct in test:
            committed=None; cum=0.0
            for depth in range(2,len(ans)+1):
                cum=sum(cst[:depth])
                f,plur,pcount=feats_from(ans[:depth])
                q=clf.predict_proba(f.reshape(1,-1))[0,1] if fit else 1.0
                # commit only on GENUINE agreement (>=2 models share the plurality)
                if pcount>=2 and q>=tau:
                    committed=ac.get(plur,0); break
                if depth==len(ans):
                    committed=strong_correct; break          # exhausted -> strongest
            pc_list.append(committed); tot_cost+=cum
        pc_arr=np.array(pc_list)
        out[tau]=(pc_arr.mean(), tot_cost); percorrect[tau]=pc_arr
    return out, percorrect

def run(path, name, seeds=50):
    rows=[json.loads(l) for l in open(path) if l.strip()]
    models=sorted({m for r in rows for m in r['models']})
    accs=np.array([np.mean([r['models'].get(m,{}).get('correct',0) for r in rows]) for m in models])
    best=accs.max(); best_model=models[int(accs.argmax())]
    R,order=prep(rows,models,best_model)
    anyc=np.mean([max(int(r['models'].get(m,{}).get('correct',0)) for m in models) for r in rows])
    bs_cost=np.array([sum(r['models'].get(m,{}).get('cost',0) for r in rows) for m in models])[accs.argmax()]
    taus=[0.5,0.7,0.9,0.95]
    agg={t:[] for t in taus}; cst={t:[] for t in taus}
    for seed in range(seeds):
        rng=np.random.RandomState(seed)
        idx=rng.permutation(len(R)); half=len(R)//2
        tr=[R[i] for i in idx[:half]]; te=[R[i] for i in idx[half:]]
        scale=len(R)/len(te)                                  # test-split -> full-dataset $
        out,_=run_split(tr,te,taus)
        for t in taus:
            agg[t].append(out[t][0]); cst[t].append(out[t][1]*scale)
    print(f"== {name}  N={len(rows)}  best-single={best*100:.1f}/${bs_cost:.2f}  perfect-ceiling={anyc*100:.1f} ==")
    print(f"  {'tau':>5} {'acc':>6} {'tot$(full)':>9}  {'gain vs single (95% CI over '+str(seeds)+' seeds)':>0}")
    # CI is the 2.5/97.5 percentile of the per-seed gain over best-single (captures
    # train/test split variance -- the honest variability of the deployed procedure)
    rec={'dataset':name,'N':len(rows),'n_seeds':seeds,'n_models':len(models),
         'best_single':best*100,'best_single_model':best_model,
         'best_single_cost_full':float(bs_cost),
         'perfect_verifier_ceiling':anyc*100,'taus':{}}
    for t in taus:
        g=np.array(agg[t])*100-best*100; lo,hi=np.percentile(g,[2.5,97.5])
        flag="  *sig*" if (lo>0 or hi<0) else ""
        print(f"  {t:>5} {np.mean(agg[t])*100:>6.1f} {np.mean(cst[t]):>9.2f}   "
              f"{g.mean():+.1f}pp [{lo:+.1f},{hi:+.1f}]{flag}")
        rec['taus'][str(t)]={'acc':float(np.mean(agg[t])*100),
                            'cost_full':float(np.mean(cst[t])),
                            'gain_pp':float(g.mean()),'ci_lo':float(lo),'ci_hi':float(hi),
                            'excludes_zero':bool(lo>0 or hi<0)}
    # WARNING -- 'best_gain_pp' is POST-HOC SELECTED and must not be quoted alone.
    # best_t is an argmax over the four taus scored on the SAME 50 test halves, so
    # this cell is optimistically biased upward; tau is never chosen out-of-sample.
    # Quote 'gain_range_pp' (all four taus) instead. Two further asymmetries, both
    # conservative for the acceptor but not matched: 'best_single' above is computed
    # on the FULL dataset (:104) while the acceptor is scored on the test half, so
    # only one arm carries split noise; and ci_lo/ci_hi are percentiles over
    # per-seed gains (split dispersion), NOT an item-level paired bootstrap.
    best_t=max(taus,key=lambda t:np.mean(agg[t]))
    rec['best_gain_pp']=rec['taus'][str(best_t)]['gain_pp']
    rec['best_gain_tau']=best_t
    rec['best_gain_pp_is_post_hoc_selected']=True
    _gains=[rec['taus'][str(t)]['gain_pp'] for t in taus]
    rec['gain_range_pp']=[float(min(_gains)),float(max(_gains))]
    print(flush=True)
    return rec

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=50)
    ap.add_argument('--out',default=None,help='write all cells to this JSON path')
    a=ap.parse_args()
    out=[run(str(DATA/'gsm8k_8m.jsonl'),"GSM8K",a.seeds),
         run(str(DATA/'math500_8m.jsonl'),"MATH-500",a.seeds),
         run(str(DATA/'mmlu_8m.jsonl'),"MMLU",a.seeds),
         run(str(DATA/'mbpp_8m.jsonl'),"MBPP",a.seeds)]
    if a.out:
        json.dump({r['dataset']:r for r in out},open(a.out,'w'),indent=1)
        print(f"wrote {a.out}")

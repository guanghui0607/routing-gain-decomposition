"""Same-pool query-only vs answer-only vs query+answer baseline for C3.

Reviewer objection (technical review 2026-06-29, Q11): in the emergence table
the f=0 'query' row uses AGREEMENT features, which are constant by construction
before any answer exists -- so its chance AUC cannot show the query itself
lacks signal. The honest test embeds the ACTUAL question text from the SAME
answer-level pool and predicts the SAME target (plurality-correctness) on the
SAME splits:

  (a) query-only:        MiniLM-L6 embedding of the question
  (b) answer-only:       the 4 gold-free agreement features at full generation
  (c) query + answer:    concatenation

If (a) sits well below (b) and (c) adds ~nothing over (b), the emergence claim
survives in its honest form: whatever the query does carry about pool-level
difficulty, the post-generation agreement signal dominates it, on the same
pool and protocol. All numbers are 5-fold cross-fit (StratifiedKFold seed 0,
same as info_emergence.py).
"""
import json, re, numpy as np
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]

BOX = re.compile(r'\\boxed\{')
NUM = re.compile(r'-?\d[\d,]*\.?\d*')
def _boxed(t):
    idxs = [m.start() for m in BOX.finditer(t)]
    if not idxs: return None
    i = idxs[-1] + 7; depth = 1; j = i
    while j < len(t) and depth > 0:
        if t[j] == '{': depth += 1
        elif t[j] == '}': depth -= 1
        j += 1
    return " ".join(t[i:j-1].split()).lower()

def answer_so_far(text, boxed_only=False):
    t = str(text); b = _boxed(t)
    if b is not None: return b
    if boxed_only: return ""
    nums = NUM.findall(t)
    return nums[-1].replace(',', '') if nums else ""

def norm_stored(a):
    """Normalize a stored per-model 'answer' field to the canonical form
    answer_so_far() emits (collapsed whitespace, lowercase, no thousands commas)."""
    return " ".join(str(a).split()).lower().replace(',', '')

def paired_boot_ci(y, Pa, Pb, B=2000, seed=0):
    """95% paired bootstrap CI for AUC(Pa) - AUC(Pb) on the same rows."""
    rng = np.random.default_rng(seed)
    n = len(y); deltas = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2: continue
        deltas.append(roc_auc_score(yy, Pa[idx]) - roc_auc_score(yy, Pb[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return lo, hi

def crossfit_probs(X, y, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    P = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        if len(np.unique(y[tr])) < 2:
            P[te] = y[tr].mean(); continue
        clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        P[te] = clf.predict_proba(X[te])[:, 1]
    return P

def run(path, name, boxed_only=False, stored_full=False):
    """stored_full=True: the file's 'text' is storage-clipped (400 chars; GSM8K), so
    full-generation answers come from the stored per-model 'answer' fields (parsed
    from the COMPLETE generation before clipping). Re-parsing clipped text as if
    complete silently yields wrong answers on ~84% of clipped rows (repo rule: no
    silent truncation)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if all('text' in v and 'correct' in v for v in r['models'].values())]
    models = list(rows[0]['models'].keys()); M = len(models)

    # same target as info_emergence.py: is the full-generation plurality answer correct?
    if stored_full:
        full_ans = {m: [norm_stored(r['models'][m]['answer']) for r in rows] for m in models}
    else:
        full_ans = {m: [answer_so_far(r['models'][m]['text'], boxed_only) for r in rows] for m in models}
    y = []
    for i, r in enumerate(rows):
        ans = [full_ans[m][i] for m in models if full_ans[m][i]]
        if not ans: y.append(0); continue
        plur, _ = Counter(ans).most_common(1)[0]
        ok = 0
        for m in models:
            if full_ans[m][i] == plur and r['models'][m]['correct'] == 1: ok = 1; break
        y.append(ok)
    y = np.array(y)

    # (b) answer-only: agreement features at full generation
    agree = []
    for i, r in enumerate(rows):
        ans = [full_ans[m][i] for m in models if full_ans[m][i]]
        if not ans: agree.append([0, 0, 0, 0]); continue
        cnt = Counter(ans); plur, pn = cnt.most_common(1)[0]; k = len(ans)
        share = pn / k
        margin = (pn - (cnt.most_common(2)[1][1] if len(cnt) > 1 else 0)) / k
        distinct = len(cnt) / k
        coverage = k / M
        agree.append([share, margin, distinct, coverage])
    agree = np.array(agree)

    # (a) query-only: MiniLM-L6 embedding of the question (the routers' encoder)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2')
    Q = enc.encode([r['question'] for r in rows], batch_size=64,
                   show_progress_bar=False, normalize_embeddings=True)

    Pq  = crossfit_probs(Q, y)
    Pa  = crossfit_probs(agree, y)
    Pqa = crossfit_probs(np.hstack([Q, agree]), y)
    auc_q, auc_a, auc_qa = (roc_auc_score(y, P) for P in (Pq, Pa, Pqa))
    ci_aq  = paired_boot_ci(y, Pa, Pq)    # answer-over-query
    ci_qaa = paired_boot_ci(y, Pqa, Pa)   # query-on-top-of-answer

    print(f"== {name} (N={len(rows)}, M={M}, base rate {y.mean():.2f}) ==")
    if stored_full:
        print("  (full-generation answers = stored 'answer' fields; "
              "the file's 'text' is storage-clipped to 400 chars)")
    print(f"  query-only (MiniLM emb)        AUC {auc_q:.3f}")
    print(f"  answer-only (agreement feats)  AUC {auc_a:.3f}")
    print(f"  query + answer                 AUC {auc_qa:.3f}")
    print(f"  -> answer-over-query delta {auc_a - auc_q:+.3f} "
          f"[{ci_aq[0]:+.3f},{ci_aq[1]:+.3f}]; "
          f"query adds {auc_qa - auc_a:+.3f} "
          f"[{ci_qaa[0]:+.3f},{ci_qaa[1]:+.3f}] on top of answer\n", flush=True)

if __name__ == "__main__":
    # GSM8K: text is storage-clipped -> full-generation answers from stored fields
    run(str(ROOT / 'archive/paper_v2/gsm8k_8m.jsonl'), "GSM8K", stored_full=True)
    run(str(ROOT / 'archive/paper_v2/math500_fulltext.jsonl'), "MATH-500", boxed_only=True)

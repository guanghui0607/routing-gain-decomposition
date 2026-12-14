"""Step 6: grade every generation with LRB's own grader (unchanged code, scripts/lrb_grader.py).
usage: python -I grade_all.py <questions.jsonl> <out_dir> gen_*.jsonl
Writes <out_dir>/graded.jsonl and <out_dir>/grade_summary.json (+ .md table).
Graded text (MODEL_SETTINGS.md): `text` (content) for every model, except deepseek-r1 whose graded text is
'<think>\n{reasoning}\n</think>\n\n{text}' (LRB's stored R1 text included its reasoning). correct_content_only grades
`text` alone for every model (sensitivity).
Missing (server/API error after retries) rows are kept with correct=null."""
import sys, os, json, collections, signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrb_grader import grade
Qf, OUT, files = sys.argv[1], sys.argv[2], sys.argv[3:]
Q = {json.loads(l)['qid']: json.loads(l) for l in open(Qf)}
class TO(Exception): pass
def _h(*a): raise TO()
signal.signal(signal.SIGALRM, _h)
INCLUDE_REASONING = {'deepseek-r1', 'deepseek-r1-0528'}
# LRB family model whose stored draw is shown as context (exact match only for qwen3-235b-a22b-2507)
LRB_FAMILY = {'qwen3-235b-a22b-2507': 'qwen3-235b-a22b-2507', 'deepseek-r1': 'deepseek-r1-0528', 'deepseek-v3.1': 'deepseek-v3.1-terminus',
              'glm-4.7': 'glm-4.6', 'claude-sonnet-4.5': 'claude-sonnet-4', 'gpt-5.4': 'gpt-5'}
rows = {}
for f in files:
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        k = (r['qid'], r['model'], r['draw'])
        if k in rows and rows[k]['status'] == 'ok' and r['status'] != 'ok': continue
        rows[k] = r
out = []; n_to = 0
for (qid, m, d), r in sorted(rows.items()):
    q = Q[qid]
    rec = dict(qid=qid, task=q['task'], model=m, g=d, seed=r.get('seed'), status=r['status'])
    if r['status'] != 'ok':
        rec.update(correct=None, pred=None, finish_reason=None, empty=None, truncated=None, tokens=None, missing=True)
    else:
        content = r.get('text') or ''
        reasoning = r.get('reasoning') or ''
        text = f'<think>\n{reasoning}\n</think>\n\n{content}' if (m in INCLUDE_REASONING and reasoning) else content
        def _g(x):
            global n_to
            signal.alarm(60)
            try:
                c, p = grade(q['task'], q['gold'], x); return c, p, None
            except TO:
                n_to += 1; return 0.0, '', 'grader_timeout'
            finally:
                signal.alarm(0)
        c, p, err = _g(text)
        cc, pc, errc = _g(content) if text != content else (c, p, err)
        fr = r.get('finish_reason')
        rec.update(correct=c, pred=p, correct_content_only=cc, pred_content_only=pc, finish_reason=fr, empty=content.strip() == '', reasoning_chars=len(reasoning), truncated=fr in ('length', 'max_tokens'),
                   tokens=r.get('completion_tokens'), prompt_tokens=r.get('prompt_tokens'), missing=False, grader_error=err,
                   text_sha=__import__('hashlib').sha1((content + '\x00' + reasoning).encode()).hexdigest())
    out.append(rec)
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/graded.jsonl', 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
# summary per (model, task)
S = {}
by = collections.defaultdict(list)
for r in out: by[(r['model'], r['task'])].append(r)
for (m, t), rs in sorted(by.items()):
    fm = LRB_FAMILY.get(m, m)
    ok = [r for r in rs if not r['missing']]
    cells = collections.defaultdict(list)
    for r in ok: cells[r['qid']].append(r['text_sha'])
    dup_frac = [1 - len(set(v)) / len(v) for v in cells.values() if len(v) > 1]
    maj_dup = [max(collections.Counter(v).values()) / len(v) > 0.5 for v in cells.values() if len(v) > 1]
    qids = {r['qid'] for r in rs}
    st_acc = sum(Q[q]['stored'][fm]['score'] for q in qids) / len(qids)
    _mx = max(Q[x]['stored'][fm]['completion_tokens'] for x in Q)
    st_tr = sum(Q[q]['stored'][fm]['completion_tokens'] >= 0.98 * _mx for q in qids) / len(qids)
    S[f'{m}|{t}'] = dict(model=m, task=t, n_rows=len(rs), n_questions=len(qids), missing=len(rs) - len(ok),
                         acc=sum(r['correct'] for r in ok) / max(len(ok), 1),
                         acc_lrb_convention=sum(r['correct'] or 0 for r in rs) / max(len(rs), 1),
                         lrb_stored_acc_same_q=st_acc,
                         trunc_rate=sum(r['truncated'] for r in ok) / max(len(ok), 1),
                         empty_rate=sum(r['empty'] for r in ok) / max(len(ok), 1),
                         lrb_family=fm, exact_match=(fm == m), acc_content_only=sum(r['correct_content_only'] for r in ok) / max(len(ok), 1),
                         lrb_stored_empty_rate=sum(Q[q]['stored'][fm]['empty'] for q in qids) / len(qids),
                         lrb_stored_failed_rate=sum(Q[q]['stored'][fm]['failed'] for q in qids) / len(qids),
                         lrb_stored_near_cap_rate=st_tr,
                         dup_rate_mean=sum(dup_frac) / max(len(dup_frac), 1),
                         cells_majority_identical=sum(maj_dup) / max(len(maj_dup), 1),
                         median_tokens=sorted(r['tokens'] or 0 for r in ok)[len(ok) // 2] if ok else None,
                         draws_per_q_min=min((len(v) for v in cells.values()), default=0), grader_timeouts=sum(r.get('grader_error') == 'grader_timeout' for r in ok))
json.dump(S, open(f'{OUT}/grade_summary.json', 'w'), indent=1)
with open(f'{OUT}/grade_summary.md', 'w') as f:
    f.write('| model | task | nQ | rows | missing | acc (ours) | acc LRB-conv | LRB family (stored acc) | trunc | empty | LRB empty | LRB failed | dup rate | cells >50% identical | med tok |\n|' + '---|' * 15 + '\n')
    for v in S.values():
        f.write(f"| {v['model']} | {v['task']} | {v['n_questions']} | {v['n_rows']} | {v['missing']} | {v['acc']:.3f} | {v['acc_lrb_convention']:.3f} | "
                f"{v['lrb_family']}{'' if v['exact_match'] else '*'} {v['lrb_stored_acc_same_q']:.3f} | {v['trunc_rate']:.3f} | {v['empty_rate']:.3f} | {v['lrb_stored_empty_rate']:.3f} | {v['lrb_stored_failed_rate']:.3f} | "
                f"{v['dup_rate_mean']:.3f} | {v['cells_majority_identical']:.3f} | {v['median_tokens']} |\n")
print(open(f'{OUT}/grade_summary.md').read()); print('grader timeouts', n_to, 'rows', len(out))

"""Step 1 of PLAN.md (Review-1 S12): freeze the 469-question set, key = exact prompt.
Gates: (i) paper JSONL score == release stored score for all 13 models on every sampled row;
       (ii) LRB grader on release raw_output reproduces stored score on all 469x13 cells.
Run on the CPU worker: python freeze_questions.py <recs.pkl> <jsonl_dir> <out_dir>"""
import sys, json, pickle, hashlib, collections, re, random
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrb_grader import grade
REC, JL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = ["claude-sonnet-4", "deepseek-v3-0324", "deepseek-v3.1-terminus", "deepseek-r1-0528", "gemini-2.5-flash", "gemini-2.5-pro",
          "gpt-5-chat", "gpt-5", "qwen3-235b-a22b-2507", "qwen3-235b-a22b-thinking-2507", "glm-4.6", "kimi-k2-0905", "intern-s1"]
TASKS = ['aime', 'livemathbench', 'gpqa', 'mmlupro']
N_MMLU = 90
recs = pickle.load(open(REC, 'rb'))
def norm(v):
    if v is None: return ""
    if isinstance(v, (list, dict)): return json.dumps(v)
    return str(v)
def is_failed(raw):
    return raw.startswith('Generation failed') or raw.strip() == 'failed to generate' or 'RetryError[' in raw[:200]
rows = []
for s in ['train', 'test']:
    for pos, line in enumerate(open(f'{JL}/{s}.jsonl')):
        r = json.loads(line); r['_split'] = s; r['_pos'] = pos; rows.append(r)
report = {'gate_i_failures': [], 'gate_ii_failures': [], 'notes': []}
out = []
for t in TASKS:
    # release records by exact prompt, per model
    rel = {m: collections.defaultdict(list) for m in MODELS}
    for m in MODELS:
        for r in recs.get((t, m), []):
            rel[m][norm(r.get('prompt'))].append(r)
    jrows = collections.defaultdict(list)
    for r in rows:
        if r['dataset'] == t: jrows[r['query']].append(r)
    prompts = sorted(p for p in jrows if all(p in rel[m] for m in MODELS))
    missing = [p for p in jrows if p not in prompts]
    dup_rel = sum(1 for p in prompts for m in MODELS if len(rel[m][p]) > 1)
    dup_jl = sum(1 for p in prompts if len(jrows[p]) > 1)
    report['notes'].append(f'{t}: pool prompts={len(jrows)} with all-13 release records={len(prompts)} missing={len(missing)} '
                           f'release-duplicate (prompt,model) cells={dup_rel} jsonl-duplicate prompts={dup_jl}')
    if t == 'mmlupro':
        subj = {p: re.match(r'Answer the following (.+?) question\.', p).group(1) for p in prompts}
        bys = collections.defaultdict(list)
        for p in prompts: bys[subj[p]].append(p)
        tot = len(prompts); quota = {s: N_MMLU * len(v) / tot for s, v in bys.items()}
        alloc = {s: int(q) for s, q in quota.items()}
        for s in sorted(quota, key=lambda s: (-(quota[s] - alloc[s]), s))[:N_MMLU - sum(alloc.values())]: alloc[s] += 1
        rng = random.Random(0); chosen = []
        for s in sorted(bys): chosen += rng.sample(sorted(bys[s]), alloc[s])
        report['mmlupro_alloc'] = dict(sorted(alloc.items())); report['mmlupro_population_by_subject'] = {s: len(v) for s, v in sorted(bys.items())}
        prompts = sorted(chosen)
    for p in prompts:
        qid = f"{t}-{hashlib.sha1(p.encode()).hexdigest()[:12]}"
        jr = jrows[p]
        golds = {str(r.get('ground_truth')) for m in MODELS for r in rel[m][p]}
        if len(golds) != 1: report['notes'].append(f'{qid}: ground_truth differs across models/dups: {golds}')
        gold = str(rel[MODELS[0]][p][-1].get('ground_truth'))
        stored = {}
        for m in MODELS:
            rr = rel[m][p]; r = rr[-1]  # adaptor convention: last record with that prompt
            sc = float(r['score']) if r.get('score') is not None else 0.0
            raw = r.get('raw_output') or ''
            stored[m] = {'score': sc, 'failed': bool(is_failed(raw)), 'empty': raw.strip() == '',
                         'completion_tokens': int(r.get('completion_tokens') or 0), 'prompt_tokens': int(r.get('prompt_tokens') or 0)}
            if len(rr) > 1 and len({float(x['score'] or 0) for x in rr}) > 1:
                report['notes'].append(f'{qid} {m}: {len(rr)} release dups with differing scores; last used')
            for j in jr:  # gate (i)
                if abs(float(j['records'][m]) - sc) > 1e-9:
                    report['gate_i_failures'].append([qid, m, j['_split'], j['_pos'], j['records'][m], sc])
            g, pred = grade(t, r.get('ground_truth'), raw)  # gate (ii)
            if g != sc: report['gate_ii_failures'].append([qid, m, sc, g, pred, str(r.get('prediction'))[:60]])
        out.append({'qid': qid, 'task': t, 'prompt': p, 'gold': gold,
                    'pool_rows': [{'split': j['_split'], 'pos': j['_pos'], 'index': j['index']} for j in jr],
                    'subject': re.match(r'Answer the following (.+?) question\.', p).group(1) if t == 'mmlupro' else None,
                    'stored': stored})
assert len({q['qid'] for q in out}) == len(out)
with open(f'{OUT}/questions.jsonl', 'w') as f:
    for q in out: f.write(json.dumps(q, ensure_ascii=False) + '\n')
report['n_by_task'] = dict(collections.Counter(q['task'] for q in out)); report['n_total'] = len(out)
report['n_cells'] = len(out) * len(MODELS)
report['gate_i_pass'] = not report['gate_i_failures']; report['gate_ii_pass'] = not report['gate_ii_failures']
json.dump(report, open(f'{OUT}/freeze_report.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in report.items() if k not in ('gate_i_failures', 'gate_ii_failures')}, indent=1))
print('gate_i_failures', len(report['gate_i_failures']), report['gate_i_failures'][:10])
print('gate_ii_failures', len(report['gate_ii_failures']), report['gate_ii_failures'][:10])

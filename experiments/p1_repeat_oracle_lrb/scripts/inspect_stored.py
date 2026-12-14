# Inspect LRB release stored outputs per model (4 tasks) to decide thinking / max_tokens settings (MODEL_SETTINGS.md).
import pickle, collections, statistics as st, json, re, sys
recs = pickle.load(open('/tmp/lrbaud_rel/recs.pkl', 'rb'))
TASKS = ['aime', 'gpqa', 'mmlupro', 'livemathbench']
M8 = ["claude-sonnet-4", "qwen3-235b-a22b-2507", "deepseek-r1-0528", "deepseek-v3-0324", "deepseek-v3.1-terminus", "glm-4.6", "intern-s1", "qwen3-235b-a22b-thinking-2507"]
k0 = next(iter(recs))
print('example keys', k0, sorted(recs[k0][0].keys()))
for m in M8:
    print('=====', m)
    allct = []
    for t in TASKS:
        rs = recs.get((t, m), [])
        ct = [int(r.get('completion_tokens') or 0) for r in rs]
        pt = [int(r.get('prompt_tokens') or 0) for r in rs]
        raw = [r.get('raw_output') or '' for r in rs]
        allct += ct
        think_open = sum('<think>' in x for x in raw); think_close = sum('</think>' in x for x in raw)
        ratio = [len(x) / c for x, c in zip(raw, ct) if c > 0]
        mx = max(ct) if ct else 0
        print(f"{t:14s} n={len(rs)} ct_med={st.median(ct) if ct else 0:.0f} ct_max={mx} n_at_max={sum(c==mx for c in ct)} n>=0.98max={sum(c>=0.98*mx for c in ct)} "
              f"pt_max={max(pt) if pt else 0} <think>={think_open} </think>={think_close} chars/tok_med={st.median(ratio) if ratio else 0:.2f} chars/tok_p10={sorted(ratio)[len(ratio)//10] if ratio else 0:.2f} "
              f"empty={sum(x.strip()=='' for x in raw)} failed={sum(bool(re.search(r'Generation failed|RetryError|Error code|APIError|Traceback', x)) for x in raw[:])}")
    c = collections.Counter(allct)
    print('top ct values', sorted(c.items(), key=lambda kv: -kv[0])[:6])
    # show one example raw start/end for aime
    rs = recs.get(('aime', m), [])
    if rs:
        r = max(rs, key=lambda r: int(r.get('completion_tokens') or 0))
        print('LONGEST aime raw head:', repr((r.get('raw_output') or '')[:300]))
        print('LONGEST aime raw tail:', repr((r.get('raw_output') or '')[-200:]))
        r = rs[0]
        print('aime[0] ct', r.get('completion_tokens'), 'chars', len(r.get('raw_output') or ''), 'head', repr((r.get('raw_output') or '')[:200]))
    other = {k: v for k, v in rs[0].items() if k not in ('raw_output', 'prompt')} if rs else {}
    print('other fields', json.dumps(other, default=str)[:600])

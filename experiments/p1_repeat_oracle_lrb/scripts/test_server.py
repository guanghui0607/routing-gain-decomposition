"""Server check (not generation): 8 short requests (2 per task, max_tokens 48) -> prompt_tokens vs LRB stored, text head.
usage: python test_server.py <questions.jsonl> <model_tag> <url> <out.json>"""
import sys, json, time
from openai import OpenAI
Qf, M, URL, OUT = sys.argv[1:5]
Q = [json.loads(l) for l in open(Qf)]
c = OpenAI(base_url=URL, api_key='x', timeout=600)
res = []
for t in ['aime', 'livemathbench', 'gpqa', 'mmlupro']:
    for q in [x for x in Q if x['task'] == t][:2]:
        t0 = time.time()
        r = c.chat.completions.create(model=M, messages=[{'role': 'user', 'content': q['prompt']}], temperature=0.2, top_p=1.0, seed=1,
                                      max_tokens=48, extra_body={'top_k': -1, 'min_p': 0.0, 'repetition_penalty': 1.0})
        msg = r.choices[0].message
        rs = getattr(msg, 'reasoning_content', None) or getattr(msg, 'reasoning', None) or (msg.model_extra or {}).get('reasoning_content') or (msg.model_extra or {}).get('reasoning')
        res.append({'qid': q['qid'], 'ours_prompt_tokens': r.usage.prompt_tokens, 'lrb_prompt_tokens': q['stored'][M]['prompt_tokens'],
                    'finish': r.choices[0].finish_reason, 'content_head': (msg.content or '')[:80], 'reasoning_head': (rs or '')[:80], 'lat': round(time.time() - t0, 1)})
        print(json.dumps(res[-1], ensure_ascii=False))
json.dump(res, open(OUT, 'w'), indent=1)

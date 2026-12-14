"""Split the non-pilot questions of one model across servers (all 10 draws of a question on one server), balancing
LRB's stored completion tokens for that model in proportion to server weights. Pilot qids stay with the pilot client.
usage: python make_split.py <questions.jsonl> <pilot_qids.txt> <model> <out_prefix> name1:w1 name2:w2 ..."""
import sys, json, hashlib
Qf, Pf, M, OUT = sys.argv[1:5]; srv = [(s.split(':')[0], float(s.split(':')[1])) for s in sys.argv[5:]]
pilot = {l.strip() for l in open(Pf) if l.strip()}
Q = [json.loads(l) for l in open(Qf)]
load = {n: 0.0 for n, _ in srv}; W = dict(srv); assign = {n: [] for n, _ in srv}
for t in ['aime', 'livemathbench', 'gpqa', 'mmlupro']:
    qs = sorted([q for q in Q if q['task'] == t and q['qid'] not in pilot], key=lambda q: -q['stored'][M]['completion_tokens'] if M in q['stored'] else 0)
    for q in qs:
        n = min(load, key=lambda n: load[n] / W[n])
        assign[n].append(q['qid']); load[n] += max(q['stored'].get(M, {}).get('completion_tokens', 1000), 200)
for n in assign:
    open(f'{OUT}_{n}.txt', 'w').write('\n'.join(assign[n]) + '\n')
    print(n, len(assign[n]), 'stored-token load', int(load[n]))

import sys, argparse, json, numpy as np
from pathlib import Path
sys.path.insert(0, 'experiments/p1_proteus/scripts')
import proteus_aligned as pa
old = pa.legacy_module()
for pool in ('RB_PAPER', 'SPROUT'):
    a = argparse.Namespace(pool=pool, protocol='paper', split_seed=1001, seed=0,
                           sprout_prompts=Path('experiments/p1_proteus/data/sprout_prompts.jsonl'))
    d = pa.load_data(a, old)
    S, L, c = d['scores'], d['labels'], np.asarray(d['costs'], float)
    tr, te = d['train'], d['test']
    St, Lt = S[te], L[te]
    tasks = sorted(set(Lt))
    def policy(select_rows, select_labels):
        pick = {}
        for t in tasks:
            m = select_labels == t
            pick[t] = int(np.argmax(select_rows[m].mean(0))) if m.any() else int(np.argmax(S[tr].mean(0)))
        return np.array([pick[t] for t in Lt])
    out = {}
    for name, rows, labs in (('task_oracle_test_selected', St, Lt), ('task_policy_train_selected', S[tr], L[tr])):
        pk = policy(rows, labs); y = St[np.arange(len(te)), pk]
        out[name] = {'micro': float(y.mean()*100), 'macro': float(np.mean([y[Lt == t].mean() for t in tasks])*100),
                     'cost_per_1k': float(c[pk].mean()*1000)}
    out['best_single'] = {'micro': float(St.mean(0).max()*100), 'cost_per_1k': float(c[int(St.mean(0).argmax())]*1000)}
    out['query_oracle'] = {'micro': float(St.max(1).mean()*100)}
    out['n_test'] = int(len(te)); out['n_tasks'] = len(tasks); out['n_models'] = int(S.shape[1])
    print(pool, json.dumps(out, indent=1), flush=True)

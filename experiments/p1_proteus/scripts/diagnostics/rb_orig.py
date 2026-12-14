import pandas as pd, numpy as np, os
from huggingface_hub import hf_hub_download
for fn in ['routerbench_0shot.pkl', 'routerbench_5shot.pkl']:
    try:
        p = hf_hub_download('withmartian/routerbench', fn, repo_type='dataset', cache_dir='/root/rbcache')
    except Exception as e:
        print(fn, 'DOWNLOAD FAIL', e); continue
    df = pd.read_pickle(p)
    models = [c for c in df.columns if c + '|total_cost' in df.columns]
    S = df[models].astype(float).values; C = df[[m + '|total_cost' for m in models]].astype(float).values
    print('==', fn, df.shape, 'n models', len(models), 'eval_name n', df['eval_name'].nunique() if 'eval_name' in df else None)
    print('   score values', np.unique(np.round(S[~np.isnan(S)], 3))[:8], 'frac fractional %.3f' % np.mean((S > 0) & (S < 1)))
    acc = np.nanmean(S, 0); cost = np.nanmean(C, 0) * 1000
    j = int(np.argmin(cost)); b = int(np.nanargmax(acc))
    print(f'   cheapest {models[j]} {acc[j]*100:.1f}% ${cost[j]:.3f}/1K | best {models[b]} {acc[b]*100:.1f}% ${cost[b]:.3f}/1K | random {np.nanmean(acc)*100:.1f} | oracle {np.nanmean(np.nanmax(S,1))*100:.1f}')
    Sb = (S >= 0.5).astype(float); Sb[np.isnan(S)] = np.nan
    print(f'   binarized>=0.5: best {np.nanmax(np.nanmean(Sb,0))*100:.1f} random {np.nanmean(np.nanmean(Sb,0))*100:.1f} oracle {np.nanmean(np.nanmax(Sb,1))*100:.1f}')
    if 'eval_name' in df: print('   evals', df['eval_name'].value_counts().head(12).to_dict())

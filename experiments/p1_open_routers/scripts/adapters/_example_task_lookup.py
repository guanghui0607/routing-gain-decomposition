"""Smoke adapter for pipeline checks only: 1-NN train row's task (test task labels are not given), scored by that
task's train-mean correctness."""
import numpy as np

SEEDS = 1
VARIANTS = ["example_task_lookup"]


def fit_predict(ctx):
    S = np.nan_to_num(ctx["scores_train"], nan=0.0); L = ctx["labels_train"]
    tm = {t: S[L == t].mean(0) for t in set(L.tolist())}
    nn = (ctx["emb_test"] @ ctx["emb_train"].T).argmax(1)
    return {"example_task_lookup": np.stack([tm[L[j]] for j in nn])}

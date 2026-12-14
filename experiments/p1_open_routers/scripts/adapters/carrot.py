"""CARROT (Somerstep et al., arXiv 2502.03261), kNN estimator, official code github.com/somerstep/CARROT @ 3e6acff.

Faithful port of carrot/train_and_infer.py::tune_n_neighbors / train_knn (task='regression', the call used for
the 'carrot-knn' router): sklearn KNeighborsRegressor, metric='cosine', default weights='uniform', one
multi-output regressor over all models' scores, k chosen from {2,4,...,512} by 5-fold cross_val_score(scoring='r2')
on the TRAINING rows only, then refit on all training rows. tune_n_neighbors below is the verbatim regression branch (modulo the
`cv` argument, see NOTES)."""
import json

import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

SEEDS = 1
VARIANTS = ["carrot_knn"]
NOTES = (
    "carrot_knn: CARROT's kNN accuracy estimator (official repo somerstep/CARROT @ 3e6acff, train_and_infer.py "
    "train_knn(task='regression')): one multi-output sklearn KNeighborsRegressor, metric='cosine', weights='uniform' "
    "(sklearn default; CARROT does not set it), k tuned over [2**i for i in 1..9] = 2..512 by 5-fold CV with "
    "scoring='r2' on the split's training rows only, refit on all training rows. Target = per-model score matrix "
    "(fractional LRB scores kept as-is, as CARROT regresses raw scores). Features = pool-default MiniLM-384, "
    "L2-normalized (CARROT's paper uses text-embedding-3-small; 'carrot-knn-sbert' uses MiniLM-L12). "
    "CV fold order: CARROT calls cross_val_score(cv=5) = unshuffled KFold on rows that train_test_split has already "
    "shuffled; our training rows arrive sorted by index (grouped by task), so we use KFold(5, shuffle=True, "
    "random_state=split_seed), which reproduces CARROT's effective random folds instead of task-blocked folds. "
    "Output = the estimated ACCURACY per model only. CARROT's router argmaxes (1-mu)*acc_hat - mu*cost_hat; its kNN "
    "also estimates per-query cost (RouterBench: standardized $ cost; SPROUT: output tokens). Our pools price each "
    "model at a per-model constant (ctx['costs']), so no cost estimator is fitted and the shared hull lambda grid "
    "prices cost (equivalent to CARROT's own route_routerbench static-average-cost rule). The RoBERTa variant "
    "(carrot-roberta) is not run: it needs text fine-tuning of roberta-base."
)


### KNN ### (regression branch verbatim from CARROT carrot/train_and_infer.py; cv passed as a KFold object)
def tune_n_neighbors(X_train, Y_train, n_neighbors_range, metric='cosine', cv=5, task='classification'):
    best_score = -float('inf')
    best_n_neighbors = None
    for n_neighbors in n_neighbors_range:
        if task == 'classification':
            raise NotImplementedError("CARROT's carrot-knn router uses task='regression'")
        KNN = KNeighborsRegressor(n_neighbors=n_neighbors, metric=metric)
        scores = cross_val_score(KNN, X_train, Y_train, cv=cv, scoring='r2')
        mean_score = np.mean(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_n_neighbors = n_neighbors
    return int(best_n_neighbors), best_score


def fit_predict(ctx):
    Y = ctx["scores_train"]
    if not np.isfinite(Y).all():
        raise RuntimeError("scores_train has NaN/invalid entries; CARROT's kNN regressor has no missing-label rule")
    X = ctx["emb_train"].astype(np.float64)
    n_range = [2 ** i for i in range(1, 10)]
    if max(n_range) > int(0.8 * len(X)):
        raise RuntimeError("k grid exceeds CV fold size")
    cv = KFold(n_splits=5, shuffle=True, random_state=int(ctx["split_seed"]))
    k, cv_r2 = tune_n_neighbors(X, Y, n_range, metric='cosine', cv=cv, task='regression')
    knn = KNeighborsRegressor(n_neighbors=k, metric='cosine').fit(X=X, y=Y)
    P = knn.predict(ctx["emb_test"].astype(np.float64))
    (ctx["workdir"] / "carrot_knn_selection.json").write_text(json.dumps({"k": k, "cv_r2": float(cv_r2)}) + "\n")
    print(f"carrot_knn split={ctx['split_seed']}: k={k} cv_r2={cv_r2:.4f}", flush=True)
    return {"carrot_knn": P}

"""Model-relative within-task AUC (ANALYSIS_PLAN_20261027.md, amendment to I).

within_task_auc (ft_scale.py) asks whether a predictor ranks a model's correct answers above its wrong ones
within a task; a predictor that only knows query difficulty (all models right / all wrong) scores well on
it. Routing needs the model-relative part. Per (task, model) cell: AUC of (logit_qm - mean over valid
models of logit_q.) for the label 1[y_qm > ybar_q], over queries where the valid models disagree
(ybar_q strictly between min and max), same cell minimums as within_task_auc (>= 30 rows, >= 5 per class).
"""
import numpy as np


def relative_auc(pred, scores, valid, labels, min_n=30, min_class=5):
    from sklearn.metrics import roc_auc_score
    p = np.clip(np.asarray(pred, float), 1e-6, 1 - 1e-6)
    z = np.log(p) - np.log1p(-p)
    v = np.asarray(valid) > 0
    y = np.asarray(scores, float)
    cnt = v.sum(1)
    zbar = np.where(cnt > 0, (z * v).sum(1) / np.maximum(cnt, 1), 0.0)
    ybar = np.where(cnt > 0, (y * v).sum(1) / np.maximum(cnt, 1), 0.0)
    ymax = np.where(v, y, -np.inf).max(1); ymin = np.where(v, y, np.inf).min(1)
    disagree = (cnt >= 2) & (ymax > ymin)
    aucs = []
    for task in np.unique(labels):
        rows = (labels == task) & disagree
        for m in range(p.shape[1]):
            ok = rows & v[:, m]
            lab = (y[ok, m] > ybar[ok]).astype(int)
            if ok.sum() < min_n or lab.sum() < min_class or (1 - lab).sum() < min_class:
                continue
            aucs.append(roc_auc_score(lab, z[ok, m] - zbar[ok]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)

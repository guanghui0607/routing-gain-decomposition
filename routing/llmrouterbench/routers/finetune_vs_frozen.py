#!/usr/bin/env python3
"""Does END-TO-END fine-tuning a small backbone on the ROUTING objective beat
using it frozen? Cheap proxy (22M MiniLM, CPU) for the user's "ft a 1B model"
idea.

Key distinction the user raised:
  * FROZEN backbone + train heads  = just another frozen encoder. Already shown:
    7B-bearing multiview-1024 -> probe-AUC 0.826, and that gain doesn't even reach
    macro ([[embedding-vs-head-bottleneck]]). So frozen-1B is bracketed & dead.
  * TRUE end-to-end FT on routing labels = the ONE untested lever: frozen embeddings
    are pretrained for SEMANTIC similarity, not for "which model answers correctly".
    FT could extract routing-specific features a semantic encoder never exposes.

This tests the second at small scale: fine-tune all-MiniLM-L6-v2 (22M) end-to-end
with M sigmoid heads + masked BCE, vs the SAME backbone frozen. Metric = probe-AUC
(macro over models) predicting per-model correctness on the seed42 test split.
If FT >> frozen -> routing-specific representation helps -> justifies a 1B run.
If FT ≈ frozen or overfits -> dead at this label budget (8710 train) at any scale.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import _score_tables, _load_jsonl

TRAIN = "baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
TEST  = "baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
BCE   = "router_data/supervised_pca96_seed42.p_te.npz"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAXLEN = 128
torch.manual_seed(0)
torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

class Router(nn.Module):
    def __init__(self, M, frozen):
        super().__init__()
        self.bb = AutoModel.from_pretrained(MODEL)
        if frozen:
            for p in self.bb.parameters(): p.requires_grad = False
        self.head = nn.Linear(self.bb.config.hidden_size, M)
        self.frozen = frozen
    def meanpool(self, hs, mask):
        m = mask.unsqueeze(-1).float()
        return (hs*m).sum(1)/m.sum(1).clamp(min=1)
    def forward(self, ids, mask):
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            hs = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state
        emb = self.meanpool(hs, mask)
        return self.head(emb)

def tokenize(tok, queries):
    enc = tok(queries, padding='max_length', truncation=True, max_length=MAXLEN, return_tensors='pt')
    return enc['input_ids'], enc['attention_mask']

def probe_auc(logits, yte_mat):
    p = torch.sigmoid(logits).cpu().numpy(); aucs=[]
    for m in range(yte_mat.shape[1]):
        y = yte_mat[:,m]; ok = ~np.isnan(y)
        b = (y[ok]>=0.999).astype(int)
        if ok.sum()<50 or b.min()==b.max(): continue
        aucs.append(roc_auc_score(b, p[ok,m]))
    return float(np.mean(aucs)), len(aucs)

def run(frozen, train_q, te_q, ytr, yte, tok, epochs=8):
    M = ytr.shape[1]; dev='cpu'
    net = Router(M, frozen).to(dev); net.train()
    ids_tr, msk_tr = tokenize(tok, train_q)
    ids_te, msk_te = tokenize(tok, te_q)
    Ytr = torch.tensor(np.nan_to_num(ytr,nan=0.0), dtype=torch.float32)
    Mtr = torch.tensor(~np.isnan(ytr), dtype=torch.float32)
    ds = TensorDataset(ids_tr, msk_tr, Ytr, Mtr)
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    params = [{'params': net.head.parameters(), 'lr': 1e-3}]
    if not frozen: params.append({'params': net.bb.parameters(), 'lr': 2e-5})
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    best=0.0
    for ep in range(epochs):
        net.train(); t0=time.time()
        for ids,msk,y,mk in dl:
            opt.zero_grad()
            logit = net(ids,msk)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit,y,reduction='none')*mk).sum()/mk.sum()
            loss.backward(); opt.step()
        # eval
        net.eval()
        with torch.no_grad():
            outs=[]
            for i in range(0,len(te_q),64):
                outs.append(net(ids_te[i:i+64], msk_te[i:i+64]))
            logit_te = torch.cat(outs)
        auc,nm = probe_auc(logit_te, yte)
        best=max(best,auc)
        print(f"  [{'frozen' if frozen else 'FT'}] ep{ep} auc={auc:.4f} (best {best:.4f}) {time.time()-t0:.0f}s", flush=True)
    return best

def main():
    train=_load_jsonl(_HERE/TRAIN); test=_load_jsonl(_HERE/TEST)
    z=np.load(_HERE/BCE,allow_pickle=True); models=[str(m) for m in z['models']]
    tr_score,_,_=_score_tables(train,models); te_score,_,_=_score_tables(test,models)
    train_q=[r['query'] for r in train]; te_q=[r['query'] for r in test]
    tok=AutoTokenizer.from_pretrained(MODEL)
    print(f"train={len(train_q)} test={len(te_q)} models={len(models)}  (MiniLM 22M, max_len={MAXLEN})\n")
    print("=== FROZEN backbone + trained head (= our frozen baseline) ===")
    af = run(True, train_q, te_q, tr_score, te_score, tok, epochs=12)
    print("\n=== END-TO-END fine-tune backbone + head (routing objective) ===")
    at = run(False, train_q, te_q, tr_score, te_score, tok, epochs=8)
    print(f"\n=== VERDICT (probe-AUC, predict per-model correctness) ===")
    print(f"  frozen MiniLM : {af:.4f}")
    print(f"  FT     MiniLM : {at:.4f}   Δ={at-af:+.4f}")
    print(f"  (frozen multiview-7enc reference = 0.826; MiniLM-frozen earlier = 0.795)")
    print(f"  FT >> frozen => routing-specific FT extracts new info -> justify 1B.")
    print(f"  FT <= frozen / overfits => representation FT dead at 8710-label budget.")

if __name__=="__main__":
    main()

"""PRE-REGISTERED convergence check (DESIGN_20261031 E3, Review 1 [S16]): GraphRouter via LLMRouterBench's adaptor
with config.yaml train_epoch doubled (LRB_GR_EPOCH_MULT=2: 2000 -> 4000), all else identical to lrb_graphrouter.py.
Emitted as variant graphrouter_ep2x so the 1x results are not overwritten."""
import importlib.util
import os
from pathlib import Path

os.environ["LRB_GR_EPOCH_MULT"] = "2"
_spec = importlib.util.spec_from_file_location("lrb_adaptors", Path(__file__).parent / "lrb_adaptors.py")
_A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_A)
SEEDS = 1
VARIANTS = ["graphrouter_ep2x"]
NOTES = _A.NOTES + " EPOCH CHECK: GraphRouter train_epoch x2 (2000 -> 4000); selected epoch and per-epoch val utility recorded."


def fit_predict(ctx):
    out = _A.fit_predict(ctx, variants=["graphrouter"])
    return {"graphrouter_ep2x": out["graphrouter"]}

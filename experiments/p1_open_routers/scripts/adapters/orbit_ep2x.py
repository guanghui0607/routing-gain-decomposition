"""PRE-REGISTERED convergence check (PLAN.md 2026-10-31): the ORBIT methods with every `training.epochs` doubled
(ORBIT_EPOCH_MULT=2), all else identical to orbit.py. RouteFM (a frozen checkpoint) is not re-run."""
import importlib.util
import os
from pathlib import Path

os.environ["ORBIT_EPOCH_MULT"] = "2"
_spec = importlib.util.spec_from_file_location("orbit", Path(__file__).parent / "orbit.py")
_O = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_O)
BASE = ["equirouter", "omnirouter", "uniroute", "causal_rmsoftmax"]
SEEDS = _O.SEEDS
VARIANTS = [v + "_ep2x" for v in BASE]
NOTES = _O.NOTES + " EPOCH CHECK: every ORBIT training.epochs x2 (EquiRouter 10, OmniRouter 100, UniRoute 10, RM-Softmax 600)."


def fit_predict(ctx):
    out = _O.fit_predict(ctx, skip_routefm=True)
    return {v + "_ep2x": out[v] for v in BASE}

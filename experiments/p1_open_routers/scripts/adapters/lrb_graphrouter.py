"""GraphRouter via LLMRouterBench's adaptor (implementation and NOTES in lrb_adaptors.py)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("lrb_adaptors", Path(__file__).parent / "lrb_adaptors.py")
_A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_A)
SEEDS = 1
VARIANTS = ["graphrouter"]
NOTES = _A.NOTES


def fit_predict(ctx):
    return _A.fit_predict(ctx, variants=VARIANTS)

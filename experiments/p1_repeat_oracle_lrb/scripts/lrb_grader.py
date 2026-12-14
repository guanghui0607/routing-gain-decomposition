"""LRB's own rule-based graders, imported UNCHANGED from the LLMRouterBench clone (same loader as regrade.py).
Only import-time dependencies (loguru, datasets) are stubbed; evaluate() code is LRB's."""
import sys, os, types, importlib.util
LRB = os.environ.get('LRB_ROOT', '/opt/or_lrbad/src/LLMRouterBench')
sys.path.append('/opt/opus55/venv311/lib/python3.11/site-packages')  # pylatexenc only
sys.path.insert(0, LRB)
lg = types.ModuleType('loguru')
class _L:
    def __getattr__(self, n): return lambda *a, **k: None
lg.logger = _L(); sys.modules.setdefault('loguru', lg)
ds = types.ModuleType('datasets'); ds.Dataset = object; ds.disable_progress_bars = lambda: None; ds.load_dataset = None
sys.modules.setdefault('datasets', ds)
ev = types.ModuleType('evaluation'); ev.__path__ = [LRB + '/evaluation']; sys.modules['evaluation'] = ev
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
_load('evaluation.base_evaluator', LRB + '/evaluation/base_evaluator.py')
_load('evaluation.deepscaler_rm', LRB + '/evaluation/deepscaler_rm.py')
_A = _load('evaluation.AIME.aime', LRB + '/evaluation/AIME/aime.py')
_G = _load('evaluation.GPQA.gpqa', LRB + '/evaluation/GPQA/gpqa.py')
_M = _load('evaluation.MMLUPro.mmlupro', LRB + '/evaluation/MMLUPro/mmlupro.py')
_LM = _load('evaluation.LiveMathBench.livemathbench', LRB + '/evaluation/LiveMathBench/livemathbench.py')
_CLS = {'aime': _A.AIMEEvaluator, 'gpqa': _G.GPQAEvaluator, 'mmlupro': _M.MMLUProEvaluator, 'livemathbench': _LM.LiveMathBenchEvaluator}
_INST = {k: object.__new__(c) for k, c in _CLS.items()}

def grade(task, gold, text):
    """Returns (correct: float 0/1, prediction: str). gold = release ground_truth; text = graded output text."""
    key = 'Answer' if task == 'aime' else 'answer'
    out = _CLS[task].evaluate(_INST[task], {key: str(gold)}, text or '')
    return float(bool(out['is_correct'])), str(out['prediction'])

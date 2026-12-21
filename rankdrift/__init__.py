"""RankDrift: statistical auditing of binary ranking stability across control mixtures."""

from .engine import P
from .audit import analysis, arrays, clean, fine_order, load_csv
from .examples import generate
from .forecast import predict
from .joint import audit as joint_audit
from .stable import check, forecasts
from .trial import commit, evaluate

__version__ = "1.2.0"

__all__ = [
    "P",
    "__version__",
    "analysis",
    "arrays",
    "check",
    "clean",
    "commit",
    "evaluate",
    "fine_order",
    "forecasts",
    "generate",
    "joint_audit",
    "load_csv",
    "predict",
]

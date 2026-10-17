"""TTC proof ablation package (A0-A5 matched-FA). Offline research only."""
from .rules import ARMS, first_warning, onsets
from .stats import clopper_pearson, holm, mcnemar_exact, poisson_rate_ci, wilcoxon_signed_rank

__all__ = [
    "ARMS",
    "first_warning",
    "onsets",
    "mcnemar_exact",
    "wilcoxon_signed_rank",
    "clopper_pearson",
    "poisson_rate_ci",
    "holm",
]

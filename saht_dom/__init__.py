"""SAHT-DOM: Self-Supervised Active Hypothesis Testing on a Deterministic Operator Manifold."""

from .operators import (
    compute_broadband_fft,
    compute_fast_ees_cpw,
    compute_parks_vector_mcsa,
    compute_morlet_cwt,
    compute_order_spectrum,
    causal_health_index_and_fpt,
    empirical_bayes_wiener_rul,
    compute_acquisition_cost,
)
from .models import (
    PLEThresholdStem,
    GatedPhysicsBlock,
    DMSAE,
    PLEGatedEncoder,
    ActivePoolCausalGRU,
    MetaGRPOPolicy,
)
from .proxies import (
    strict_visible_recon_residual,
    single_pass_headbank_mc,
    evaluate_three_state_gate,
    conformal_rul_interval,
    causal_monotone_filter,
)
from .grpo import train_label_free_grpo

__all__ = [
    "compute_broadband_fft",
    "compute_fast_ees_cpw",
    "compute_parks_vector_mcsa",
    "compute_morlet_cwt",
    "compute_order_spectrum",
    "causal_health_index_and_fpt",
    "empirical_bayes_wiener_rul",
    "compute_acquisition_cost",
    "PLEThresholdStem",
    "GatedPhysicsBlock",
    "DMSAE",
    "PLEGatedEncoder",
    "ActivePoolCausalGRU",
    "MetaGRPOPolicy",
    "strict_visible_recon_residual",
    "single_pass_headbank_mc",
    "evaluate_three_state_gate",
    "conformal_rul_interval",
    "causal_monotone_filter",
    "train_label_free_grpo",
]

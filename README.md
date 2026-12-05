# SAHT-DOM: Self-Supervised Active Hypothesis Testing on a Deterministic Operator Manifold

Official reference implementation of **SAHT-DOM**, a label-free closed-loop active sensing and signal-processing framework for rotating-machinery fault diagnosis and remaining useful life (RUL) prognostics.

> **Repository Scope**: This repository provides the complete SAHT-DOM algorithm architecture, closed-form physical signal-processing operator manifold, strictly visible epistemic proxy engine, label-free GRPO controller, competing deep baseline definitions, and zero-leakage unit tests. No raw benchmark datasets are redistributed here; official public download links and data preparation guidelines are provided in [`data/README.md`](data/README.md).

---

## Core Architecture Overview

SAHT-DOM decouples online sensing control from downstream supervised fault classification or RUL regression:

1. **Mode I Synchronous Buffer & Channel-Broadcast Cost Lattice (`saht_dom/operators.py`)**:
   Starts every inspection window from a single default axis (`c0`) and selectively unmasks companion sensors (`unmask(c)`) or activates exact closed-form physical operators (`activate(tau)`) — including broadband FFT, Fast Enhanced Envelope Spectrum (Fast-EES), Cepstrum Pre-Whitened Squared Envelope Spectrum (CPW-SES), 8-pole PMSM Park's Vector MCSA, zero-padded Morlet CWT, angular order tracking, and constant-run-in (`n_h = 10`) causal Max-Envelope Health Index / First Predicting Time (FPT) detection.
2. **Lightweight Representation Encoders & Single-Pass Epistemic HeadBanks (`saht_dom/models.py`)**:
   - `DMSAE` (~55K core parameters): Dropout-Masked Spectral Autoencoder with LayerNorm whitening for multi-accelerometer bearing fault diagnosis.
   - `PLEGatedEncoder` (~86K core parameters): Piecewise-Linear Embedding (PLE) threshold stem + SiLU-gated physics residual blocks + 5-head single-pass HeadBank for high-rate vibration + stator-current multi-modal diagnosis.
   - `ActivePoolCausalGRU` (~30K core parameters): Active-channel max-pooling 52-d Causal-GRU + residual skip + 3-head single-pass HeadBank + Goodness-of-Fit-gated Empirical-Bayes Wiener fusion for cross-rig and cross-equipment RUL prognostics.
3. **Strictly Visible Label-Free Dual Proxies & Three-State Stopping Gate (`saht_dom/proxies.py`)**:
   - Computes the visible-only + frozen-healthy-prior spectral residual (`strict_visible_recon_residual`) without ever reading unobserved channels or unexecuted operators.
   - Evaluates epistemic dispersion via a single frozen encoder pass followed by 20 fast stochastic HeadBank passes (`single_pass_headbank_mc`).
   - Enforces a validation-calibrated three-state gate (`STOP_SATURATED`, `STOP_BUDGET`, `STOP_EXHAUSTED`) and split-conformal 95% RUL prediction intervals (`conformal_rul_interval`).
4. **Label-Free Action-Masked GRPO & Zero-Shot Cross-Rig Transfer (`saht_dom/grpo.py`)**:
   Optimizes a compact 9-dimensional topology-agnostic controller (`MetaGRPOPolicy`) using group-relative (`G = 8`) Self-Supervised Value of Information (SS-VoI) rewards with zero fault or RUL labels, enabling zero-shot policy transfer across distinct sampling rates, sensor modalities, and machinery classes.

---

## Repository Structure

```text
SAHT-DOM/
├── saht_dom/
│   ├── __init__.py       # Public package API
│   ├── operators.py      # Deterministic physical operator manifold, causal HI/FPT & EB-Wiener
│   ├── models.py         # DMSAE, PLEGatedEncoder, ActivePoolCausalGRU, MetaGRPOPolicy
│   ├── proxies.py        # Strict Eq. (10) residual, 1x enc + 20x HeadBank MC, 3-state gate, conformal PI
│   ├── grpo.py           # Label-free G=8 action-masked GRPO optimizer
│   └── baselines.py      # Competing deep baselines & forward-hook MMAC profiler
├── scripts/
│   └── run_demo_pipeline.py   # Self-contained end-to-end architecture demonstration
├── tests/
│   └── test_architecture_smoke.py  # Architecture, strict Eq. (10) zero-peeking & causality unit tests
├── data/
│   └── README.md         # Official download links & schema for all public/industrial benchmarks
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify forward passes, strict Eq. (10) zero-hidden-peeking, and strict causality
PYTHONPATH=. python tests/test_architecture_smoke.py

# 2. Run the self-contained diagnosis & RUL pipeline demo
PYTHONPATH=. python scripts/run_demo_pipeline.py
```

---

## Benchmarks & Datasets

See [`data/README.md`](data/README.md) for official public links to:
- **Fault Diagnosis**: CWRU Bearing Data (12 kHz, 3-Ch) and Paderborn University KAT Bearing DataSet (64 kHz, vibration + 2 stator currents).
- **Run-to-Failure RUL Prognostics**: XJTU-SY Bearing Datasets (25.6 kHz, 2-Ch), LDM-UPB Multi-Modal Bearing Dataset (64–128 kHz, vibration + housing temperature/load), IEEE PHM 2012 PRONOSTIA (25.6 kHz, 2-Ch), plus de-identified industrial 3-channel bearing and 3-modality milling-cutter schemas.

## License

This project is released under the [MIT License](LICENSE).

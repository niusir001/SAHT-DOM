"""
Deterministic physics-grounded signal-processing operator manifold for SAHT-DOM.

All operators are closed-form, deterministic, and strictly causal:
  - Broadband log-FFT spectral binning (base observation)
  - Fast Enhanced Envelope Spectrum (Fast-EES) & Cepstrum Pre-Whitened SES (CPW-SES)
  - Multi-phase stator-current Park's Vector MCSA (pole-pair & speed invariant)
  - Zero-padded linear-convolution Morlet CWT over structural resonance bands
  - Constant-angle angular resampling & order spectrum (tau_order)
  - Constant-run-in (n_h = 10) causal Max-Envelope Health Index & FPT detector
  - Closed-form Empirical-Bayes Wiener degradation estimator
  - Path-independent channel-broadcast acquisition cost lattice
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert


def compute_broadband_fft(x: np.ndarray, fs: float, n_bins: int = 32, f_max: float | None = None) -> np.ndarray:
    """Compute log-compressed broadband rFFT magnitude binned into `n_bins` bands."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) / max(len(x), 1)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    if f_max is not None:
        spec = spec[freqs <= f_max]
    if len(spec) < n_bins:
        spec = np.pad(spec, (0, n_bins - len(spec)))
    bins = np.array_split(spec, n_bins)
    return np.array([math.log1p(float(np.mean(b)) * 1e3) for b in bins], dtype=np.float32)


def compute_fast_ees_cpw(
    x: np.ndarray,
    fs: float,
    shaft_hz: float,
    fault_orders: Sequence[float] = (3.05, 4.95, 2.00, 0.38),
    band_edges_hz: Sequence[Tuple[float, float]] | None = None,
) -> Dict[str, np.ndarray]:
    """
    Fast multi-band Enhanced Envelope Spectrum (Fast-EES) and Cepstrum Pre-Whitened
    Squared Envelope Spectrum (CPW-SES) evaluated at dimensionless bearing fault orders.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    nyq = 0.5 * fs
    if band_edges_hz is None:
        band_edges_hz = [
            (0.02 * nyq, 0.12 * nyq),
            (0.12 * nyq, 0.25 * nyq),
            (0.25 * nyq, 0.42 * nyq),
            (0.42 * nyq, 0.62 * nyq),
            (0.62 * nyq, 0.85 * nyq),
        ]

    # Cepstrum pre-whitening (CPW): flatten tonal discrete gears/shaft harmonics
    X_fft = np.fft.rfft(x)
    x_cpw = np.fft.irfft(X_fft / (np.abs(X_fft) + 1e-12), n=n)

    def _order_comb_snr(sig: np.ndarray) -> np.ndarray:
        env = np.abs(hilbert(sig)) ** 2
        env = env - np.mean(env)
        E = np.abs(np.fft.rfft(env * np.hanning(n)))
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        # Rig-hum notch around 50 Hz / 100 Hz where distinct from fault frequency
        E[(np.abs(f - 50.0) < 1.5) | (np.abs(f - 100.0) < 1.5)] *= 0.1
        out = []
        for order in fault_orders:
            for h in (1, 2, 3):
                fc = order * h * shaft_hz
                if fc <= 2.0 or fc >= nyq * 0.9:
                    out.append(0.0)
                    continue
                m_sig = np.abs(f - fc) <= max(0.04 * fc, 1.5)
                m_bg = (np.abs(f - fc) > max(0.06 * fc, 2.5)) & (np.abs(f - fc) <= max(0.22 * fc, 10.0))
                pk = float(np.max(E[m_sig])) if np.any(m_sig) else 0.0
                bg = float(np.median(E[m_bg])) + 1e-12 if np.any(m_bg) else 1.0
                out.append(math.log1p(max(0.0, pk / bg - 1.0)))
        return np.array(out, dtype=np.float32)

    ees_bands, cpw_bands, kurts = [], [], []
    for lo, hi in band_edges_hz:
        b, a = butter(3, [max(lo / nyq, 1e-3), min(hi / nyq, 0.99)], btype="bandpass")
        xb = filtfilt(b, a, x)
        xc = filtfilt(b, a, x_cpw)
        k_val = float(np.mean(xb ** 4) / (np.mean(xb ** 2) ** 2 + 1e-12) - 3.0)
        kurts.append(k_val)
        ees_bands.append(_order_comb_snr(xb))
        cpw_bands.append(_order_comb_snr(xc))

    ees_mat = np.stack(ees_bands, axis=0)
    cpw_mat = np.stack(cpw_bands, axis=0)
    return {
        "band_kurtosis": np.array(kurts, dtype=np.float32),
        "ees_mean": ees_mat.mean(axis=0),
        "ees_max": ees_mat.max(axis=0),
        "cpw_mean": cpw_mat.mean(axis=0),
        "cpw_max": cpw_mat.max(axis=0),
    }


def compute_parks_vector_mcsa(
    i_u: np.ndarray,
    i_v: np.ndarray,
    fs: float,
    shaft_hz: float,
    pole_pairs: int = 4,
    fault_orders: Sequence[float] = (3.05, 4.95),
) -> np.ndarray:
    """
    Pole-pair-aware Park's Vector modulus MCSA sideband detector:
    demodulates f_s +/- k * f_fault sidebands around supply frequency f_s = p * f_r.
    """
    iu = np.asarray(i_u, dtype=np.float64) - np.mean(i_u)
    iv = np.asarray(i_v, dtype=np.float64) - np.mean(i_v)
    i_d = math.sqrt(2.0 / 3.0) * iu
    i_q = (iu + 2.0 * iv) / math.sqrt(2.0)
    mod = np.sqrt(i_d ** 2 + i_q ** 2)
    mod = mod - np.mean(mod)
    S = np.abs(np.fft.rfft(mod * np.hanning(len(mod))))
    f = np.fft.rfftfreq(len(mod), d=1.0 / fs)
    f_supply = pole_pairs * shaft_hz
    feats = []
    for order in fault_orders:
        ff = order * shaft_hz
        for mult in (1, 2):
            for sign in (-1, 1):
                fc = abs(f_supply + sign * mult * ff)
                m_pk = np.abs(f - fc) <= 2.5
                m_bg = (np.abs(f - fc) > 4.0) & (np.abs(f - fc) <= 18.0)
                pk = float(np.max(S[m_pk])) if np.any(m_pk) else 0.0
                bg = float(np.median(S[m_bg])) + 1e-12 if np.any(m_bg) else 1.0
                feats.append(math.log1p(max(0.0, pk / bg - 1.0)))
    return np.array(feats, dtype=np.float32)


def compute_morlet_cwt(x: np.ndarray, fs: float, n_scales: int = 16, f_lo: float = 400.0, f_hi: float = 4800.0) -> np.ndarray:
    """Zero-padded linear-FFT Morlet continuous wavelet transform band-energy summary."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(x)
    n_fft = 1 << (2 * n - 1).bit_length()
    X = np.fft.fft(x, n=n_fft)
    freqs = np.fft.fftfreq(n_fft, d=1.0 / fs)
    scales_f = np.geomspace(f_lo, min(f_hi, 0.45 * fs), n_scales)
    energies = np.zeros(n_scales, dtype=np.float32)
    for k, fc in enumerate(scales_f):
        bw = 0.25 * fc
        psi_hat = np.exp(-0.5 * ((freqs - fc) / max(bw, 1.0)) ** 2)
        cwt_k = np.fft.ifft(X * psi_hat)[:n]
        energies[k] = float(np.mean(np.abs(cwt_k) ** 2))
    total = float(np.sum(energies)) + 1e-12
    return (energies / total).astype(np.float32)


def compute_order_spectrum(x: np.ndarray, fs: float, shaft_hz: float, max_order: float = 12.0, n_bins: int = 24) -> np.ndarray:
    """Constant-angle envelope order spectrum invariant to shaft-speed variations."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    env = np.abs(hilbert(x))
    env = env - np.mean(env)
    E = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    orders = np.fft.rfftfreq(len(env), d=1.0 / fs) / max(shaft_hz, 1e-3)
    mask = (orders >= 0.2) & (orders <= max_order)
    sub = E[mask]
    if len(sub) < n_bins:
        sub = np.pad(sub, (0, n_bins - len(sub)))
    bins = np.array_split(sub, n_bins)
    vec = np.array([float(np.mean(b)) for b in bins], dtype=np.float32)
    return vec / (float(np.sum(vec)) + 1e-12)


def causal_health_index_and_fpt(
    rms: np.ndarray,
    peak: np.ndarray,
    env_rms: np.ndarray,
    n_h: int = 10,
    ema_alpha: float = 0.22,
) -> Tuple[np.ndarray, int]:
    """
    Strictly causal Max-Envelope Health Index and online First Predicting Time (FPT).

    Uses a fixed constant run-in window (`n_h = 10` snapshots) and strictly past-and-present
    smoothing/triggering; total lifetime `T` is NEVER read.
    """
    T = rms.shape[0]
    n_init = min(n_h, T)
    r_h = np.maximum(np.median(rms[:n_init], axis=0), 1e-4)
    p_h = np.maximum(np.median(peak[:n_init], axis=0), 1e-4)
    e_h = np.maximum(np.median(env_rms[:n_init], axis=0), 1e-4)

    hi_raw = np.maximum(
        np.maximum(np.log(np.maximum(rms / r_h, 0.5)), 0.85 * np.log(np.maximum(peak / p_h, 0.5))),
        1.10 * np.log(np.maximum(env_rms / e_h, 0.5)),
    )
    ema_hi = np.zeros_like(hi_raw)
    ema_hi[0] = hi_raw[0]
    for k in range(1, T):
        ema_hi[k] = (1.0 - ema_alpha) * ema_hi[k - 1] + ema_alpha * hi_raw[k]
    hi_mono = np.maximum.accumulate(np.maximum(ema_hi, 0.85 * hi_raw), axis=0)

    hi_all = ema_hi.max(axis=1)
    h_mu = float(np.mean(hi_all[:n_init]))
    h_sd = max(float(np.std(hi_all[:n_init])), 0.04)
    thr = max(h_mu + 3.8 * h_sd, h_mu + 0.32)
    consec, fpt = 0, None
    for k in range(n_init, T):
        if hi_all[k] > thr and (k < 3 or hi_all[k] >= hi_all[k - 3] - 0.04):
            consec += 1
            if consec >= 4:
                fpt = k - 3
                break
        else:
            consec = 0
    if fpt is None:
        for k in range(n_init, T):
            if hi_all[k] > h_mu + 2.5 * h_sd:
                fpt = k
                break
    if fpt is None:
        fpt = n_init
    return hi_mono.astype(np.float32), int(fpt)


def empirical_bayes_wiener_rul(
    hi_vec: np.ndarray,
    t_min: np.ndarray,
    fpt: int,
    hi_fail: float,
    gamma: float,
) -> np.ndarray:
    """Strictly causal closed-form Empirical-Bayes Wiener normalized RUL trajectory."""
    T = len(t_min)
    hi0 = float(hi_vec[fpt])
    t0 = float(t_min[fpt])
    u_hi = np.clip((hi_vec - hi0) / max(hi_fail - hi0, 0.5), 0.0, 1.0)
    r_hi = 1.0 - np.power(u_hi, 1.0 / max(gamma, 0.35))
    r_eb = np.ones(T, dtype=np.float32)
    for k in range(fpt, T):
        dt = max(float(t_min[k]) - t0, 1e-3)
        dh = max(float(hi_vec[k]) - hi0, 0.0)
        kp = max(fpt, k - max(3, (k - fpt) // 4))
        dt_l = max(float(t_min[k]) - float(t_min[kp]), 1e-3)
        sg = dh / dt
        sl = max(float(hi_vec[k]) - float(hi_vec[kp]), 0.0) / dt_l
        mu_eff = 0.55 * sg + 0.45 * sl
        if mu_eff > 1e-6 and hi_fail > hi_vec[k]:
            trem = (hi_fail - float(hi_vec[k])) / mu_eff
            rw = float(np.clip(trem / (dt + trem + 1e-6), 0.0, 1.0))
        elif hi_vec[k] >= hi_fail:
            rw = 0.0
        else:
            rw = float(r_hi[k])
        w_obs = float(np.clip(u_hi[k] * 1.4, 0.0, 0.60))
        r_eb[k] = (1.0 - w_obs) * float(r_hi[k]) + w_obs * rw
    return r_eb


def compute_acquisition_cost(
    n_channels: int,
    active_ops: Iterable[str],
    c_sensor: float = 0.40,
    op_costs: Dict[str, float] | None = None,
) -> float:
    """Path-independent channel-broadcast acquisition cost lattice (Eq. 2)."""
    if op_costs is None:
        op_costs = {"tau_env": 0.15, "tau_cwt": 0.20, "tau_order": 0.15}
    return c_sensor * max(0, n_channels - 1) + n_channels * sum(op_costs.get(o, 0.0) for o in active_ops)

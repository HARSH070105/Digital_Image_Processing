"""Heterogeneous OFDM multicarrier channel simulator & water-filling power allocator.

Implements Section III.B and Section VI.B of the proposal:
- K orthogonal sub-channels with per-subcarrier SNR_k and uncoded BER p_k = Q(sqrt(2 * SNR_k)).
- Case A (Urban Multipath Fading): Frequency-selective multipath Rayleigh channel impulse
  response h[n] -> FFT -> deep localized spectral notches and high BER variance across K subcarriers.
- Case B (Distance-based Attenuation): Gradual monotonic SNR degradation across subcarriers
  (AWGN-dominated path loss profile), testing adaptive FEC limits near lower capacity bounds.
- Classical Shannon Water-filling power allocation for Separation Baseline (Section VI.C.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fec import q_func


@dataclass
class ChannelProfile:
    """Snapshot of a K-subcarrier heterogeneous OFDM channel realization."""

    case_name: str               # 'case_a_multipath' or 'case_b_attenuation'
    n_subcarriers: int           # K
    avg_snr_db: float            # Average SNR in dB
    channel_gains_sq: np.ndarray # |H_k|^2 normalized so mean(|H_k|^2) == 1
    snr_linear: np.ndarray       # Per-subcarrier linear SNR_k
    snr_db: np.ndarray           # Per-subcarrier SNR in dB
    raw_ber: np.ndarray          # Uncoded BPSK BER p_k = Q(sqrt(2 * SNR_k))
    sorted_indices: np.ndarray   # Indices sorting subcarriers from lowest BER p_1 to highest p_K


def water_filling_power(
    channel_gains_sq: np.ndarray,
    avg_snr_linear: float,
) -> np.ndarray:
    """Solve classical Shannon water-filling across K parallel subchannels.

    Maximizes sum_k log2(1 + P_k * |H_k|^2 / N_0) subject to (1/K) * sum_k P_k <= P_tot,
    where avg_snr_linear = P_tot / N_0. Returns allocated power multipliers P_k / P_tot
    such that mean(power_weights) == 1.0, and effective SNR_k = power_weights[k] * |H_k|^2 * avg_snr.
    """
    g = np.maximum(np.asarray(channel_gains_sq, dtype=np.float64), 1e-12)
    k_sub = len(g)
    # Noise-to-gain ratio n0_over_g = 1 / (g * avg_snr_linear)
    inv_g = 1.0 / (g * max(avg_snr_linear, 1e-9))

    # Exact finite water-filling via sorting inv_g
    order = np.argsort(inv_g)
    inv_sorted = inv_g[order]
    total_budget = float(k_sub)  # sum(p_k) = K so mean(p_k) = 1.0

    water_level = 0.0
    for m in range(k_sub, 0, -1):
        mu = (total_budget + np.sum(inv_sorted[:m])) / m
        if mu > inv_sorted[m - 1]:
            water_level = mu
            break
    weights = np.maximum(water_level - inv_g, 0.0)
    mean_w = float(np.mean(weights))
    if mean_w > 0:
        weights /= mean_w
    return weights


class HeterogeneousOFDMChannel:
    """Simulates BPSK transmission over K heterogeneous OFDM subcarriers."""

    def __init__(self, n_subcarriers: int = 64):
        self.n_subcarriers = n_subcarriers

    def sample_profile(
        self,
        case: str,
        avg_snr_db: float,
        seed: Optional[int] = None,
        power_weights: Optional[np.ndarray] = None,
    ) -> ChannelProfile:
        """Generate a K-subcarrier channel profile for Case A or Case B."""
        rng = np.random.default_rng(seed)
        k_sub = self.n_subcarriers
        avg_snr_lin = 10.0 ** (avg_snr_db / 10.0)

        if case in ("case_a", "case_a_multipath", "multipath"):
            # Case A: Urban Multipath Fading (6-tap exponential power delay profile)
            n_taps = 6
            tau = np.arange(n_taps, dtype=np.float64)
            pdp = np.exp(-tau / 1.8)
            pdp /= np.sum(pdp)
            h_time = (rng.normal(0.0, 1.0, size=n_taps) + 1j * rng.normal(0.0, 1.0, size=n_taps)) * np.sqrt(pdp / 2.0)
            H_freq = np.fft.fft(h_time, n=k_sub)
            gains_sq = np.abs(H_freq) ** 2
            # Normalize average channel power gain to 1.0 across subcarriers for fair SNR sweep
            gains_sq = gains_sq / max(float(np.mean(gains_sq)), 1e-12)
            # Floor tiny spectral nulls slightly at -25 dB relative gain to keep LLR finite
            gains_sq = np.maximum(gains_sq, 10.0 ** (-2.5))
            case_label = "case_a_multipath"
        elif case in ("case_b", "case_b_attenuation", "attenuation"):
            # Case B: Gradual Distance-based / Frequency-rolloff Attenuation (AWGN dominated)
            # Deterministic smooth spectral/attenuation slope (~12 dB span across subcarriers)
            # plus mild small-scale shadowing perturbation
            idx = np.linspace(0.0, 1.0, k_sub)
            att_db = 6.0 - 12.0 * (idx ** 1.15)  # +6 dB down to -6 dB across subcarriers
            jitter_db = rng.normal(0.0, 0.35, size=k_sub)
            gains_sq = 10.0 ** ((att_db + jitter_db) / 10.0)
            gains_sq = gains_sq / float(np.mean(gains_sq))
            case_label = "case_b_attenuation"
        else:
            raise ValueError(f"Unknown channel case: {case}")

        if power_weights is not None:
            pw = np.asarray(power_weights, dtype=np.float64)
            eff_gains = gains_sq * pw
        else:
            eff_gains = gains_sq

        snr_lin = np.maximum(eff_gains * avg_snr_lin, 1e-9)
        snr_db = 10.0 * np.log10(snr_lin)
        raw_ber = q_func(np.sqrt(2.0 * snr_lin))
        sorted_indices = np.argsort(raw_ber)  # ascending BER: p_1 <= p_2 <= ... <= p_K

        return ChannelProfile(
            case_name=case_label,
            n_subcarriers=k_sub,
            avg_snr_db=avg_snr_db,
            channel_gains_sq=gains_sq,
            snr_linear=snr_lin,
            snr_db=snr_db,
            raw_ber=raw_ber,
            sorted_indices=sorted_indices,
        )

    def transmit_bits(
        self,
        coded_bits: np.ndarray,
        subcarrier_ids: np.ndarray,
        profile: ChannelProfile,
        rng: np.random.Generator,
        power_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transmit coded_bits over assigned subcarriers and return soft channel LLRs.

        Model: BPSK modulation x in {+1, -1}, y = h_eff * x + n, where n ~ N(0, sigma_0^2),
        and matched-filter normalized LLR = 2 * y * h_eff / sigma_0^2 = 2 * (y/h_eff) * SNR_k.
        Zero-power subcarriers (if water-filling turns off a deep fade) yield 0.0 erasure LLR.
        """
        n_bits = len(coded_bits)
        if n_bits == 0:
            return np.zeros(0, dtype=np.float64)

        sc = np.asarray(subcarrier_ids, dtype=np.int32)
        if len(sc) != n_bits:
            raise ValueError("subcarrier_ids must match coded_bits length")

        # Per-bit effective SNR_k
        if power_weights is not None:
            avg_snr_lin = 10.0 ** (profile.avg_snr_db / 10.0)
            snr_k = profile.channel_gains_sq[sc] * np.asarray(power_weights, dtype=np.float64)[sc] * avg_snr_lin
        else:
            snr_k = profile.snr_linear[sc]

        tx = 1.0 - 2.0 * np.asarray(coded_bits, dtype=np.float64)  # 0 -> +1, 1 -> -1
        llrs = np.zeros(n_bits, dtype=np.float64)
        active = snr_k > 1e-9
        if np.any(active):
            sigma = 1.0 / np.sqrt(2.0 * snr_k[active])
            rx = tx[active] + rng.normal(0.0, sigma)
            llrs[active] = 2.0 * rx / (sigma ** 2)
        return llrs

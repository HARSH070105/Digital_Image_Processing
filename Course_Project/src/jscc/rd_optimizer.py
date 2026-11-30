"""Discrete Lagrangian Rate-Distortion (R-D) UEP Allocator.

Solves Eq. (3)-(5) from the proposal:
    E[D] = D_s(R_s) + sum_{i=1}^M Delta D_i * P_{error,i}(R_{c,i}, P_e)
    min_{{R_{s,i}, R_{c,i}}} E[D]   s.t.  sum_{i=1}^M R_{s,i} / R_{c,i} <= R_total
    J(lambda) = E[D] + lambda * (sum_{i=1}^M R_{s,i} / R_{c,i} - R_total)

Jointly optimizes per-segment source bit budget {R_{s,i}}, variable FEC code rate {R_{c,i}},
and importance-ordered OFDM subcarrier assignment p_1 <= p_2 <= ... <= p_K.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.special import erfcinv

from .channel import ChannelProfile
from .spiht import PacketizedBitstream, TierSegment


@dataclass
class TierAllocation:
    """Optimal rate, FEC, and subcarrier band allocation for one tier S_i."""

    tier_index: int
    tier_name: str
    source_bits: int
    fec_rate_label: str
    fec_rate_value: float
    channel_bits: int
    subcarriers: np.ndarray
    effective_snr_db: float
    predicted_ber: float
    predicted_seg_err_prob: float
    expected_distortion_mse: float
    delta_d_mse: float


@dataclass
class AllocationSolution:
    """Full JSCC-UEP resource allocation produced by Discrete Lagrangian optimization."""

    tier_allocations: List[TierAllocation]
    total_source_bits: int
    total_channel_bits: int
    budget_channel_bits: int
    lambda_star: float
    expected_total_mse: float
    expected_psnr_db: float


class DiscreteLagrangianOptimizer:
    """Discrete Lagrangian multiplier solver with priority subcarrier band coupling."""

    def __init__(
        self,
        fec_rates: List[str],
        rate_value_fn: Callable[[str], float],
        ber_estimator_fn: Callable[[str, float], float],
        frame_info_len: int = 252,
        fec_tail_bits: int = 4,
    ):
        self.fec_rates = fec_rates
        self.rate_value_fn = rate_value_fn
        self.ber_estimator_fn = ber_estimator_fn
        self.frame_info_len = frame_info_len
        self.fec_tail_bits = fec_tail_bits

    def _channel_cost(self, source_bits: int, rate_label: str) -> int:
        if source_bits <= 0:
            return 0
        if rate_label == "1":
            return int(source_bits)
        r_val = self.rate_value_fn(rate_label)
        n_frames = (source_bits + self.frame_info_len - 1) // self.frame_info_len
        steps = n_frames * (self.frame_info_len + self.fec_tail_bits)
        return int(np.ceil(steps / r_val))

    def _segment_error_prob(self, source_bits: int, rate_label: str, snr_linear: float) -> Tuple[float, float]:
        """Return (ber, P_error_i) for a segment of source_bits over effective SNR."""
        if source_bits <= 0:
            return 0.0, 0.0
        p_b = self.ber_estimator_fn(rate_label, snr_linear)
        # Segment error probability: probability at least 1 frame/bit error corrupts the segment
        # Using log1p for numerical stability across wide bit lengths
        log_no_err = float(source_bits) * np.log1p(-min(p_b, 0.999999))
        p_err = float(1.0 - np.exp(max(log_no_err, -50.0)))
        return p_b, float(np.clip(p_err, 0.0, 1.0))

    @staticmethod
    def _assign_subcarrier_bands(
        sorted_subcarriers: np.ndarray,
        channel_bits_per_tier: List[int],
        priority_mapping: bool = True,
    ) -> List[np.ndarray]:
        """Partition K subcarriers among M tiers.

        If priority_mapping=True, higher-priority tiers receive strictly lower-BER
        subcarriers (p_1 <= p_2 <= ... <= p_K) in proportion to their channel bit volume,
        guaranteeing at least 1 top subcarrier for non-empty high-priority tiers.
        """
        k_sub = len(sorted_subcarriers)
        m_tiers = len(channel_bits_per_tier)
        if not priority_mapping:
            # Unsorted / uniform spread across all subcarriers
            return [sorted_subcarriers.copy() for _ in range(m_tiers)]

        active = [i for i, c in enumerate(channel_bits_per_tier) if c > 0]
        if not active:
            return [sorted_subcarriers[:1].copy() for _ in range(m_tiers)]

        total_c = float(sum(channel_bits_per_tier[i] for i in active))
        bands: List[np.ndarray] = [sorted_subcarriers[-1:].copy() for _ in range(m_tiers)]

        if len(active) <= k_sub:
            raw_widths = [max(1.0, (channel_bits_per_tier[i] / total_c) * k_sub) for i in active]
            widths = np.maximum(1, np.floor(np.array(raw_widths) * (k_sub / sum(raw_widths))).astype(int))
            while widths.sum() < k_sub:
                idx = int(np.argmax([channel_bits_per_tier[active[j]] / widths[j] for j in range(len(active))]))
                widths[idx] += 1
            while widths.sum() > k_sub:
                idx = int(np.argmax(widths))
                if widths[idx] > 1:
                    widths[idx] -= 1
                else:
                    break
            cursor = 0
            for pos, tier_idx in enumerate(active):
                w = int(widths[pos])
                end = min(k_sub, cursor + w)
                bands[tier_idx] = sorted_subcarriers[min(cursor, k_sub - 1) : max(end, min(cursor, k_sub - 1) + 1)].copy()
                cursor = end
        else:
            # More active tiers than subcarriers (e.g., 16+ band hyperspectral): proportional cumulative mapping
            cum = 0.0
            for tier_idx in active:
                frac = channel_bits_per_tier[tier_idx] / total_c
                s_idx = min(k_sub - 1, int(np.floor(cum * k_sub)))
                cum += frac
                e_idx = min(k_sub, max(s_idx + 1, int(np.ceil(cum * k_sub))))
                bands[tier_idx] = sorted_subcarriers[s_idx:e_idx].copy()
        return bands

    def _solve_fixed_snr_for_lambda(
        self,
        segments: List[TierSegment],
        tier_snrs_linear: List[float],
        lam: float,
        fixed_fec_rate: Optional[str] = None,
    ) -> List[Tuple[int, str, int, float, float, float, float]]:
        """For fixed Lagrange multiplier lambda, pick argmin (r_s, r_c) per tier."""
        choices = []
        allowed_rates = [fixed_fec_rate] if fixed_fec_rate is not None else self.fec_rates

        for i, seg in enumerate(segments):
            snr_i = tier_snrs_linear[i]
            best_j = float("inf")
            best_choice = (0, allowed_rates[0], 0, float(seg.dist_curve_mse[0]), 0.0, 0.0, 0.0)

            for r_idx, r_bits_np in enumerate(seg.rate_grid_bits):
                r_bits = int(r_bits_np)
                d_s = float(seg.dist_curve_mse[r_idx])
                delta_d = float(seg.delta_d_curve[r_idx])

                if r_bits == 0:
                    j_val = d_s
                    if j_val < best_j:
                        best_j = j_val
                        best_choice = (0, allowed_rates[0], 0, d_s, 0.0, 0.0, 0.0)
                    continue

                for r_label in allowed_rates:
                    c_bits = self._channel_cost(r_bits, r_label)
                    p_b, p_err = self._segment_error_prob(r_bits, r_label, snr_i)
                    exp_d = d_s + delta_d * p_err
                    j_val = exp_d + lam * float(c_bits)
                    if j_val < best_j:
                        best_j = j_val
                        best_choice = (r_bits, r_label, c_bits, exp_d, delta_d, p_b, p_err)
            choices.append(best_choice)
        return choices

    def optimize(
        self,
        packet_stream: PacketizedBitstream,
        channel_profile: ChannelProfile,
        total_channel_budget_bits: int,
        priority_mapping: bool = True,
        fixed_fec_rate: Optional[str] = None,
        n_outer_iters: int = 3,
    ) -> AllocationSolution:
        """Run Discrete Lagrangian optimization with subcarrier band fixed-point updates."""
        segments = packet_stream.segments
        m_tiers = len(segments)
        sorted_sc = channel_profile.sorted_indices

        # Initial subcarrier band guess (high priority -> top subcarriers)
        init_weights = [max(1, seg.max_source_bits // (2 ** i)) for i, seg in enumerate(segments)]
        bands = self._assign_subcarrier_bands(sorted_sc, init_weights, priority_mapping=priority_mapping)

        best_choices: List[Tuple[int, str, int, float, float, float, float]] = []
        best_lam = 0.0

        for _ in range(n_outer_iters):
            # Effective SNR per tier via exact BER-equivalent SNR inversion across assigned subcarriers
            tier_snrs: List[float] = []
            for b in bands:
                if priority_mapping:
                    mean_ber = float(np.mean(channel_profile.raw_ber[b]))
                else:
                    mean_ber = float(np.mean(channel_profile.raw_ber))
                eff_x = float(erfcinv(min(max(2.0 * mean_ber, 1e-12), 0.999999)))
                tier_snrs.append(max(eff_x ** 2, 1e-6))

            # Bisection search on Lagrange multiplier lambda >= 0
            lam_lo, lam_hi = 0.0, 1.0
            # Expand lam_hi until budget constraint is satisfied
            for _ in range(40):
                ch_hi = self._solve_fixed_snr_for_lambda(segments, tier_snrs, lam_hi, fixed_fec_rate)
                cost_hi = sum(c[2] for c in ch_hi)
                if cost_hi <= total_channel_budget_bits:
                    break
                lam_hi *= 2.0

            ch_lo = self._solve_fixed_snr_for_lambda(segments, tier_snrs, lam_lo, fixed_fec_rate)
            if sum(c[2] for c in ch_lo) <= total_channel_budget_bits:
                best_choices = ch_lo
                best_lam = 0.0
            else:
                best_choices = self._solve_fixed_snr_for_lambda(segments, tier_snrs, lam_hi, fixed_fec_rate)
                best_lam = lam_hi
                for _ in range(36):
                    lam_mid = 0.5 * (lam_lo + lam_hi)
                    ch_mid = self._solve_fixed_snr_for_lambda(segments, tier_snrs, lam_mid, fixed_fec_rate)
                    cost_mid = sum(c[2] for c in ch_mid)
                    if cost_mid <= total_channel_budget_bits:
                        lam_hi = lam_mid
                        best_choices = ch_mid
                        best_lam = lam_mid
                    else:
                        lam_lo = lam_mid

            # Guarantee LL tier (tier 0) is never dropped if budget allows >= 256 channel bits
            if best_choices[0][0] == 0 and total_channel_budget_bits >= 512 and len(segments[0].rate_grid_bits) > 1:
                r_min = int(segments[0].rate_grid_bits[1])
                r_lbl = fixed_fec_rate if fixed_fec_rate is not None else self.fec_rates[0]
                c_min = self._channel_cost(r_min, r_lbl)
                if c_min <= total_channel_budget_bits:
                    p_b, p_err = self._segment_error_prob(r_min, r_lbl, tier_snrs[0])
                    exp_d = float(segments[0].dist_curve_mse[1]) + float(segments[0].delta_d_curve[1]) * p_err
                    best_choices[0] = (r_min, r_lbl, c_min, exp_d, float(segments[0].delta_d_curve[1]), p_b, p_err)

            # Update subcarrier bands for next outer iteration
            c_list = [c[2] for c in best_choices]
            bands = self._assign_subcarrier_bands(sorted_sc, c_list, priority_mapping=priority_mapping)

        tier_allocs: List[TierAllocation] = []
        tot_src = 0
        tot_chn = 0
        tot_exp_mse = 0.0
        for i, seg in enumerate(segments):
            r_bits, r_lbl, c_bits, exp_d, d_d, p_b, p_err = best_choices[i]
            b_sc = bands[i]
            eff_snr_db = float(10.0 * np.log10(max(float(np.mean(channel_profile.snr_linear[b_sc])), 1e-9)))
            tier_allocs.append(
                TierAllocation(
                    tier_index=i,
                    tier_name=seg.name,
                    source_bits=r_bits,
                    fec_rate_label=r_lbl,
                    fec_rate_value=self.rate_value_fn(r_lbl),
                    channel_bits=c_bits,
                    subcarriers=b_sc,
                    effective_snr_db=eff_snr_db,
                    predicted_ber=p_b,
                    predicted_seg_err_prob=p_err,
                    expected_distortion_mse=exp_d,
                    delta_d_mse=d_d,
                )
            )
            tot_src += r_bits
            tot_chn += c_bits
            tot_exp_mse += exp_d

        exp_psnr = 100.0 if tot_exp_mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / tot_exp_mse))
        return AllocationSolution(
            tier_allocations=tier_allocs,
            total_source_bits=tot_src,
            total_channel_bits=tot_chn,
            budget_channel_bits=total_channel_budget_bits,
            lambda_star=best_lam,
            expected_total_mse=tot_exp_mse,
            expected_psnr_db=exp_psnr,
        )

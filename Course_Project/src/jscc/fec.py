"""Variable-rate Forward Error Correction: RCPC (Hagenauer, 1988) & Short-Block LDPC.

Implements:
1. RCPCManager: Rate-Compatible Punctured Convolutional codes with mother rate 1/3,
   constraint length K_c = 5, generators (25, 33, 37)_8, puncturing period P = 8,
   supporting rates {1/3, 4/9, 1/2, 4/7, 2/3, 4/5, 8/9, 1.0}.
   Features batched vectorized Soft-Decision Viterbi decoding over finite-length frames.
2. LDPCManager: Systematic short-block LDPC codes (rates {1/3, 1/2, 2/3, 4/5, 1.0})
   with cached GF(2) generator matrices and batched Normalized Min-Sum Belief Propagation.
3. Analytical/calibrated BER lookup for the Discrete Lagrangian R-D optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import erfc

# Puncturing period P = 8 for mother rate R0 = 1/3 (3 x 8 = 24 bits max per 8 info bits)
# Rate-compatible nested masks: higher rates strictly subset lower-rate masks.
RCPC_PUNCTURE_TABLES: Dict[str, Tuple[float, np.ndarray]] = {
    "1/3": (
        1.0 / 3.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.uint8,
        ),
    ),
    "4/9": (
        4.0 / 9.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "1/2": (
        1.0 / 2.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "4/7": (
        4.0 / 7.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "2/3": (
        2.0 / 3.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 1, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "4/5": (
        4.0 / 5.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "8/9": (
        8.0 / 9.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
    "1": (
        1.0,
        np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    ),
}


def q_func(x: np.ndarray) -> np.ndarray:
    """Gaussian Q-function Q(x) = 0.5 * erfc(x / sqrt(2))."""
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


@dataclass
class EncodedFrames:
    """Container for framed and FEC-encoded bitstream."""

    coded_bits: np.ndarray     # 1D uint8 array of transmitted channel bits
    n_info_bits: int           # Original unpadded info bit count
    n_frames: int              # Number of delay-constrained frames
    frame_info_len: int        # Info bits per frame (before tail bits)
    tail_bits: int             # Tail bits appended per frame
    rate_label: str            # e.g. '1/3', '1/2', '4/5', '1'
    rate_value: float          # Numeric code rate
    coded_len_per_frame: int   # Coded bits per frame


class RCPCManager:
    """Rate-Compatible Punctured Convolutional codec with batched Soft-Decision Viterbi."""

    # Mother code: K_c = 5 (memory m = 4, 16 states), generators in octal (25, 33, 37)
    # Binary: g0 = 10101 (21), g1 = 11011 (27), g2 = 11111 (31)
    GENERATORS = (0o25, 0o33, 0o37)
    MEMORY = 4
    N_STATES = 16
    PERIOD = 8

    def __init__(self, frame_info_len: int = 252):
        self.frame_info_len = frame_info_len
        self._build_trellis()
        self._ber_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _build_trellis(self) -> None:
        m = self.MEMORY
        n_states = self.N_STATES
        next_state = np.zeros((n_states, 2), dtype=np.int32)
        out_bits = np.zeros((n_states, 2, 3), dtype=np.uint8)

        # Previous states table for fast vectorized Viterbi backward/forward step
        prev_states = np.zeros((n_states, 2), dtype=np.int32)
        prev_inputs = np.zeros((n_states, 2), dtype=np.int32)
        prev_out_idx = np.zeros((n_states, 2), dtype=np.int32)  # index in 0..7
        fill_cnt = np.zeros(n_states, dtype=np.int32)

        for s in range(n_states):
            for u in (0, 1):
                reg = (u << m) | s
                ns = (reg >> 1) & (n_states - 1)
                next_state[s, u] = ns
                c_vec = [bin(reg & g).count("1") & 1 for g in self.GENERATORS]
                out_bits[s, u] = c_vec
                out_idx = (c_vec[0] << 2) | (c_vec[1] << 1) | c_vec[2]

                k = fill_cnt[ns]
                prev_states[ns, k] = s
                prev_inputs[ns, k] = u
                prev_out_idx[ns, k] = out_idx
                fill_cnt[ns] += 1

        self.next_state = next_state
        self.out_bits = out_bits
        self.prev_states = prev_states        # (16, 2)
        self.prev_inputs = prev_inputs        # (16, 2)
        self.prev_out_idx = prev_out_idx      # (16, 2)

        # 8 possible 3-bit output vectors mapped to BPSK (+1 for 0, -1 for 1)
        codebook = np.zeros((8, 3), dtype=np.float64)
        for idx in range(8):
            b0 = (idx >> 2) & 1
            b1 = (idx >> 1) & 1
            b2 = idx & 1
            codebook[idx] = [1.0 - 2.0 * b0, 1.0 - 2.0 * b1, 1.0 - 2.0 * b2]
        self.codebook_bpsk = codebook  # (8, 3)

    @staticmethod
    def available_rates() -> List[str]:
        return ["1/3", "4/9", "1/2", "4/7", "2/3", "4/5", "8/9", "1"]

    @staticmethod
    def rate_value(rate_label: str) -> float:
        return float(RCPC_PUNCTURE_TABLES[rate_label][0])

    def _puncture_positions(self, n_steps: int, rate_label: str) -> np.ndarray:
        """Boolean mask of shape (n_steps, 3) indicating transmitted bits."""
        _, pattern = RCPC_PUNCTURE_TABLES[rate_label]  # (3, 8)
        reps = (n_steps + self.PERIOD - 1) // self.PERIOD
        tiled = np.tile(pattern, reps)[:, :n_steps]    # (3, n_steps)
        return tiled.T.astype(bool)                    # (n_steps, 3)

    def encode(self, bits: np.ndarray, rate_label: str) -> EncodedFrames:
        """Encode a 1D bit vector into delay-constrained frames at RCPC rate_label."""
        bits_u8 = np.asarray(bits, dtype=np.uint8)
        n_info = len(bits_u8)
        if n_info == 0:
            return EncodedFrames(
                coded_bits=np.zeros(0, dtype=np.uint8),
                n_info_bits=0,
                n_frames=0,
                frame_info_len=self.frame_info_len,
                tail_bits=0,
                rate_label=rate_label,
                rate_value=self.rate_value(rate_label),
                coded_len_per_frame=0,
            )

        if rate_label == "1":
            return EncodedFrames(
                coded_bits=bits_u8.copy(),
                n_info_bits=n_info,
                n_frames=1,
                frame_info_len=n_info,
                tail_bits=0,
                rate_label="1",
                rate_value=1.0,
                coded_len_per_frame=n_info,
            )

        f_len = self.frame_info_len
        n_frames = (n_info + f_len - 1) // f_len
        padded_len = n_frames * f_len
        if padded_len > n_info:
            padded = np.concatenate([bits_u8, np.zeros(padded_len - n_info, dtype=np.uint8)])
        else:
            padded = bits_u8

        frames = padded.reshape(n_frames, f_len)
        # Append MEMORY zero tail bits per frame to terminate trellis at state 0
        tails = np.zeros((n_frames, self.MEMORY), dtype=np.uint8)
        frames_t = np.concatenate([frames, tails], axis=1)  # (B, T)
        n_steps = frames_t.shape[1]

        # Vectorized convolutional encoding across all B frames simultaneously
        mother = np.zeros((n_frames, n_steps, 3), dtype=np.uint8)
        states = np.zeros(n_frames, dtype=np.int32)
        for t in range(n_steps):
            u = frames_t[:, t].astype(np.int32)
            mother[:, t, :] = self.out_bits[states, u, :]
            states = self.next_state[states, u]

        mask = self._puncture_positions(n_steps, rate_label)  # (T, 3)
        coded_frames = mother[:, mask]  # (B, coded_len_per_frame)
        return EncodedFrames(
            coded_bits=coded_frames.reshape(-1),
            n_info_bits=n_info,
            n_frames=n_frames,
            frame_info_len=f_len,
            tail_bits=self.MEMORY,
            rate_label=rate_label,
            rate_value=self.rate_value(rate_label),
            coded_len_per_frame=coded_frames.shape[1],
        )

    def decode(self, rx_llrs: np.ndarray, meta: EncodedFrames) -> np.ndarray:
        """Batched Soft-Decision Viterbi decoding from channel LLRs (LLR = log P(0)/P(1))."""
        if meta.n_info_bits == 0:
            return np.zeros(0, dtype=np.uint8)

        if meta.rate_label == "1":
            hard = (rx_llrs[: meta.n_info_bits] < 0.0).astype(np.uint8)
            return hard

        n_frames = meta.n_frames
        n_steps = meta.frame_info_len + meta.tail_bits
        mask = self._puncture_positions(n_steps, meta.rate_label)  # (T, 3)

        # Unpuncture soft LLRs (punctured positions receive 0.0 erasure LLR)
        llrs_2d = np.clip(np.asarray(rx_llrs, dtype=np.float64), -40.0, 40.0).reshape(
            n_frames, meta.coded_len_per_frame
        )
        mother_llrs = np.zeros((n_frames, n_steps, 3), dtype=np.float64)
        mother_llrs[:, mask] = llrs_2d

        # Compute correlation metrics with all 8 codewords: (B, T, 8)
        # Maximizing sum(LLR * (+1/-1)) is equivalent to ML decoding!
        branch_metrics = np.einsum("bti,ki->btk", mother_llrs, self.codebook_bpsk)

        # Vectorized forward Viterbi across all B frames
        path_metrics = np.full((n_frames, self.N_STATES), -1e12, dtype=np.float64)
        path_metrics[:, 0] = 0.0
        survivor_prev = np.zeros((n_frames, n_steps, self.N_STATES), dtype=np.int32)
        survivor_bit = np.zeros((n_frames, n_steps, self.N_STATES), dtype=np.uint8)

        p_states = self.prev_states  # (16, 2)
        p_inputs = self.prev_inputs  # (16, 2)
        p_oidx = self.prev_out_idx   # (16, 2)

        for t in range(n_steps):
            bm_t = branch_metrics[:, t, :]  # (B, 8)
            # Candidate metrics for each target state and 2 incoming edges: (B, 16, 2)
            cand = path_metrics[:, p_states] + bm_t[:, p_oidx]
            best_edge = np.argmax(cand, axis=2)  # (B, 16) in {0, 1}
            path_metrics = np.take_along_axis(cand, best_edge[:, :, None], axis=2)[:, :, 0]
            survivor_prev[:, t, :] = p_states[np.arange(self.N_STATES)[None, :], best_edge]
            survivor_bit[:, t, :] = p_inputs[np.arange(self.N_STATES)[None, :], best_edge]

        # Traceback from terminated state 0
        decoded_frames = np.zeros((n_frames, n_steps), dtype=np.uint8)
        cur_state = np.zeros(n_frames, dtype=np.int32)
        b_idx = np.arange(n_frames)
        for t in range(n_steps - 1, -1, -1):
            decoded_frames[:, t] = survivor_bit[b_idx, t, cur_state]
            cur_state = survivor_prev[b_idx, t, cur_state]

        info_bits = decoded_frames[:, : meta.frame_info_len].reshape(-1)
        return info_bits[: meta.n_info_bits]

    def estimate_ber(self, rate_label: str, snr_linear: float) -> float:
        """Estimate coded BER P_b(R_c, SNR) using calibrated finite-block simulation curve."""
        if rate_label == "1":
            return float(q_func(np.sqrt(2.0 * max(snr_linear, 1e-9))))

        if rate_label not in self._ber_cache:
            self._calibrate_rate(rate_label)

        snr_db_grid, log_ber_grid = self._ber_cache[rate_label]
        snr_db = 10.0 * np.log10(max(snr_linear, 1e-9))
        if snr_db <= snr_db_grid[0]:
            return float(np.clip(10.0 ** log_ber_grid[0], 1e-12, 0.5))
        if snr_db >= snr_db_grid[-1]:
            # Extrapolate log-linear slope conservatively at high SNR
            slope = (log_ber_grid[-1] - log_ber_grid[-2]) / max(snr_db_grid[-1] - snr_db_grid[-2], 0.5)
            slope = min(slope, -0.3)
            val = log_ber_grid[-1] + slope * (snr_db - snr_db_grid[-1])
            return float(np.clip(10.0 ** val, 1e-12, 0.5))
        interp_log = float(np.interp(snr_db, snr_db_grid, log_ber_grid))
        return float(np.clip(10.0 ** interp_log, 1e-12, 0.5))

    def _calibrate_rate(self, rate_label: str) -> None:
        """Empirically calibrate BER vs SNR for this exact RCPC encoder/decoder."""
        rng = np.random.default_rng(12345)
        snr_db_grid = np.array([-2.0, 0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5], dtype=np.float64)
        n_bits = 40 * self.frame_info_len
        src = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        meta = self.encode(src, rate_label)
        tx = 1.0 - 2.0 * meta.coded_bits.astype(np.float64)

        log_bers = np.zeros_like(snr_db_grid)
        last_nonzero_idx = -1
        for i, db in enumerate(snr_db_grid):
            snr_lin = 10.0 ** (db / 10.0)
            sigma = 1.0 / np.sqrt(2.0 * snr_lin)
            noise = rng.normal(0.0, sigma, size=len(tx))
            rx = tx + noise
            llrs = 2.0 * rx / (sigma ** 2)
            dec = self.decode(llrs, meta)
            errs = int(np.sum(dec != src))
            if errs > 0:
                log_bers[i] = np.log10(errs / n_bits)
                last_nonzero_idx = i
            else:
                # Waterfall extrapolation when error-free in finite sample
                if last_nonzero_idx >= 1:
                    slope = min(
                        (log_bers[last_nonzero_idx] - log_bers[last_nonzero_idx - 1])
                        / max(snr_db_grid[last_nonzero_idx] - snr_db_grid[last_nonzero_idx - 1], 0.5),
                        -0.8,
                    )
                    log_bers[i] = min(
                        np.log10(0.25 / n_bits),
                        log_bers[i - 1] + slope * (db - snr_db_grid[i - 1]),
                    )
                else:
                    log_bers[i] = (log_bers[i - 1] - 1.2) if i > 0 else -5.0

        for i in range(1, len(log_bers)):
            if log_bers[i] > log_bers[i - 1]:
                log_bers[i] = log_bers[i - 1]
        self._ber_cache[rate_label] = (snr_db_grid, log_bers)


def _gf2_rref_systematic(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert parity-check matrix H (m x n) into systematic form via GF(2) elimination.

    Returns (G_sys, H_perm, perm_cols) where G_sys is (k x n) with G_sys @ H_perm.T == 0 mod 2.
    """
    m, n = H.shape
    A = H.copy().astype(np.uint8) & 1
    col_perm = np.arange(n)

    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break
        # Find pivot in column col..n-1
        found = False
        for r in range(pivot_row, m):
            if A[r, col] == 1:
                if r != pivot_row:
                    A[[pivot_row, r]] = A[[r, pivot_row]]
                found = True
                break
        if not found:
            # Swap with a later column that has a 1 in rows >= pivot_row
            for c2 in range(col + 1, n):
                ones = np.flatnonzero(A[pivot_row:, c2])
                if len(ones) > 0:
                    r = pivot_row + int(ones[0])
                    if r != pivot_row:
                        A[[pivot_row, r]] = A[[r, pivot_row]]
                    A[:, [col, c2]] = A[:, [c2, col]]
                    col_perm[[col, c2]] = col_perm[[c2, col]]
                    found = True
                    break
        if not found:
            continue
        for r in range(m):
            if r != pivot_row and A[r, col] == 1:
                A[r] ^= A[pivot_row]
        pivot_row += 1

    # Remove linearly dependent rows
    rank = pivot_row
    A_rref = A[:rank]  # [I_rank | P]
    k = n - rank
    P = A_rref[:, rank:]  # (rank, k)
    # Generator G_perm = [P.T | I_k] -> shape (k, n), systematic on last k bits
    G_perm = np.concatenate([P.T, np.eye(k, dtype=np.uint8)], axis=1) & 1
    H_perm = H[:, col_perm]
    return G_perm, H_perm, col_perm


def _build_regular_ldpc_h(n: int, rate_target: float, dv: int = 3, seed: int = 42) -> np.ndarray:
    """Construct a structured girth-friendly regular (dv, dc) LDPC parity-check matrix."""
    rng = np.random.default_rng(seed)
    m = max(dv, int(round(n * (1.0 - rate_target))))
    # Ensure exact divisibility for Gallager-style submatrices
    rows_per_block = max(1, m // dv)
    m = rows_per_block * dv
    H = np.zeros((m, n), dtype=np.uint8)

    dc = max(2, int(round(n / rows_per_block)))
    # Block 0: deterministic banded rows
    for r in range(rows_per_block):
        start = (r * dc) % n
        for j in range(dc):
            H[r, (start + j) % n] ^= 1

    # Remaining dv - 1 blocks: random column permutations avoiding 4-cycles where possible
    for b in range(1, dv):
        perm = rng.permutation(n)
        H[b * rows_per_block : (b + 1) * rows_per_block] = H[:rows_per_block, perm]

    # Ensure every column has weight >= 2
    for c in range(n):
        if H[:, c].sum() < 2:
            r = int(rng.integers(0, m))
            H[r, c] = 1
    return H


class LDPCManager:
    """Short-block systematic LDPC codec with Normalized Min-Sum Belief Propagation."""

    def __init__(self, block_n: int = 240, bp_iters: int = 20, alpha: float = 0.8):
        self.block_n = block_n
        self.bp_iters = bp_iters
        self.alpha = alpha
        self._codes: Dict[str, Dict[str, object]] = {}
        self._ber_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def available_rates() -> List[str]:
        return ["1/3", "1/2", "2/3", "4/5", "1"]

    @staticmethod
    def rate_value(rate_label: str) -> float:
        return float(RCPC_PUNCTURE_TABLES[rate_label][0])

    def _get_code(self, rate_label: str) -> Dict[str, object]:
        if rate_label in self._codes:
            return self._codes[rate_label]

        r_val = self.rate_value(rate_label)
        H = _build_regular_ldpc_h(self.block_n, r_val, dv=3, seed=100 + int(round(r_val * 100)))
        G_perm, H_perm, col_perm = _gf2_rref_systematic(H)
        k, n = G_perm.shape
        m = H_perm.shape[0]

        # Precompute Tanner graph edges for vectorized BP
        check_idx, var_idx = np.nonzero(H_perm)
        n_edges = len(check_idx)

        # Group edge indices by check node and by variable node
        check_edges: List[np.ndarray] = [np.flatnonzero(check_idx == c) for c in range(m)]
        var_edges: List[np.ndarray] = [np.flatnonzero(var_idx == v) for v in range(n)]

        code = {
            "G": G_perm,
            "H": H_perm,
            "k": k,
            "n": n,
            "m": m,
            "actual_rate": k / n,
            "check_idx": check_idx,
            "var_idx": var_idx,
            "n_edges": n_edges,
            "check_edges": check_edges,
            "var_edges": var_edges,
        }
        self._codes[rate_label] = code
        return code

    def encode(self, bits: np.ndarray, rate_label: str) -> EncodedFrames:
        bits_u8 = np.asarray(bits, dtype=np.uint8)
        n_info = len(bits_u8)
        if n_info == 0 or rate_label == "1":
            return EncodedFrames(
                coded_bits=bits_u8.copy(),
                n_info_bits=n_info,
                n_frames=1 if n_info > 0 else 0,
                frame_info_len=n_info,
                tail_bits=0,
                rate_label=rate_label,
                rate_value=1.0,
                coded_len_per_frame=n_info,
            )

        code = self._get_code(rate_label)
        k: int = code["k"]  # type: ignore[assignment]
        n: int = code["n"]  # type: ignore[assignment]
        G: np.ndarray = code["G"]  # type: ignore[assignment]

        n_frames = (n_info + k - 1) // k
        padded_len = n_frames * k
        padded = np.concatenate([bits_u8, np.zeros(padded_len - n_info, dtype=np.uint8)]) if padded_len > n_info else bits_u8
        u = padded.reshape(n_frames, k)
        codewords = (u @ G) & 1  # (n_frames, n)
        return EncodedFrames(
            coded_bits=codewords.reshape(-1).astype(np.uint8),
            n_info_bits=n_info,
            n_frames=n_frames,
            frame_info_len=k,
            tail_bits=0,
            rate_label=rate_label,
            rate_value=float(code["actual_rate"]),  # type: ignore[arg-type]
            coded_len_per_frame=n,
        )

    def decode(self, rx_llrs: np.ndarray, meta: EncodedFrames) -> np.ndarray:
        if meta.n_info_bits == 0:
            return np.zeros(0, dtype=np.uint8)
        if meta.rate_label == "1":
            return (rx_llrs[: meta.n_info_bits] < 0.0).astype(np.uint8)

        code = self._get_code(meta.rate_label)
        k: int = code["k"]  # type: ignore[assignment]
        n: int = code["n"]  # type: ignore[assignment]
        m: int = code["m"]  # type: ignore[assignment]
        H: np.ndarray = code["H"]  # type: ignore[assignment]
        check_edges: List[np.ndarray] = code["check_edges"]  # type: ignore[assignment]
        var_edges: List[np.ndarray] = code["var_edges"]      # type: ignore[assignment]
        var_idx: np.ndarray = code["var_idx"]                # type: ignore[assignment]
        n_edges: int = code["n_edges"]                       # type: ignore[assignment]

        n_frames = meta.n_frames
        channel_llrs = np.clip(np.asarray(rx_llrs, dtype=np.float64), -40.0, 40.0).reshape(n_frames, n)

        # Edge messages: v_to_c and c_to_v of shape (n_frames, n_edges)
        v_to_c = channel_llrs[:, var_idx].copy()
        c_to_v = np.zeros((n_frames, n_edges), dtype=np.float64)
        total_llr = channel_llrs.copy()

        for _ in range(self.bp_iters):
            # Check node update (Normalized Min-Sum)
            for c in range(m):
                e_idx = check_edges[c]
                if len(e_idx) == 0:
                    continue
                msgs = v_to_c[:, e_idx]  # (B, dc)
                signs = np.where(msgs >= 0.0, 1.0, -1.0)
                total_sign = np.prod(signs, axis=1, keepdims=True)
                abs_m = np.abs(msgs)

                # Compute first and second minimum magnitudes per frame
                if abs_m.shape[1] >= 2:
                    part_idx = np.argpartition(abs_m, 1, axis=1)
                    min1_idx = part_idx[:, 0]
                    min1 = abs_m[np.arange(n_frames), min1_idx]
                    min2 = abs_m[np.arange(n_frames), part_idx[:, 1]]
                    excl_min = np.broadcast_to(min1[:, None], abs_m.shape).copy()
                    excl_min[np.arange(n_frames), min1_idx] = min2
                else:
                    excl_min = abs_m

                c_to_v[:, e_idx] = self.alpha * (total_sign * signs) * excl_min

            # Variable node update & total LLR
            total_llr = channel_llrs.copy()
            for v in range(n):
                e_idx = var_edges[v]
                if len(e_idx) == 0:
                    continue
                sum_c = np.sum(c_to_v[:, e_idx], axis=1)
                total_llr[:, v] = channel_llrs[:, v] + sum_c
                v_to_c[:, e_idx] = total_llr[:, v : v + 1] - c_to_v[:, e_idx]

            # Early stopping if all syndromes satisfied
            hard = (total_llr < 0.0).astype(np.uint8)
            syndromes = (hard @ H.T) & 1
            if not np.any(syndromes):
                break

        hard = (total_llr < 0.0).astype(np.uint8)
        # Systematic info bits are in the last k columns of G_perm
        u_hat = hard[:, n - k :]
        return u_hat.reshape(-1)[: meta.n_info_bits]

    def estimate_ber(self, rate_label: str, snr_linear: float) -> float:
        """Calibrated BER lookup for short-block LDPC."""
        if rate_label == "1":
            return float(q_func(np.sqrt(2.0 * max(snr_linear, 1e-9))))
        if rate_label not in self._ber_cache:
            rng = np.random.default_rng(54321)
            snr_db_grid = np.array([-2.0, 0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5], dtype=np.float64)
            code = self._get_code(rate_label)
            n_bits = 32 * int(code["k"])  # type: ignore[arg-type]
            src = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
            meta = self.encode(src, rate_label)
            tx = 1.0 - 2.0 * meta.coded_bits.astype(np.float64)
            log_bers = np.zeros_like(snr_db_grid)
            last_nz = -1
            for i, db in enumerate(snr_db_grid):
                snr_lin = 10.0 ** (db / 10.0)
                sigma = 1.0 / np.sqrt(2.0 * snr_lin)
                rx = tx + rng.normal(0.0, sigma, size=len(tx))
                dec = self.decode(2.0 * rx / (sigma ** 2), meta)
                errs = int(np.sum(dec != src))
                if errs > 0:
                    log_bers[i] = np.log10(errs / n_bits)
                    last_nz = i
                else:
                    if last_nz >= 1:
                        slope = min(
                            (log_bers[last_nz] - log_bers[last_nz - 1])
                            / max(snr_db_grid[last_nz] - snr_db_grid[last_nz - 1], 0.5),
                            -0.8,
                        )
                        log_bers[i] = min(
                            np.log10(0.25 / n_bits),
                            log_bers[i - 1] + slope * (db - snr_db_grid[i - 1]),
                        )
                    else:
                        log_bers[i] = (log_bers[i - 1] - 1.2) if i > 0 else -5.0
            for i in range(1, len(log_bers)):
                if log_bers[i] > log_bers[i - 1]:
                    log_bers[i] = log_bers[i - 1]
            self._ber_cache[rate_label] = (snr_db_grid, log_bers)

        snr_db_grid, log_ber_grid = self._ber_cache[rate_label]
        snr_db = 10.0 * np.log10(max(snr_linear, 1e-9))
        if snr_db <= snr_db_grid[0]:
            return float(np.clip(10.0 ** log_ber_grid[0], 1e-12, 0.5))
        if snr_db >= snr_db_grid[-1]:
            slope = min((log_ber_grid[-1] - log_ber_grid[-2]) / max(snr_db_grid[-1] - snr_db_grid[-2], 0.5), -0.3)
            val = log_ber_grid[-1] + slope * (snr_db - snr_db_grid[-1])
            return float(np.clip(10.0 ** val, 1e-12, 0.5))
        return float(np.clip(10.0 ** float(np.interp(snr_db, snr_db_grid, log_ber_grid)), 1e-12, 0.5))

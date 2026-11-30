"""SPIHT (Said & Pearlman, 1996) and Subband-Tiered Packetized SPIHT codecs.

Includes:
1. SPIHTCodec: Exact progressive Set Partitioning in Hierarchical Trees over a
   multi-level 2D-DWT pyramid, supporting rate-exact truncation and demonstrating
   progressive decoder sensitivity to bit errors.
2. PacketizedSPIHTCodec: Error-resilient subband-tiered progressive SPIHT that
   partitions the DWT pyramid into M=6 priority tiers (LL -> coarse LH/HL ->
   fine LH/HL -> HH), enabling independent per-tier rate control {R_{s,i}},
   unequal FEC {R_{c,i}}, and graceful degradation under severe channel noise.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .spectral import SpectralTransformState, forward_spectral_transform, inverse_spectral_transform
from .wavelets import WaveletPyramid, decompose_dwt, effective_levels_for_shape, subband_tiers

# Global cache for spatial orientation tree topology per (H, W, levels)
_TREE_CACHE: Dict[Tuple[int, int, int], Dict[str, object]] = {}


def _build_tree_topology(height: int, width: int, levels: int) -> Dict[str, object]:
    """Build exact Said & Pearlman (1996) spatial orientation tree topology."""
    key = (height, width, levels)
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]

    n_total = height * width
    children: List[Tuple[int, ...]] = [() for _ in range(n_total)]

    def idx(r: int, c: int) -> int:
        return r * width + c

    ll_h = height >> levels
    ll_w = width >> levels

    # LL_L roots: 2x2 blocks where (2i, 2j) is leaf, others point to HL_L, LH_L, HH_L
    # In pywt coeffs_to_array layout:
    #   (0..ll_h, 0..ll_w) = LL_L
    #   (0..ll_h, ll_w..2*ll_w) = HL_L (ad)
    #   (ll_h..2*ll_h, 0..ll_w) = LH_L (da)
    #   (ll_h..2*ll_h, ll_w..2*ll_w) = HH_L (dd)
    ll_nodes: List[int] = []
    root_has_desc: List[int] = []

    for r in range(0, ll_h, 2):
        for c in range(0, ll_w, 2):
            n00 = idx(r, c)
            n01 = idx(r, c + 1)
            n10 = idx(r + 1, c)
            n11 = idx(r + 1, c + 1)
            ll_nodes.extend((n00, n01, n10, n11))

            # (r, c+1) -> 2x2 block in HL_L
            children[n01] = (
                idx(r, ll_w + c),
                idx(r, ll_w + c + 1),
                idx(r + 1, ll_w + c),
                idx(r + 1, ll_w + c + 1),
            )
            # (r+1, c) -> 2x2 block in LH_L
            children[n10] = (
                idx(ll_h + r, c),
                idx(ll_h + r, c + 1),
                idx(ll_h + r + 1, c),
                idx(ll_h + r + 1, c + 1),
            )
            # (r+1, c+1) -> 2x2 block in HH_L
            children[n11] = (
                idx(ll_h + r, ll_w + c),
                idx(ll_h + r, ll_w + c + 1),
                idx(ll_h + r + 1, ll_w + c),
                idx(ll_h + r + 1, ll_w + c + 1),
            )
            root_has_desc.extend((n01, n10, n11))

    # Detail levels l = levels down to 2 -> children at level l-1
    for lvl in range(levels, 1, -1):
        sh = height >> lvl
        sw = width >> lvl
        # Offsets of HL_l, LH_l, HH_l
        for r0, c0 in ((0, sw), (sh, 0), (sh, sw)):
            r0_c = r0 * 2
            c0_c = c0 * 2
            for dr in range(sh):
                for dc in range(sw):
                    p = idx(r0 + dr, c0 + dc)
                    cr = r0_c + 2 * dr
                    cc = c0_c + 2 * dc
                    children[p] = (
                        idx(cr, cc),
                        idx(cr, cc + 1),
                        idx(cr + 1, cc),
                        idx(cr + 1, cc + 1),
                    )

    # Topological bottom-up order for O(N) descendant max computation
    # Nodes sorted by distance from finest level (or simply reverse BFS from LL)
    bfs_order: List[int] = list(ll_nodes)
    q_pos = 0
    while q_pos < len(bfs_order):
        u = bfs_order[q_pos]
        q_pos += 1
        for ch in children[u]:
            bfs_order.append(ch)

    topo = {
        "ll_nodes": ll_nodes,
        "root_has_desc": root_has_desc,
        "children": children,
        "reverse_bfs": bfs_order[::-1],
        "n_total": n_total,
    }
    _TREE_CACHE[key] = topo
    return topo


@dataclass
class SPIHTBitstream:
    """Encoded progressive SPIHT bitstream and metadata."""

    bits: np.ndarray  # 1D uint8 array of {0, 1}
    n_max: int
    levels: int
    wavelet: str
    image_shape: Tuple[int, int]
    pass_boundaries: List[int]  # bit index after each bit-plane


class SPIHTCodec:
    """Exact Said & Pearlman (1996) progressive 2D-DWT SPIHT encoder/decoder."""

    def __init__(self, wavelet: str = "cdf97", levels: int = 5):
        self.wavelet = wavelet
        self.levels = levels

    def encode(
        self,
        image: np.ndarray,
        target_bits: Optional[int] = None,
        pyramid: Optional[WaveletPyramid] = None,
    ) -> SPIHTBitstream:
        """Encode image into a progressive SPIHT bitstream truncated at target_bits."""
        if pyramid is None:
            pyramid = decompose_dwt(image, wavelet=self.wavelet, levels=self.levels)
        mat = pyramid.to_matrix()
        h, w = mat.shape
        topo = _build_tree_topology(h, w, self.levels)
        children: List[Tuple[int, ...]] = topo["children"]  # type: ignore[assignment]
        reverse_bfs: List[int] = topo["reverse_bfs"]  # type: ignore[assignment]
        ll_nodes: List[int] = topo["ll_nodes"]  # type: ignore[assignment]
        root_has_desc: List[int] = topo["root_has_desc"]  # type: ignore[assignment]

        # Quantize coefficients to integer magnitudes + signs
        flat_vals = mat.reshape(-1)
        abs_int = np.abs(flat_vals).astype(np.int64)
        signs = (flat_vals < 0).astype(np.uint8)  # 1 = negative, 0 = non-negative

        max_val = int(np.max(abs_int))
        n_max = int(np.floor(np.log2(max_val))) if max_val > 0 else 0

        # Precompute max descendant (D) and max grand-descendant (L) per node in one O(N) pass
        max_child_tree = np.zeros(h * w, dtype=np.int64)  # max over node + all descendants
        max_desc = np.zeros(h * w, dtype=np.int64)        # max over strict descendants D(i)
        max_grand = np.zeros(h * w, dtype=np.int64)       # max over L(i) = D(i) \ O(i)

        abs_list = abs_int.tolist()
        m_tree = [0] * (h * w)
        m_desc = [0] * (h * w)
        m_grand = [0] * (h * w)
        for u in reverse_bfs:
            ch = children[u]
            if not ch:
                m_tree[u] = abs_list[u]
            else:
                d_max = 0
                g_max = 0
                for c in ch:
                    tc = m_tree[c]
                    if tc > d_max:
                        d_max = tc
                    dc = m_desc[c]
                    if dc > g_max:
                        g_max = dc
                m_desc[u] = d_max
                m_grand[u] = g_max
                m_tree[u] = abs_list[u] if abs_list[u] > d_max else d_max

        # Initialization
        lip: List[int] = list(ll_nodes)
        # LIS entries: (node_idx, type_is_B: bool) -> False='A', True='B'
        lis: List[Tuple[int, bool]] = [(u, False) for u in root_has_desc]
        lsp: List[int] = []

        out_bits: List[int] = []
        pass_boundaries: List[int] = []
        limit = target_bits if target_bits is not None else (h * w * 16)

        signs_list = signs.tolist()
        for n in range(n_max, -1, -1):
            thresh = 1 << n
            lsp_prev_len = len(lsp)

            # 1. Sorting Pass: LIP
            new_lip: List[int] = []
            for p in lip:
                if len(out_bits) >= limit:
                    break
                sig = 1 if abs_list[p] >= thresh else 0
                out_bits.append(sig)
                if sig:
                    if len(out_bits) < limit:
                        out_bits.append(signs_list[p])
                    lsp.append(p)
                else:
                    new_lip.append(p)
            lip = new_lip
            if len(out_bits) >= limit:
                pass_boundaries.append(len(out_bits))
                break

            # 2. Sorting Pass: LIS (dynamic list, newly appended entries are processed in same pass)
            i = 0
            new_lis: List[Tuple[int, bool]] = []
            while i < len(lis):
                if len(out_bits) >= limit:
                    break
                u, is_b = lis[i]
                i += 1
                if not is_b:
                    # Type A: check D(u)
                    sig_d = 1 if m_desc[u] >= thresh else 0
                    out_bits.append(sig_d)
                    if sig_d:
                        for c in children[u]:
                            if len(out_bits) >= limit:
                                break
                            sig_c = 1 if abs_list[c] >= thresh else 0
                            out_bits.append(sig_c)
                            if sig_c:
                                if len(out_bits) < limit:
                                    out_bits.append(signs_list[c])
                                lsp.append(c)
                            else:
                                lip.append(c)
                        # Check if L(u) is non-empty (i.e. children have children)
                        if children[children[u][0]]:
                            lis.append((u, True))
                    else:
                        new_lis.append((u, False))
                else:
                    # Type B: check L(u)
                    sig_l = 1 if m_grand[u] >= thresh else 0
                    out_bits.append(sig_l)
                    if sig_l:
                        for c in children[u]:
                            lis.append((c, False))
                    else:
                        new_lis.append((u, True))
            lis = new_lis
            if len(out_bits) >= limit:
                pass_boundaries.append(len(out_bits))
                break

            # 3. Refinement Pass: previous LSP entries
            for p in lsp[:lsp_prev_len]:
                if len(out_bits) >= limit:
                    break
                out_bits.append((abs_list[p] >> n) & 1)

            pass_boundaries.append(len(out_bits))
            if len(out_bits) >= limit:
                break

        return SPIHTBitstream(
            bits=np.asarray(out_bits[:limit], dtype=np.uint8),
            n_max=n_max,
            levels=self.levels,
            wavelet=self.wavelet,
            image_shape=(h, w),
            pass_boundaries=pass_boundaries,
        )

    def decode(
        self,
        bits: np.ndarray,
        n_max: int,
        image_shape: Tuple[int, int] = (512, 512),
        pyramid_template: Optional[WaveletPyramid] = None,
        clip_bounds: Optional[Tuple[float, float]] = (0.0, 255.0),
    ) -> np.ndarray:
        """Decode progressive SPIHT bitstream into a reconstructed 2D band."""
        h_img, w_img = image_shape
        if pyramid_template is None:
            pyramid_template = decompose_dwt(np.zeros((h_img, w_img)), wavelet=self.wavelet, levels=self.levels)

        h, w = pyramid_template.padded_shape
        topo = _build_tree_topology(h, w, pyramid_template.levels)
        children: List[Tuple[int, ...]] = topo["children"]  # type: ignore[assignment]
        ll_nodes: List[int] = topo["ll_nodes"]  # type: ignore[assignment]
        root_has_desc: List[int] = topo["root_has_desc"]  # type: ignore[assignment]

        bit_list = np.asarray(bits, dtype=np.uint8).tolist()
        total_bits = len(bit_list)
        ptr = 0

        recon_abs = [0.0] * (h * w)
        recon_sgn = [1.0] * (h * w)

        lip: List[int] = list(ll_nodes)
        lis: List[Tuple[int, bool]] = [(u, False) for u in root_has_desc]
        lsp: List[int] = []

        for n in range(n_max, -1, -1):
            if ptr >= total_bits:
                break
            step = float(1 << n)
            half_step = 0.5 * step
            lsp_prev_len = len(lsp)

            # 1. LIP
            new_lip: List[int] = []
            for idx_lip, p in enumerate(lip):
                if ptr >= total_bits:
                    break
                sig = bit_list[ptr]
                ptr += 1
                if sig:
                    if ptr >= total_bits:
                        break
                    sgn_bit = bit_list[ptr]
                    ptr += 1
                    recon_sgn[p] = -1.0 if sgn_bit else 1.0
                    recon_abs[p] = step + half_step
                    lsp.append(p)
                else:
                    new_lip.append(p)
            lip = new_lip
            if ptr >= total_bits:
                break

            # 2. LIS
            i = 0
            new_lis: List[Tuple[int, bool]] = []
            while i < len(lis) and ptr < total_bits:
                u, is_b = lis[i]
                i += 1
                if not is_b:
                    sig_d = bit_list[ptr]
                    ptr += 1
                    if sig_d:
                        for c in children[u]:
                            if ptr >= total_bits:
                                break
                            sig_c = bit_list[ptr]
                            ptr += 1
                            if sig_c:
                                if ptr >= total_bits:
                                    break
                                sgn_bit = bit_list[ptr]
                                ptr += 1
                                recon_sgn[c] = -1.0 if sgn_bit else 1.0
                                recon_abs[c] = step + half_step
                                lsp.append(c)
                            else:
                                lip.append(c)
                        if children[children[u][0]]:
                            lis.append((u, True))
                    else:
                        new_lis.append((u, False))
                else:
                    sig_l = bit_list[ptr]
                    ptr += 1
                    if sig_l:
                        for c in children[u]:
                            lis.append((c, False))
                    else:
                        new_lis.append((u, True))
            lis = new_lis
            if ptr >= total_bits:
                break

            # 3. Refinement Pass
            for p in lsp[:lsp_prev_len]:
                if ptr >= total_bits:
                    break
                bit = bit_list[ptr]
                ptr += 1
                # Update mid-point reconstruction within current interval
                if bit:
                    recon_abs[p] += 0.5 * step
                else:
                    recon_abs[p] -= 0.5 * step

        recon_mat = (np.asarray(recon_abs, dtype=np.float64) * np.asarray(recon_sgn, dtype=np.float64)).reshape(h, w)
        return pyramid_template.reconstruct(recon_mat, clip_bounds=clip_bounds)


@dataclass
class TierSegment:
    """Progressive bitstream for one spectral-spatial priority tier S_i."""

    tier_index: int
    name: str
    subbands: List[str]
    subband_shapes: List[Tuple[int, int]]
    bits: np.ndarray            # Progressive bitstream for this tier
    n_max: int                  # Highest active bitplane in this tier
    n_coeffs: int               # Number of coefficients in this tier
    max_source_bits: int        # Total available progressive bits
    rate_grid_bits: np.ndarray  # Candidate truncation lengths (in bits)
    dist_curve_mse: np.ndarray  # Source MSE D_{s,i}(r) at each rate_grid_bits[j]
    delta_d_curve: np.ndarray   # Loss/corruption impact Delta D_i(r) (MSE added if tier fails)
    band_index: int = 0         # Transformed spectral band index (0 for grayscale)


@dataclass
class PacketizedBitstream:
    """Collection of M independent progressive spectral-spatial segments {S_1, ..., S_M}."""

    segments: List[TierSegment]
    wavelet: str
    levels: int
    image_shape: Tuple[int, int]
    zero_image_mse: float  # Baseline MSE if all segments are lost
    cube_shape: Tuple[int, int, int] = (512, 512, 1)
    spectral_state: Optional[SpectralTransformState] = None
    band_pyramids: Optional[List[WaveletPyramid]] = None


def _encode_tier_quadtree(
    subband_arrays: List[np.ndarray],
    max_bits: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """SPECK-style 2D Quadtree progressive bit-plane coder for a subband tier.

    Initializes LIS with 16x16 (or min-dim) square blocks for each 2D subband in the tier,
    recursively splitting significant blocks down to 1x1 pixels. Achieves SPIHT-grade
    R-D efficiency while keeping every priority tier completely independent.
    """
    abs_arrays = [np.abs(np.round(sb)).astype(np.int64) for sb in subband_arrays]
    sgn_arrays = [(sb < 0).astype(np.uint8) for sb in subband_arrays]
    max_val = max(int(np.max(a)) for a in abs_arrays) if abs_arrays else 0
    if max_val == 0:
        return np.zeros(0, dtype=np.uint8), 0

    n_max = int(np.floor(np.log2(max_val)))
    total_coeffs = sum(a.size for a in abs_arrays)
    limit = max_bits if max_bits is not None else (total_coeffs * (n_max + 2))

        # Precompute block max-abs lookup for power-of-2 square blocks per subband
    block_max: Dict[Tuple[int, int], np.ndarray] = {}
    lis: List[Tuple[int, int, int, int]] = []  # (sb_idx, r, c, sz)

    for sb_i, a in enumerate(abs_arrays):
        h, w = a.shape
        root_sz = 16
        while root_sz > h or root_sz > w or (h % root_sz != 0) or (w % root_sz != 0):
            root_sz //= 2
        cur = a
        pyr_blocks: Dict[int, np.ndarray] = {1: a}
        s = 1
        while s < root_sz:
            s2 = s * 2
            cur = np.maximum(
                np.maximum(cur[0::2, 0::2], cur[0::2, 1::2]),
                np.maximum(cur[1::2, 0::2], cur[1::2, 1::2]),
            )
            pyr_blocks[s2] = cur
            s = s2
        for k_sz, arr_k in pyr_blocks.items():
            block_max[(sb_i, k_sz)] = arr_k

        for r in range(0, h, root_sz):
            for c in range(0, w, root_sz):
                lis.append((sb_i, r, c, root_sz))

    abs_lists = [a.tolist() for a in abs_arrays]
    sgn_lists = [s.tolist() for s in sgn_arrays]
    lsp: List[Tuple[int, int, int]] = []
    out_bits: List[int] = []

    for bp in range(n_max, -1, -1):
        if len(out_bits) >= limit:
            break
        thresh = 1 << bp
        lsp_prev_len = len(lsp)

        # Sorting pass over LIS (dynamic append of quadrant splits)
        i = 0
        new_lis: List[Tuple[int, int, int, int]] = []
        while i < len(lis) and len(out_bits) < limit:
            sb_i, r, c, sz = lis[i]
            i += 1
            if sz == 1:
                val = abs_lists[sb_i][r][c]
                sig = 1 if val >= thresh else 0
                out_bits.append(sig)
                if sig:
                    if len(out_bits) < limit:
                        out_bits.append(sgn_lists[sb_i][r][c])
                    lsp.append((sb_i, r, c))
                else:
                    new_lis.append((sb_i, r, c, 1))
            else:
                bmax = int(block_max[(sb_i, sz)][r // sz, c // sz])
                sig_b = 1 if bmax >= thresh else 0
                out_bits.append(sig_b)
                if sig_b:
                    half = sz // 2
                    lis.append((sb_i, r, c, half))
                    lis.append((sb_i, r, c + half, half))
                    lis.append((sb_i, r + half, c, half))
                    lis.append((sb_i, r + half, c + half, half))
                else:
                    new_lis.append((sb_i, r, c, sz))
        lis = new_lis
        if len(out_bits) >= limit:
            break

        # Refinement pass over previously significant coefficients
        for sb_i, r, c in lsp[:lsp_prev_len]:
            if len(out_bits) >= limit:
                break
            out_bits.append((abs_lists[sb_i][r][c] >> bp) & 1)

    return np.asarray(out_bits[:limit], dtype=np.uint8), n_max


def _decode_tier_quadtree(
    bits: np.ndarray,
    subband_shapes: List[Tuple[int, int]],
    n_max: int,
) -> List[np.ndarray]:
    """Decode a SPECK-style 2D Quadtree progressive bit-plane stream for a tier."""
    recon_abs = [np.zeros(sh, dtype=np.float64) for sh in subband_shapes]
    recon_sgn = [np.ones(sh, dtype=np.float64) for sh in subband_shapes]
    if n_max < 0 or len(bits) == 0:
        return recon_abs

    lis: List[Tuple[int, int, int, int]] = []
    for sb_i, (h, w) in enumerate(subband_shapes):
        root_sz = 16
        while root_sz > h or root_sz > w or (h % root_sz != 0) or (w % root_sz != 0):
            root_sz //= 2
        for r in range(0, h, root_sz):
            for c in range(0, w, root_sz):
                lis.append((sb_i, r, c, root_sz))

    bit_list = np.asarray(bits, dtype=np.uint8).tolist()
    total_bits = len(bit_list)
    ptr = 0
    lsp: List[Tuple[int, int, int]] = []

    for bp in range(n_max, -1, -1):
        if ptr >= total_bits:
            break
        step = float(1 << bp)
        half_step = 0.5 * step
        lsp_prev_len = len(lsp)

        i = 0
        new_lis: List[Tuple[int, int, int, int]] = []
        while i < len(lis) and ptr < total_bits:
            sb_i, r, c, sz = lis[i]
            i += 1
            flag = bit_list[ptr]
            ptr += 1
            if sz == 1:
                if flag:
                    if ptr >= total_bits:
                        break
                    sgn_bit = bit_list[ptr]
                    ptr += 1
                    recon_sgn[sb_i][r, c] = -1.0 if sgn_bit else 1.0
                    recon_abs[sb_i][r, c] = step + half_step
                    lsp.append((sb_i, r, c))
                else:
                    new_lis.append((sb_i, r, c, 1))
            else:
                if flag:
                    half = sz // 2
                    lis.append((sb_i, r, c, half))
                    lis.append((sb_i, r, c + half, half))
                    lis.append((sb_i, r + half, c, half))
                    lis.append((sb_i, r + half, c + half, half))
                else:
                    new_lis.append((sb_i, r, c, sz))
        lis = new_lis
        if ptr >= total_bits:
            break

        for sb_i, r, c in lsp[:lsp_prev_len]:
            if ptr >= total_bits:
                break
            rbit = bit_list[ptr]
            ptr += 1
            if rbit:
                recon_abs[sb_i][r, c] += 0.5 * step
            else:
                recon_abs[sb_i][r, c] -= 0.5 * step

    return [a * s for a, s in zip(recon_abs, recon_sgn)]


class PacketizedSPIHTCodec:
    """Subband-tiered progressive coder aligning directly with Proposal Fig. 1 & Fig. 2.

    Partitions the L-level DWT pyramid into M=6 priority segments {S_1, ..., S_6}:
      S_1: LL_L (Coarse approximation)
      S_2: LH_L, HL_L, LH_{L-1}, HL_{L-1} (Coarse structural edges)
      S_3: LH_{L-2}, HL_{L-2}, HH_L, HH_{L-1} (Mid edges & coarse diagonals)
      S_4: LH_2, HL_2, HH_{L-2} (Fine edges & mid diagonals)
      S_5: LH_1, HL_1, HH_2 (Finest edges & fine diagonals)
      S_6: HH_1 (Finest diagonal detail)

    Each segment has an empirical rate-distortion curve D_{s,i}(R_{s,i}) and
    perceptual error sensitivity Delta D_i(R_{s,i}) used by the Discrete Lagrangian
    optimizer in Eq. (3)-(5).
    """

    def __init__(self, wavelet: str = "cdf97", levels: int = 5, use_crc_containment: bool = True):
        self.wavelet = wavelet
        self.levels = levels
        self.use_crc_containment = use_crc_containment

    def _profile_single_band(
        self,
        band_2d: np.ndarray,
        band_index: int,
        n_bands: int,
        n_rate_points: int,
        max_bpp: float,
        clip_bounds: Optional[Tuple[float, float]],
    ) -> Tuple[List[TierSegment], WaveletPyramid, float]:
        """Encode one 2D spatial/spectral band into priority tiers and measure R-D curves."""
        pyramid = decompose_dwt(band_2d, wavelet=self.wavelet, levels=self.levels)
        mat = pyramid.to_matrix()
        masks = pyramid.subband_masks()
        tiers = subband_tiers(pyramid.levels)
        n_pixels = band_2d.size

        ref_band = pyramid.reconstruct(mat, clip_bounds=clip_bounds)
        zero_mse = float(np.mean((ref_band - pyramid.reconstruct(np.zeros_like(mat), clip_bounds=clip_bounds)) ** 2)) / n_bands

        max_total_source_bits = int(round(max_bpp * n_pixels))
        segments: List[TierSegment] = []

        for tier_idx, (tier_name, sb_names) in enumerate(tiers):
            sb_arrays = [mat[masks[sb]] for sb in sb_names]
            sb_shapes = [(int(a.shape[0]), int(a.shape[1])) for a in sb_arrays]
            n_coeffs = sum(a.size for a in sb_arrays)

            tier_bit_cap = min(max_total_source_bits, max(512, n_coeffs * 12))
            bits, n_max = _encode_tier_quadtree(sb_arrays, max_bits=tier_bit_cap)
            max_bits = len(bits)

            if max_bits == 0:
                rate_grid = np.array([0], dtype=np.int64)
            else:
                min_nonzero = min(max_bits, max(64, n_coeffs // 4))
                if tier_idx == 0:
                    grid = np.unique(np.round(np.linspace(0, max_bits, n_rate_points)).astype(np.int64))
                else:
                    pts = np.concatenate(([0], np.round(np.geomspace(min_nonzero, max_bits, max(4, n_rate_points - 1))).astype(np.int64)))
                    grid = np.unique(pts)
                rate_grid = grid

            dist_curve = np.zeros(len(rate_grid), dtype=np.float64)
            delta_d_curve = np.zeros(len(rate_grid), dtype=np.float64)

            mat_tier_zero = mat.copy()
            for sb in sb_names:
                rs, cs = masks[sb]
                mat_tier_zero[rs, cs] = 0.0
            band_tier_zero = pyramid.reconstruct(mat_tier_zero, clip_bounds=clip_bounds)
            tier_spatial_energy = float(np.mean((ref_band - band_tier_zero) ** 2)) / n_bands

            for g_i, r_bits in enumerate(rate_grid):
                r_int = int(r_bits)
                if r_int == 0:
                    dist_curve[g_i] = tier_spatial_energy
                    delta_d_curve[g_i] = 0.0
                else:
                    rec_sbs = _decode_tier_quadtree(bits[:r_int], sb_shapes, n_max)
                    mat_test = mat.copy()
                    for sb, rec_sb in zip(sb_names, rec_sbs):
                        rs, cs = masks[sb]
                        mat_test[rs, cs] = rec_sb
                    band_test = pyramid.reconstruct(mat_test, clip_bounds=clip_bounds)
                    d_s = float(np.mean((ref_band - band_test) ** 2)) / n_bands
                    dist_curve[g_i] = d_s
                    delta_d_curve[g_i] = max(tier_spatial_energy - d_s, 0.0)

            seg_name = f"B{band_index}_{tier_name}" if n_bands > 1 else tier_name
            segments.append(
                TierSegment(
                    tier_index=tier_idx,
                    name=seg_name,
                    subbands=sb_names,
                    subband_shapes=sb_shapes,
                    bits=bits,
                    n_max=n_max,
                    n_coeffs=n_coeffs,
                    max_source_bits=max_bits,
                    rate_grid_bits=rate_grid,
                    dist_curve_mse=dist_curve,
                    delta_d_curve=delta_d_curve,
                    band_index=band_index,
                )
            )
        return segments, pyramid, zero_mse

    def encode_and_profile(
        self,
        image: np.ndarray,
        n_rate_points: int = 10,
        max_bpp: float = 1.5,
    ) -> Tuple[PacketizedBitstream, WaveletPyramid]:
        """Encode 2D grayscale image into priority tiers (backwards-compatible helper)."""
        segs, pyramid, zero_mse = self._profile_single_band(
            image, band_index=0, n_bands=1, n_rate_points=n_rate_points, max_bpp=max_bpp, clip_bounds=(0.0, 255.0)
        )
        packet_stream = PacketizedBitstream(
            segments=segs,
            wavelet=self.wavelet,
            levels=pyramid.levels,
            image_shape=(int(image.shape[0]), int(image.shape[1])),
            zero_image_mse=zero_mse,
            cube_shape=(int(image.shape[0]), int(image.shape[1]), 1),
            spectral_state=None,
            band_pyramids=[pyramid],
        )
        return packet_stream, pyramid

    def encode_cube_and_profile(
        self,
        cube: np.ndarray,
        spectral_mode: str = "auto",
        n_rate_points: int = 10,
        max_bpp: float = 1.5,
    ) -> PacketizedBitstream:
        """Encode arbitrary (H, W) or (H, W, C) multispectral cube into sorted spectral-spatial tiers."""
        arr = np.asarray(cube, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        h, w, c = arr.shape
        if c == 1:
            ps, _ = self.encode_and_profile(arr[:, :, 0], n_rate_points=n_rate_points, max_bpp=max_bpp)
            return ps

        trans_cube, sp_state = forward_spectral_transform(arr, mode=spectral_mode)
        all_segs: List[TierSegment] = []
        band_pyrs: List[WaveletPyramid] = []
        total_zero_mse = 0.0

        # Use slightly fewer rate points per band when C >= 6 to keep profiling snappy
        eff_rate_pts = max(8, n_rate_points - 2) if c >= 6 else n_rate_points
        for b in range(c):
            b_segs, b_pyr, b_zero = self._profile_single_band(
                trans_cube[:, :, b],
                band_index=b,
                n_bands=c,
                n_rate_points=eff_rate_pts,
                max_bpp=max_bpp,
                clip_bounds=None,
            )
            all_segs.extend(b_segs)
            band_pyrs.append(b_pyr)
            total_zero_mse += b_zero

        # Sort spectral-spatial segments strictly by descending peak MSE importance Delta D
        all_segs.sort(key=lambda s: float(np.max(s.delta_d_curve)) if len(s.delta_d_curve) > 0 else 0.0, reverse=True)
        for new_idx, seg in enumerate(all_segs):
            seg.tier_index = new_idx

        return PacketizedBitstream(
            segments=all_segs,
            wavelet=self.wavelet,
            levels=band_pyrs[0].levels,
            image_shape=(h, w),
            zero_image_mse=total_zero_mse,
            cube_shape=(h, w, c),
            spectral_state=sp_state,
            band_pyramids=band_pyrs,
        )

    @staticmethod
    def compute_crc16(bits: np.ndarray) -> int:
        """Compute 16-bit CRC checksum over packed segment bits for error containment."""
        packed = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="big").tobytes()
        return zlib.crc32(packed) & 0xFFFF

    def decode_segments(
        self,
        received_bits_per_tier: List[np.ndarray],
        segments_meta: List[TierSegment],
        pyramid_template: WaveletPyramid,
        expected_crcs: Optional[List[int]] = None,
        fallback_zero_on_crc_fail: bool = True,
    ) -> Tuple[np.ndarray, List[bool]]:
        """Reconstruct 2D grayscale image from received per-tier bitstreams."""
        masks = pyramid_template.subband_masks()
        mat = np.zeros(pyramid_template.padded_shape, dtype=np.float64)
        crc_ok_flags: List[bool] = []

        for idx, seg in enumerate(segments_meta):
            rx_bits = received_bits_per_tier[idx]
            crc_ok = True
            if expected_crcs is not None and len(rx_bits) > 0:
                rx_crc = self.compute_crc16(rx_bits)
                crc_ok = (rx_crc == expected_crcs[idx])
            crc_ok_flags.append(crc_ok)

            if len(rx_bits) == 0 or (self.use_crc_containment and fallback_zero_on_crc_fail and not crc_ok):
                rec_sbs = [np.zeros(sh, dtype=np.float64) for sh in seg.subband_shapes]
            else:
                rec_sbs = _decode_tier_quadtree(rx_bits, seg.subband_shapes, seg.n_max)

            for sb, rec_sb in zip(seg.subbands, rec_sbs):
                rs, cs = masks[sb]
                mat[rs, cs] = rec_sb

        return pyramid_template.reconstruct(mat, clip_bounds=(0.0, 255.0)), crc_ok_flags

    def decode_cube_segments(
        self,
        received_bits_per_tier: List[np.ndarray],
        packet_stream: PacketizedBitstream,
        expected_crcs: Optional[List[int]] = None,
        rx_spectral_header: Optional[np.ndarray] = None,
        fallback_zero_on_crc_fail: bool = True,
        data_range: float = 255.0,
    ) -> Tuple[np.ndarray, List[bool]]:
        """Reconstruct arbitrary (H, W) or (H, W, C) cube from received spectral-spatial tiers."""
        h, w, c = packet_stream.cube_shape
        pyrs = packet_stream.band_pyramids
        assert pyrs is not None and len(pyrs) == c

        if c == 1:
            return self.decode_segments(
                received_bits_per_tier,
                packet_stream.segments,
                pyrs[0],
                expected_crcs=expected_crcs,
                fallback_zero_on_crc_fail=fallback_zero_on_crc_fail,
            )

        band_mats = [np.zeros(p.padded_shape, dtype=np.float64) for p in pyrs]
        band_masks = [p.subband_masks() for p in pyrs]
        crc_ok_flags: List[bool] = []

        for idx, seg in enumerate(packet_stream.segments):
            rx_bits = received_bits_per_tier[idx]
            crc_ok = True
            if expected_crcs is not None and len(rx_bits) > 0:
                crc_ok = (self.compute_crc16(rx_bits) == expected_crcs[idx])
            crc_ok_flags.append(crc_ok)

            if len(rx_bits) == 0 or (self.use_crc_containment and fallback_zero_on_crc_fail and not crc_ok):
                rec_sbs = [np.zeros(sh, dtype=np.float64) for sh in seg.subband_shapes]
            else:
                rec_sbs = _decode_tier_quadtree(rx_bits, seg.subband_shapes, seg.n_max)

            b_idx = seg.band_index
            masks = band_masks[b_idx]
            mat = band_mats[b_idx]
            for sb, rec_sb in zip(seg.subbands, rec_sbs):
                rs, cs = masks[sb]
                mat[rs, cs] = rec_sb

        trans_rec = np.stack(
            [pyrs[b].reconstruct(band_mats[b], clip_bounds=None) for b in range(c)],
            axis=-1,
        )
        assert packet_stream.spectral_state is not None
        cube_rec = inverse_spectral_transform(
            trans_rec,
            packet_stream.spectral_state,
            rx_header_bits=rx_spectral_header,
            data_range=data_range,
        )
        return cube_rec, crc_ok_flags

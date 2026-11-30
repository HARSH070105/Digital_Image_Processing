"""Baseline transmission schemes (Section VI.C) for Grayscale, RGB, and Multispectral cubes.

Implements:
1. Equal Error Protection (EEP): Monolithic SPIHT + uniform R_c = 1/2 FEC across all subcarriers.
2. Unprotected JPEG (Raw & Header-Safe Scan): Rate-matched JPEG sent uncoded over OFDM subcarriers.
3. Separation Water-filling: Independent SPIHT + uniform R_c = 1/2 + Shannon water-filling power.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile

from .channel import ChannelProfile, HeterogeneousOFDMChannel, water_filling_power
from .fec import RCPCManager
from .io_utils import bits_to_bytes, bytes_to_bits
from .spectral import SpectralTransformState, forward_spectral_transform, inverse_spectral_transform
from .spiht import SPIHTCodec
from .wavelets import WaveletPyramid

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _interleaved_subcarriers(n_bits: int, n_subcarriers: int, rng: np.random.Generator) -> np.ndarray:
    if n_bits <= 0:
        return np.zeros(0, dtype=np.int32)
    base = np.arange(n_bits, dtype=np.int32) % n_subcarriers
    perm = rng.permutation(n_bits)
    out = np.empty(n_bits, dtype=np.int32)
    out[perm] = base
    return out


def encode_jpeg_to_budget(image: np.ndarray, max_bits: int) -> Tuple[bytes, int, np.ndarray]:
    """Compress 2D grayscale or 3-channel RGB image using standard JPEG within max_bits."""
    img_u8 = np.clip(np.round(image), 0, 255).astype(np.uint8)
    pil_im = Image.fromarray(img_u8)
    max_bytes = max(256, max_bits // 8)

    lo, hi = 1, 95
    best_bytes = b""
    best_q = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=mid, optimize=True)
        raw = buf.getvalue()
        if len(raw) <= max_bytes:
            best_bytes = raw
            best_q = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if not best_bytes:
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=1)
        best_bytes = buf.getvalue()[:max_bytes]
        best_q = 1

    bits = bytes_to_bits(best_bytes, len(best_bytes) * 8)
    return best_bytes, best_q, bits


def _find_jpeg_sos_payload_offset(raw: bytes) -> int:
    """Locate start of entropy-coded JPEG scan data right after the SOS (0xFFDA) header."""
    idx = raw.find(b"\xff\xda")
    if idx == -1 or idx + 4 >= len(raw):
        return min(len(raw), 512)
    seg_len = int.from_bytes(raw[idx + 2 : idx + 4], "big")
    return min(len(raw), idx + 2 + seg_len)


def _run_single_jpeg_stream(
    img_2d_or_rgb: np.ndarray,
    channel: HeterogeneousOFDMChannel,
    profile: ChannelProfile,
    budget_bits: int,
    rng: np.random.Generator,
    protect_headers: bool,
) -> Tuple[np.ndarray, int, int, int, bool]:
    raw_bytes, quality, tx_bits = encode_jpeg_to_budget(img_2d_or_rgb, budget_bits)
    n_bits = len(tx_bits)
    sc_ids = np.arange(n_bits, dtype=np.int32) % profile.n_subcarriers
    llrs = channel.transmit_bits(tx_bits, sc_ids, profile, rng)
    rx_bits = (llrs < 0.0).astype(np.uint8)

    if protect_headers:
        sos_byte = _find_jpeg_sos_payload_offset(raw_bytes)
        rx_bits[: sos_byte * 8] = tx_bits[: sos_byte * 8]

    rx_bytes = bits_to_bytes(rx_bits)
    decode_failed = False
    try:
        with Image.open(io.BytesIO(rx_bytes)) as im:
            im.load()
            target_mode = "RGB" if img_2d_or_rgb.ndim == 3 and img_2d_or_rgb.shape[2] == 3 else "L"
            rec = np.asarray(im.convert(target_mode), dtype=np.float64)
            if rec.shape != img_2d_or_rgb.shape:
                raise ValueError("Decoded JPEG shape mismatch")
    except Exception:
        decode_failed = True
        rec = np.full_like(img_2d_or_rgb, 128.0, dtype=np.float64)

    bit_errors = int(np.sum(rx_bits != tx_bits))
    return rec, quality, n_bits, bit_errors, decode_failed


def run_unprotected_jpeg(
    image: np.ndarray,
    channel: HeterogeneousOFDMChannel,
    profile: ChannelProfile,
    total_channel_budget_bits: int,
    rng: np.random.Generator,
    protect_headers: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Baseline 2 (Section VI.C.2): Unprotected JPEG for Grayscale, RGB, or per-band Multispectral."""
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (1, 3)):
        img_in = image[:, :, 0] if (image.ndim == 3 and image.shape[2] == 1) else image
        rec, q, n_bits, errs, failed = _run_single_jpeg_stream(
            img_in, channel, profile, total_channel_budget_bits, rng, protect_headers
        )
        if image.ndim == 3 and image.shape[2] == 1:
            rec = rec[:, :, None]
        return rec, {
            "jpeg_quality": q,
            "source_bits": n_bits,
            "channel_bits": n_bits,
            "raw_bit_errors": errs,
            "decode_failed": failed,
        }

    # Multispectral (C >= 4): encode each spectral band independently via JPEG within total budget
    c = image.shape[2]
    per_band_budget = max(2048, total_channel_budget_bits // c)
    rec_bands = []
    tot_bits = 0
    tot_errs = 0
    any_failed = False
    quals = []
    for b in range(c):
        rb, q, nb, eb, fb = _run_single_jpeg_stream(
            image[:, :, b], channel, profile, per_band_budget, rng, protect_headers
        )
        rec_bands.append(rb)
        tot_bits += nb
        tot_errs += eb
        any_failed = any_failed or fb
        quals.append(q)
    rec_cube = np.stack(rec_bands, axis=-1)
    return rec_cube, {
        "jpeg_quality": float(np.mean(quals)),
        "source_bits": tot_bits,
        "channel_bits": tot_bits,
        "raw_bit_errors": tot_errs,
        "decode_failed": any_failed,
    }


def run_monolithic_spiht_baseline(
    image: np.ndarray,
    spiht_codec: SPIHTCodec,
    rcpc: RCPCManager,
    channel: HeterogeneousOFDMChannel,
    profile: ChannelProfile,
    total_channel_budget_bits: int,
    rng: np.random.Generator,
    fec_rate: str = "1/2",
    use_water_filling: bool = False,
    pyramid_cache: Optional[WaveletPyramid] = None,
    spiht_bitstream_cache: Optional[Tuple[np.ndarray, int]] = None,
    band_pyramids_cache: Optional[List[WaveletPyramid]] = None,
    band_bitstreams_cache: Optional[List[Tuple[np.ndarray, int]]] = None,
    spectral_state: Optional[SpectralTransformState] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Baseline 1 (EEP, Rc=1/2) & Baseline 3 (Separation Water-filling) for any (H, W) or (H, W, C)."""
    r_val = rcpc.rate_value(fec_rate)
    overhead_factor = (rcpc.frame_info_len + rcpc.MEMORY) / rcpc.frame_info_len
    max_source_bits = max(256, int(np.floor((total_channel_budget_bits * r_val) / overhead_factor)))

    # 2D grayscale path
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        img2d = image[:, :, 0] if image.ndim == 3 else image
        if spiht_bitstream_cache is not None:
            full_bits, n_max = spiht_bitstream_cache
            src_bits = full_bits[:max_source_bits]
        else:
            bs = spiht_codec.encode(img2d, target_bits=max_source_bits, pyramid=pyramid_cache)
            src_bits = bs.bits
            n_max = bs.n_max

        enc = rcpc.encode(src_bits, fec_rate)
        coded_bits = enc.coded_bits

        power_weights: Optional[np.ndarray] = None
        if use_water_filling:
            avg_snr_lin = 10.0 ** (profile.avg_snr_db / 10.0)
            power_weights = water_filling_power(profile.channel_gains_sq, avg_snr_lin)
            active_sc = np.flatnonzero(power_weights > 1e-6)
            if len(active_sc) == 0:
                active_sc = np.array([int(np.argmax(profile.channel_gains_sq))], dtype=np.int32)
            base_sc = active_sc[np.arange(len(coded_bits)) % len(active_sc)]
            perm = rng.permutation(len(coded_bits))
            sc_ids = np.empty(len(coded_bits), dtype=np.int32)
            sc_ids[perm] = base_sc
        else:
            sc_ids = _interleaved_subcarriers(len(coded_bits), profile.n_subcarriers, rng)

        llrs = channel.transmit_bits(coded_bits, sc_ids, profile, rng, power_weights=power_weights)
        rx_bits = rcpc.decode(llrs, enc)
        bit_errors = int(np.sum(rx_bits != src_bits))

        rec = spiht_codec.decode(
            rx_bits,
            n_max=n_max,
            image_shape=(int(img2d.shape[0]), int(img2d.shape[1])),
            pyramid_template=pyramid_cache,
        )
        if image.ndim == 3:
            rec = rec[:, :, None]
        return rec, {
            "fec_rate": fec_rate,
            "source_bits": len(src_bits),
            "channel_bits": len(coded_bits),
            "decoded_bit_errors": bit_errors,
            "water_filling_active_subcarriers": int(np.sum(power_weights > 1e-6)) if power_weights is not None else profile.n_subcarriers,
        }

    # Multi-band (H, W, C) path
    h, w, c = image.shape
    if band_bitstreams_cache is None or band_pyramids_cache is None or spectral_state is None:
        trans_cube, spectral_state = forward_spectral_transform(image, mode="independent")
        band_pyramids_cache = [
            spiht_codec.encode(trans_cube[:, :, b], target_bits=16).levels  # dummy unused
            for b in range(0)
        ]
        # Build cleanly
        from .wavelets import decompose_dwt
        band_pyramids_cache = [decompose_dwt(trans_cube[:, :, b], wavelet=spiht_codec.wavelet, levels=spiht_codec.levels) for b in range(c)]
        band_bitstreams_cache = []
        for b in range(c):
            bs_b = spiht_codec.encode(trans_cube[:, :, b], target_bits=max_source_bits // c, pyramid=band_pyramids_cache[b])
            band_bitstreams_cache.append((bs_b.bits, bs_b.n_max))

    # Allocate source bits across bands proportional to spectral variance (for KLT/YCbCr) or equal (independent)
    vars_ = np.maximum(spectral_state.eig_vals, 1e-6)
    if spectral_state.mode == "independent":
        weights = np.ones(c, dtype=np.float64) / c
    else:
        weights = np.sqrt(vars_) / np.sum(np.sqrt(vars_))

    # Account for KLT spectral header if present (transmitted at Rc=1/3 on best subcarrier)
    hdr_bits = spectral_state.header_bits
    rx_hdr_bits: Optional[np.ndarray] = None
    tot_channel_bits = 0
    tot_source_bits = 0
    tot_bit_errors = 0

    power_weights: Optional[np.ndarray] = None
    if use_water_filling:
        avg_snr_lin = 10.0 ** (profile.avg_snr_db / 10.0)
        power_weights = water_filling_power(profile.channel_gains_sq, avg_snr_lin)
        active_sc = np.flatnonzero(power_weights > 1e-6)
        if len(active_sc) == 0:
            active_sc = np.array([int(np.argmax(profile.channel_gains_sq))], dtype=np.int32)
    else:
        active_sc = np.arange(profile.n_subcarriers, dtype=np.int32)

    if len(hdr_bits) > 0:
        enc_hdr = rcpc.encode(hdr_bits, "1/3")
        sc_hdr = np.full(len(enc_hdr.coded_bits), profile.sorted_indices[0], dtype=np.int32)
        llrs_hdr = channel.transmit_bits(enc_hdr.coded_bits, sc_hdr, profile, rng)
        rx_hdr_bits = rcpc.decode(llrs_hdr, enc_hdr)
        tot_channel_bits += len(enc_hdr.coded_bits)

    rem_ch_budget = max(512, total_channel_budget_bits - tot_channel_bits)
    eff_src_budget = max(256, int(np.floor((rem_ch_budget * r_val) / overhead_factor)))

    rec_bands: List[np.ndarray] = []
    for b in range(c):
        b_src_target = max(64, int(round(eff_src_budget * weights[b])))
        full_b, n_max_b = band_bitstreams_cache[b]
        src_b = full_b[:b_src_target]
        enc_b = rcpc.encode(src_b, fec_rate)
        c_bits = enc_b.coded_bits

        base_sc = active_sc[np.arange(len(c_bits)) % len(active_sc)]
        perm = rng.permutation(len(c_bits))
        sc_ids = np.empty(len(c_bits), dtype=np.int32)
        sc_ids[perm] = base_sc

        llrs_b = channel.transmit_bits(c_bits, sc_ids, profile, rng, power_weights=power_weights)
        rx_b = rcpc.decode(llrs_b, enc_b)
        tot_bit_errors += int(np.sum(rx_b != src_b))
        tot_source_bits += len(src_b)
        tot_channel_bits += len(c_bits)

        rec_b = spiht_codec.decode(
            rx_b,
            n_max=n_max_b,
            image_shape=(h, w),
            pyramid_template=band_pyramids_cache[b],
            clip_bounds=None,
        )
        rec_bands.append(rec_b)

    trans_rec = np.stack(rec_bands, axis=-1)
    rec_cube = inverse_spectral_transform(trans_rec, spectral_state, rx_header_bits=rx_hdr_bits, data_range=255.0)
    return rec_cube, {
        "fec_rate": fec_rate,
        "source_bits": tot_source_bits,
        "channel_bits": tot_channel_bits,
        "decoded_bit_errors": tot_bit_errors,
        "water_filling_active_subcarriers": int(np.sum(power_weights > 1e-6)) if power_weights is not None else profile.n_subcarriers,
    }


def run_uncompressed_pcm_baseline(
    image: np.ndarray,
    rcpc: RCPCManager,
    channel: HeterogeneousOFDMChannel,
    profile: ChannelProfile,
    total_channel_budget_bits: int,
    rng: np.random.Generator,
    fec_rate: str = "1/2",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Uncompressed Spatial PCM + FEC baseline: no transform/entropy compression.

    Demonstrates why data compression before FEC is indispensable: to respect the same
    channel bit budget ``total_channel_budget_bits`` after RCPC parity overhead, raw pixels
    must be spatially decimated and coarsely quantized without DWT/SPIHT or KLT.
    """
    arr = np.asarray(image, dtype=np.float64)
    was_2d = (arr.ndim == 2)
    if was_2d:
        arr = arr[:, :, None]
    h, w, c = arr.shape

    r_val = rcpc.rate_value(fec_rate)
    overhead_factor = (rcpc.frame_info_len + rcpc.MEMORY) / rcpc.frame_info_len
    max_source_bits = max(128, int(np.floor((total_channel_budget_bits * r_val) / overhead_factor)))

    best_cfg = (max(1, h // 16), max(1, w // 16), 2)
    best_mse = float("inf")
    band0_u8 = np.clip(np.round(arr[:, :, 0]), 0, 255).astype(np.uint8)
    band0_ref = arr[:, :, 0]
    for stride in range(1, 33):
        hs = max(1, int(np.ceil(h / stride)))
        ws = max(1, int(np.ceil(w / stride)))
        for bpp_pcm in (8, 6, 4, 3, 2):
            if hs * ws * c * bpp_pcm <= max_source_bits:
                levels_q = (1 << bpp_pcm) - 1
                small_t = np.asarray(
                    Image.fromarray(band0_u8).resize((ws, hs), resample=Image.Resampling.BILINEAR),
                    dtype=np.float64,
                )
                q_t = np.clip(np.round((small_t / 255.0) * levels_q), 0, levels_q)
                rec_t = np.asarray(
                    Image.fromarray(np.clip((q_t / levels_q) * 255.0, 0, 255).astype(np.uint8)).resize(
                        (w, h), resample=Image.Resampling.BILINEAR
                    ),
                    dtype=np.float64,
                )
                mse_t = float(np.mean((band0_ref - rec_t) ** 2))
                if mse_t < best_mse:
                    best_mse = mse_t
                    best_cfg = (hs, ws, bpp_pcm)

    hs, ws, bpp_pcm = best_cfg
    rec_bands: List[np.ndarray] = []
    tx_bit_chunks: List[np.ndarray] = []
    levels_q = (1 << bpp_pcm) - 1
    for b in range(c):
        band_u8 = np.clip(np.round(arr[:, :, b]), 0, 255).astype(np.uint8)
        small = np.asarray(
            Image.fromarray(band_u8).resize((ws, hs), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        q_idx = np.clip(np.round((small / 255.0) * levels_q), 0, levels_q).astype(np.int32)
        for shift in range(bpp_pcm - 1, -1, -1):
            tx_bit_chunks.append(((q_idx.ravel() >> shift) & 1).astype(np.uint8))

    src_bits = np.concatenate(tx_bit_chunks) if tx_bit_chunks else np.zeros(8, dtype=np.uint8)
    enc = rcpc.encode(src_bits, fec_rate)
    sc_ids = _interleaved_subcarriers(len(enc.coded_bits), profile.n_subcarriers, rng)
    llrs = channel.transmit_bits(enc.coded_bits, sc_ids, profile, rng)
    rx_bits = rcpc.decode(llrs, enc)
    bit_errors = int(np.sum(rx_bits != src_bits))

    n_pix_small = hs * ws
    offset = 0
    for b in range(c):
        q_rec = np.zeros(n_pix_small, dtype=np.float64)
        for shift in range(bpp_pcm - 1, -1, -1):
            plane = rx_bits[offset : offset + n_pix_small].astype(np.float64)
            q_rec += plane * (1 << shift)
            offset += n_pix_small
        small_rec = np.clip((q_rec / max(levels_q, 1)) * 255.0, 0, 255).reshape(hs, ws).astype(np.uint8)
        full_rec = np.asarray(
            Image.fromarray(small_rec).resize((w, h), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        rec_bands.append(full_rec)

    rec_cube = np.stack(rec_bands, axis=-1)
    if was_2d:
        rec_cube = rec_cube[:, :, 0]
    return rec_cube, {
        "fec_rate": fec_rate,
        "pcm_grid": f"{hs}x{ws}x{c}@{bpp_pcm}bit",
        "source_bits": int(len(src_bits)),
        "channel_bits": int(len(enc.coded_bits)),
        "decoded_bit_errors": bit_errors,
    }


def run_coded_jpeg_rcpc(
    image: np.ndarray,
    rcpc: RCPCManager,
    channel: HeterogeneousOFDMChannel,
    profile: ChannelProfile,
    total_channel_budget_bits: int,
    rng: np.random.Generator,
    fec_rate: str = "1/2",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Standard DCT-JPEG protected uniformly with R_c = 1/2 RCPC FEC (equal protection)."""
    arr = np.asarray(image, dtype=np.float64)
    r_val = rcpc.rate_value(fec_rate)
    overhead_factor = (rcpc.frame_info_len + rcpc.MEMORY) / rcpc.frame_info_len
    max_source_bits = max(2048, int(np.floor((total_channel_budget_bits * r_val) / overhead_factor)))

    def _run_one(img_in: np.ndarray, src_budget: int) -> Tuple[np.ndarray, int, int, int, int, bool]:
        _, quality, tx_bits = encode_jpeg_to_budget(img_in, src_budget)
        enc = rcpc.encode(tx_bits, fec_rate)
        sc_ids = _interleaved_subcarriers(len(enc.coded_bits), profile.n_subcarriers, rng)
        llrs = channel.transmit_bits(enc.coded_bits, sc_ids, profile, rng)
        rx_bits = rcpc.decode(llrs, enc)
        rx_bytes = bits_to_bytes(rx_bits)
        failed = False
        try:
            with Image.open(io.BytesIO(rx_bytes)) as im:
                im.load()
                mode = "RGB" if img_in.ndim == 3 and img_in.shape[2] == 3 else "L"
                rec = np.asarray(im.convert(mode), dtype=np.float64)
                if rec.shape != img_in.shape:
                    raise ValueError("Shape mismatch")
        except Exception:
            failed = True
            rec = np.full_like(img_in, 128.0, dtype=np.float64)
        return rec, quality, len(tx_bits), len(enc.coded_bits), int(np.sum(rx_bits != tx_bits)), failed

    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (1, 3)):
        img_in = arr[:, :, 0] if (arr.ndim == 3 and arr.shape[2] == 1) else arr
        rec, q, sb, cb, err, failed = _run_one(img_in, max_source_bits)
        if arr.ndim == 3 and arr.shape[2] == 1:
            rec = rec[:, :, None]
        return rec, {
            "fec_rate": fec_rate,
            "jpeg_quality": q,
            "source_bits": sb,
            "channel_bits": cb,
            "decoded_bit_errors": err,
            "decode_failed": failed,
        }

    c = arr.shape[2]
    per_band_src = max(2048, max_source_bits // c)
    rec_bands: List[np.ndarray] = []
    tot_sb, tot_cb, tot_err, quals, any_fail = 0, 0, 0, [], False
    for b in range(c):
        rb, q, sb, cb, err, failed = _run_one(arr[:, :, b], per_band_src)
        rec_bands.append(rb)
        tot_sb += sb
        tot_cb += cb
        tot_err += err
        any_fail = any_fail or failed
        quals.append(q)
    return np.stack(rec_bands, axis=-1), {
        "fec_rate": fec_rate,
        "jpeg_quality": float(np.mean(quals)),
        "source_bits": tot_sb,
        "channel_bits": tot_cb,
        "decoded_bit_errors": tot_err,
        "decode_failed": any_fail,
    }

"""End-to-end spectrum-agnostic JSCC-UEP transceiver and evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .baselines import (
    run_coded_jpeg_rcpc,
    run_monolithic_spiht_baseline,
    run_uncompressed_pcm_baseline,
    run_unprotected_jpeg,
)
from .channel import ChannelProfile, HeterogeneousOFDMChannel
from .fec import LDPCManager, RCPCManager
from .metrics import compute_image_metrics
from .rd_optimizer import AllocationSolution, DiscreteLagrangianOptimizer
from .spectral import forward_spectral_transform
from .spiht import PacketizedBitstream, PacketizedSPIHTCodec, SPIHTCodec
from .wavelets import decompose_dwt


@dataclass
class EndToEndResult:
    """Complete result from one simulated transmission trial (Grayscale, RGB, or Multispectral)."""

    method: str
    image_name: str
    wavelet: str
    spectral_mode: str
    n_bands: int
    channel_case: str
    avg_snr_db: float
    target_bpp: float
    actual_channel_bpp: float
    source_bpp: float
    metrics: Dict[str, float]
    reconstructed: np.ndarray
    allocation: Optional[AllocationSolution] = None
    extra_info: Optional[Dict[str, Any]] = None


class JSCCTransceiver:
    """Unified spectrum-agnostic simulator for Grayscale (C=1), RGB (C=3), and Multispectral (C>=4)."""

    SUPPORTED_METHODS = (
        "jscc_uep_rcpc",
        "jscc_uep_ldpc",
        "ablation_fec_only",
        "ablation_map_only",
        "eep_tiered_spiht",
        "eep_monolithic_spiht",
        "separation_waterfilling",
        "unprotected_jpeg",
        "unprotected_jpeg_scan",
        "coded_jpeg_rcpc",
        "raw_pcm_rcpc",
    )

    def __init__(
        self,
        wavelet: str = "cdf97",
        levels: int = 5,
        n_subcarriers: int = 64,
        frame_info_len: int = 252,
        ldpc_block_n: int = 240,
    ):
        self.wavelet = wavelet
        self.levels = levels
        self.channel = HeterogeneousOFDMChannel(n_subcarriers=n_subcarriers)
        self.packet_codec = PacketizedSPIHTCodec(wavelet=wavelet, levels=levels, use_crc_containment=True)
        self.mono_codec = SPIHTCodec(wavelet=wavelet, levels=levels)
        self.rcpc = RCPCManager(frame_info_len=frame_info_len)
        self.ldpc = LDPCManager(block_n=ldpc_block_n)

        self.rcpc_optimizer = DiscreteLagrangianOptimizer(
            fec_rates=RCPCManager.available_rates(),
            rate_value_fn=RCPCManager.rate_value,
            ber_estimator_fn=self.rcpc.estimate_ber,
            frame_info_len=self.rcpc.frame_info_len,
            fec_tail_bits=self.rcpc.MEMORY,
        )
        self.ldpc_optimizer = DiscreteLagrangianOptimizer(
            fec_rates=LDPCManager.available_rates(),
            rate_value_fn=LDPCManager.rate_value,
            ber_estimator_fn=self.ldpc.estimate_ber,
            frame_info_len=120,
            fec_tail_bits=0,
        )

    def prepare_image_artifacts(
        self,
        image: np.ndarray,
        max_bpp: float = 1.5,
        spectral_mode: str = "auto",
    ) -> Dict[str, Any]:
        """Precompute spectral transform, DWT pyramids, tiered R-D profiles, and monolithic SPIHT."""
        arr = np.asarray(image, dtype=np.float64)
        packet_stream = self.packet_codec.encode_cube_and_profile(
            arr, spectral_mode=spectral_mode, n_rate_points=14, max_bpp=max_bpp
        )

        if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
            img2d = arr[:, :, 0] if arr.ndim == 3 else arr
            pyr = packet_stream.band_pyramids[0]  # type: ignore[index]
            max_mono_bits = int(round(max_bpp * img2d.size))
            mono_bs = self.mono_codec.encode(img2d, target_bits=max_mono_bits, pyramid=pyr)
            return {
                "packet_stream": packet_stream,
                "pyramid": pyr,
                "mono_bits": mono_bs.bits,
                "mono_n_max": mono_bs.n_max,
                "spectral_mode": "independent",
            }

        # Multi-band (H, W, C): precompute independent & KLT monolithic SPIHT prefixes
        h, w, c = arr.shape
        per_band_bits = int(round(max_bpp * h * w))
        indep_cube, indep_state = forward_spectral_transform(arr, mode="independent")
        indep_pyrs = [decompose_dwt(indep_cube[:, :, b], wavelet=self.wavelet, levels=self.levels) for b in range(c)]
        indep_mono = []
        for b in range(c):
            bs_b = self.mono_codec.encode(indep_cube[:, :, b], target_bits=per_band_bits, pyramid=indep_pyrs[b])
            indep_mono.append((bs_b.bits, bs_b.n_max))

        return {
            "packet_stream": packet_stream,
            "pyramid": packet_stream.band_pyramids[0],  # type: ignore[index]
            "indep_state": indep_state,
            "indep_pyrs": indep_pyrs,
            "indep_mono": indep_mono,
            "spectral_mode": packet_stream.spectral_state.mode if packet_stream.spectral_state else spectral_mode,
        }

    def _run_tiered_pipeline(
        self,
        method: str,
        image: np.ndarray,
        image_name: str,
        profile: ChannelProfile,
        target_bpp: float,
        rng: np.random.Generator,
        artifacts: Dict[str, Any],
    ) -> EndToEndResult:
        packet_stream: PacketizedBitstream = artifacts["packet_stream"]
        h, w, c = packet_stream.cube_shape
        n_samples = h * w * c
        budget_bits = int(round(target_bpp * n_samples))

        use_ldpc = (method == "jscc_uep_ldpc")
        fec_mgr = self.ldpc if use_ldpc else self.rcpc
        opt = self.ldpc_optimizer if use_ldpc else self.rcpc_optimizer

        if method in ("jscc_uep_rcpc", "jscc_uep_ldpc"):
            priority_mapping = True
            fixed_fec = None
        elif method == "ablation_fec_only":
            priority_mapping = False
            fixed_fec = None
        elif method == "ablation_map_only":
            priority_mapping = True
            fixed_fec = "1/2"
        elif method == "eep_tiered_spiht":
            priority_mapping = False
            fixed_fec = "1/2"
        else:
            raise ValueError(f"Unsupported tiered method: {method}")

        # Transmit spectral KLT header if present (at strongest rate Rc=1/3 on cleanest subcarrier)
        hdr_channel_bits = 0
        rx_spectral_header: Optional[np.ndarray] = None
        if packet_stream.spectral_state is not None and len(packet_stream.spectral_state.header_bits) > 0:
            hdr_bits = packet_stream.spectral_state.header_bits
            enc_hdr = self.rcpc.encode(hdr_bits, "1/3")
            sc_hdr = np.full(len(enc_hdr.coded_bits), profile.sorted_indices[0], dtype=np.int32)
            llrs_hdr = self.channel.transmit_bits(enc_hdr.coded_bits, sc_hdr, profile, rng)
            rx_spectral_header = self.rcpc.decode(llrs_hdr, enc_hdr)
            hdr_channel_bits = len(enc_hdr.coded_bits)

        rem_budget = max(512, budget_bits - hdr_channel_bits)
        alloc = opt.optimize(
            packet_stream=packet_stream,
            channel_profile=profile,
            total_channel_budget_bits=rem_budget,
            priority_mapping=priority_mapping,
            fixed_fec_rate=fixed_fec,
        )

        rx_bits_per_tier: List[np.ndarray] = []
        tx_crcs: List[int] = []
        total_decoded_bit_errors = 0
        total_tx_source_bits = 0
        total_tx_channel_bits = hdr_channel_bits

        for tier_alloc, seg in zip(alloc.tier_allocations, packet_stream.segments):
            r_s = tier_alloc.source_bits
            if r_s <= 0:
                rx_bits_per_tier.append(np.zeros(0, dtype=np.uint8))
                tx_crcs.append(0)
                continue

            src_bits = seg.bits[:r_s]
            tx_crcs.append(self.packet_codec.compute_crc16(src_bits))
            enc = fec_mgr.encode(src_bits, tier_alloc.fec_rate_label)
            c_bits = enc.coded_bits

            sc_pool = tier_alloc.subcarriers
            base_sc = sc_pool[np.arange(len(c_bits)) % len(sc_pool)]
            perm = rng.permutation(len(c_bits))
            sc_ids = np.empty(len(c_bits), dtype=np.int32)
            sc_ids[perm] = base_sc

            llrs = self.channel.transmit_bits(c_bits, sc_ids, profile, rng)
            rx_src = fec_mgr.decode(llrs, enc)
            total_decoded_bit_errors += int(np.sum(rx_src != src_bits))
            total_tx_source_bits += len(src_bits)
            total_tx_channel_bits += len(c_bits)
            rx_bits_per_tier.append(rx_src)

        rec_img, crc_ok_flags = self.packet_codec.decode_cube_segments(
            rx_bits_per_tier,
            packet_stream,
            expected_crcs=tx_crcs,
            rx_spectral_header=rx_spectral_header,
            fallback_zero_on_crc_fail=True,
        )
        ref_cmp = image[:, :, 0] if (image.ndim == 3 and c == 1 and rec_img.ndim == 2) else image
        if rec_img.ndim == 2 and ref_cmp.ndim == 3 and ref_cmp.shape[2] == 1:
            rec_img = rec_img[:, :, None]
        metrics = compute_image_metrics(ref_cmp, rec_img)
        sp_mode = packet_stream.spectral_state.mode if packet_stream.spectral_state else "independent"

        return EndToEndResult(
            method=method,
            image_name=image_name,
            wavelet=self.wavelet,
            spectral_mode=sp_mode,
            n_bands=c,
            channel_case=profile.case_name,
            avg_snr_db=profile.avg_snr_db,
            target_bpp=target_bpp,
            actual_channel_bpp=total_tx_channel_bits / n_samples,
            source_bpp=total_tx_source_bits / n_samples,
            metrics=metrics,
            reconstructed=rec_img,
            allocation=alloc,
            extra_info={
                "decoded_bit_errors": total_decoded_bit_errors,
                "crc_ok_flags": crc_ok_flags,
                "spectral_header_channel_bits": hdr_channel_bits,
                "fec_rates": [a.fec_rate_label for a in alloc.tier_allocations],
                "tier_source_bits": [a.source_bits for a in alloc.tier_allocations],
                "tier_channel_bits": [a.channel_bits for a in alloc.tier_allocations],
                "tier_eff_snr_db": [round(a.effective_snr_db, 2) for a in alloc.tier_allocations],
            },
        )

    def evaluate_once(
        self,
        method: str,
        image: np.ndarray,
        image_name: str,
        profile: ChannelProfile,
        target_bpp: float = 0.5,
        seed: int = 0,
        artifacts: Optional[Dict[str, Any]] = None,
        spectral_mode: str = "auto",
    ) -> EndToEndResult:
        """Run one end-to-end transmission simulation for Grayscale, RGB, or Multispectral cubes."""
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unknown method '{method}'. Expected one of {self.SUPPORTED_METHODS}")

        if artifacts is None and method not in (
            "unprotected_jpeg",
            "unprotected_jpeg_scan",
            "coded_jpeg_rcpc",
            "raw_pcm_rcpc",
        ):
            artifacts = self.prepare_image_artifacts(image, max_bpp=max(1.5, target_bpp * 2.0), spectral_mode=spectral_mode)

        rng = np.random.default_rng(seed)
        n_samples = image.size
        c = 1 if image.ndim == 2 else image.shape[2]
        budget_bits = int(round(target_bpp * n_samples))

        if method in (
            "jscc_uep_rcpc",
            "jscc_uep_ldpc",
            "ablation_fec_only",
            "ablation_map_only",
            "eep_tiered_spiht",
        ):
            return self._run_tiered_pipeline(
                method, image, image_name, profile, target_bpp, rng, artifacts  # type: ignore[arg-type]
            )

        if method in ("eep_monolithic_spiht", "separation_waterfilling"):
            use_wf = (method == "separation_waterfilling")
            if c == 1:
                rec, meta = run_monolithic_spiht_baseline(
                    image=image,
                    spiht_codec=self.mono_codec,
                    rcpc=self.rcpc,
                    channel=self.channel,
                    profile=profile,
                    total_channel_budget_bits=budget_bits,
                    rng=rng,
                    fec_rate="1/2",
                    use_water_filling=use_wf,
                    pyramid_cache=artifacts["pyramid"],  # type: ignore[index]
                    spiht_bitstream_cache=(artifacts["mono_bits"], artifacts["mono_n_max"]),  # type: ignore[index]
                )
            else:
                rec, meta = run_monolithic_spiht_baseline(
                    image=image,
                    spiht_codec=self.mono_codec,
                    rcpc=self.rcpc,
                    channel=self.channel,
                    profile=profile,
                    total_channel_budget_bits=budget_bits,
                    rng=rng,
                    fec_rate="1/2",
                    use_water_filling=use_wf,
                    band_pyramids_cache=artifacts["indep_pyrs"],  # type: ignore[index]
                    band_bitstreams_cache=artifacts["indep_mono"],  # type: ignore[index]
                    spectral_state=artifacts["indep_state"],  # type: ignore[index]
                )
            metrics = compute_image_metrics(image, rec)
            return EndToEndResult(
                method=method,
                image_name=image_name,
                wavelet=self.wavelet,
                spectral_mode="independent",
                n_bands=c,
                channel_case=profile.case_name,
                avg_snr_db=profile.avg_snr_db,
                target_bpp=target_bpp,
                actual_channel_bpp=float(meta["channel_bits"]) / n_samples,
                source_bpp=float(meta["source_bits"]) / n_samples,
                metrics=metrics,
                reconstructed=rec,
                allocation=None,
                extra_info=meta,
            )

        if method == "raw_pcm_rcpc":
            rec, meta = run_uncompressed_pcm_baseline(
                image=image,
                rcpc=self.rcpc,
                channel=self.channel,
                profile=profile,
                total_channel_budget_bits=budget_bits,
                rng=rng,
                fec_rate="1/2",
            )
            metrics = compute_image_metrics(image, rec)
            return EndToEndResult(
                method=method,
                image_name=image_name,
                wavelet="raw_pcm",
                spectral_mode="independent",
                n_bands=c,
                channel_case=profile.case_name,
                avg_snr_db=profile.avg_snr_db,
                target_bpp=target_bpp,
                actual_channel_bpp=float(meta["channel_bits"]) / n_samples,
                source_bpp=float(meta["source_bits"]) / n_samples,
                metrics=metrics,
                reconstructed=rec,
                allocation=None,
                extra_info=meta,
            )

        if method == "coded_jpeg_rcpc":
            rec, meta = run_coded_jpeg_rcpc(
                image=image,
                rcpc=self.rcpc,
                channel=self.channel,
                profile=profile,
                total_channel_budget_bits=budget_bits,
                rng=rng,
                fec_rate="1/2",
            )
            metrics = compute_image_metrics(image, rec)
            return EndToEndResult(
                method=method,
                image_name=image_name,
                wavelet="dct_jpeg_rcpc",
                spectral_mode="ycbcr_jpeg" if c == 3 else "per_band_jpeg",
                n_bands=c,
                channel_case=profile.case_name,
                avg_snr_db=profile.avg_snr_db,
                target_bpp=target_bpp,
                actual_channel_bpp=float(meta["channel_bits"]) / n_samples,
                source_bpp=float(meta["source_bits"]) / n_samples,
                metrics=metrics,
                reconstructed=rec,
                allocation=None,
                extra_info=meta,
            )

        protect_headers = (method == "unprotected_jpeg_scan")
        rec, meta = run_unprotected_jpeg(
            image=image,
            channel=self.channel,
            profile=profile,
            total_channel_budget_bits=budget_bits,
            rng=rng,
            protect_headers=protect_headers,
        )
        metrics = compute_image_metrics(image, rec)
        return EndToEndResult(
            method=method,
            image_name=image_name,
            wavelet="dct_jpeg",
            spectral_mode="ycbcr_jpeg" if c == 3 else "per_band_jpeg",
            n_bands=c,
            channel_case=profile.case_name,
            avg_snr_db=profile.avg_snr_db,
            target_bpp=target_bpp,
            actual_channel_bpp=float(meta["channel_bits"]) / n_samples,
            source_bpp=float(meta["source_bits"]) / n_samples,
            metrics=metrics,
            reconstructed=rec,
            allocation=None,
            extra_info=meta,
        )

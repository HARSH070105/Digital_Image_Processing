"""Unit and end-to-end verification tests for Grayscale, RGB, and Multispectral JSCC-UEP."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jscc.channel import water_filling_power
from jscc.fec import LDPCManager, RCPCManager
from jscc.io_utils import load_grayscale_image, load_image_cube
from jscc.metrics import compute_image_metrics
from jscc.pipeline import JSCCTransceiver
from jscc.spectral import forward_spectral_transform, inverse_spectral_transform
from jscc.spiht import PacketizedSPIHTCodec, SPIHTCodec
from jscc.wavelets import decompose_dwt, reconstruct_dwt


def test_dwt_roundtrip_arbitrary_shapes():
    rng = np.random.default_rng(0)
    for shape in ((128, 128), (145, 145), (256, 217)):
        img = rng.uniform(0, 255, size=shape)
        for wv in ("cdf97", "legall53"):
            pyr = decompose_dwt(img, wavelet=wv, levels=4)
            rec = reconstruct_dwt(pyr)
            assert rec.shape == shape
            assert np.max(np.abs(img - rec)) < 1e-6


def test_monolithic_spiht_roundtrip():
    bench = ROOT / "data" / "benchmarks" / "cameraman.png"
    img = load_grayscale_image(bench)
    codec = SPIHTCodec(wavelet="cdf97", levels=5)
    bs = codec.encode(img, target_bits=int(0.5 * img.size))
    rec = codec.decode(bs.bits, bs.n_max, image_shape=img.shape)
    m = compute_image_metrics(img, rec)
    assert m["psnr_db"] > 31.0
    assert m["ssim"] > 0.85


def test_packetized_spiht_roundtrip():
    bench = ROOT / "data" / "benchmarks" / "lena.png"
    img = load_grayscale_image(bench)
    codec = PacketizedSPIHTCodec(wavelet="cdf97", levels=5)
    ps, pyr = codec.encode_and_profile(img, n_rate_points=8, max_bpp=1.0)
    assert len(ps.segments) == 6
    rx_bits = [s.bits[: s.rate_grid_bits[-1]] for s in ps.segments]
    crcs = [codec.compute_crc16(b) for b in rx_bits]
    rec, ok = codec.decode_segments(rx_bits, ps.segments, pyr, expected_crcs=crcs)
    assert all(ok)
    m = compute_image_metrics(img, rec)
    assert m["psnr_db"] > 34.0


def test_spectral_transforms_roundtrip():
    rng = np.random.default_rng(3)
    cube_rgb = rng.uniform(0, 255, size=(64, 64, 3))
    for mode in ("klt", "ycbcr", "independent"):
        tr, state = forward_spectral_transform(cube_rgb, mode=mode)
        rec = inverse_spectral_transform(tr, state, rx_header_bits=state.header_bits if len(state.header_bits) else None)
        assert np.max(np.abs(cube_rgb - rec)) < 1e-3

    cube_ms = rng.uniform(0, 255, size=(48, 48, 8))
    tr, state = forward_spectral_transform(cube_ms, mode="klt")
    assert state.eig_vals[0] >= state.eig_vals[-1]
    rec = inverse_spectral_transform(tr, state, rx_header_bits=state.header_bits)
    assert np.max(np.abs(cube_ms - rec)) < 1e-3


def test_rcpc_and_ldpc_fec():
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=504, dtype=np.uint8)
    rcpc = RCPCManager(frame_info_len=252)
    for rate in RCPCManager.available_rates():
        enc = rcpc.encode(bits, rate)
        tx = 1.0 - 2.0 * enc.coded_bits.astype(np.float64)
        dec = rcpc.decode(tx * 10.0, enc)
        assert np.array_equal(bits, dec), f"RCPC failed noiseless roundtrip at rate {rate}"

    ldpc = LDPCManager(block_n=240)
    for rate in LDPCManager.available_rates():
        enc = ldpc.encode(bits, rate)
        tx = 1.0 - 2.0 * enc.coded_bits.astype(np.float64)
        dec = ldpc.decode(tx * 10.0, enc)
        assert np.array_equal(bits, dec), f"LDPC failed noiseless roundtrip at rate {rate}"


def test_water_filling_constraints():
    gains = np.array([0.01, 0.2, 1.0, 2.5, 4.0])
    pw = water_filling_power(gains, avg_snr_linear=2.0)
    assert abs(np.mean(pw) - 1.0) < 1e-6
    assert pw[-1] > pw[1] >= pw[0]


def test_end_to_end_grayscale_rgb_and_multispectral():
    txrx = JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64)
    profile = txrx.channel.sample_profile("case_a_multipath", avg_snr_db=6.0, seed=11)

    # 1. Grayscale
    cam = load_grayscale_image(ROOT / "data" / "benchmarks" / "cameraman.png")
    arts_g = txrx.prepare_image_artifacts(cam, max_bpp=1.0)
    for method in txrx.SUPPORTED_METHODS:
        res = txrx.evaluate_once(method, cam, "cameraman", profile, target_bpp=0.5, seed=21, artifacts=arts_g)
        assert res.reconstructed.shape == cam.shape

    # 2. Color RGB (Lena Color)
    rgb_cube = load_image_cube(ROOT / "data" / "color" / "lena_color.png")
    arts_rgb = txrx.prepare_image_artifacts(rgb_cube.data, max_bpp=1.0, spectral_mode="klt")
    res_rgb = txrx.evaluate_once("jscc_uep_rcpc", rgb_cube.data, "lena_color", profile, target_bpp=0.5, seed=21, artifacts=arts_rgb)
    assert res_rgb.reconstructed.shape == rgb_cube.data.shape
    assert res_rgb.metrics["psnr_db"] > 26.0

    # 3. Multispectral 8-band (Indian Pines 145x145x8)
    ms_path = ROOT / "data" / "multispectral" / "indian_pines_8band.npz"
    if ms_path.exists():
        ms_cube = load_image_cube(ms_path)
        arts_ms = txrx.prepare_image_artifacts(ms_cube.data, max_bpp=1.0, spectral_mode="klt")
        res_ms = txrx.evaluate_once("jscc_uep_rcpc", ms_cube.data, "indian_pines_8band", profile, target_bpp=0.5, seed=21, artifacts=arts_ms)
        assert res_ms.reconstructed.shape == ms_cube.data.shape
        assert res_ms.metrics["psnr_db"] > 24.0
        assert res_ms.metrics["sam_deg"] >= 0.0

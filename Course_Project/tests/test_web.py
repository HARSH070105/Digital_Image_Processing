"""Unit & API integration tests for the JSCC-UEP interactive web workbench."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "web"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import server  # noqa: E402


class _FakeSocket:
    """Minimal socket adapter so BaseHTTPRequestHandler can be exercised without TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> io.BytesIO:
        if "r" in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        return

    @property
    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


def _dispatch_http(method: str, path: str, body_obj: Any = None) -> Tuple[int, Dict[str, str], bytes]:
    body_bytes = b""
    headers_lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
    if body_obj is not None:
        body_bytes = json.dumps(body_obj).encode("utf-8")
        headers_lines.append("Content-Type: application/json")
        headers_lines.append(f"Content-Length: {len(body_bytes)}")
    raw_req = ("\r\n".join(headers_lines) + "\r\n\r\n").encode("utf-8") + body_bytes
    sock = _FakeSocket(raw_req)
    server.JSCCRequestHandler(sock, ("127.0.0.1", 0), None)
    resp = sock.raw_response
    head, payload = resp.split(b"\r\n\r\n", 1)
    head_lines = head.decode("latin1").split("\r\n")
    status = int(head_lines[0].split()[1])
    hdrs: Dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, payload


def test_web_api_overview_presets_and_evaluate() -> None:
    st, hdrs, raw = _dispatch_http("GET", "/")
    assert st == 200
    assert hdrs.get("access-control-allow-origin") == "*"
    assert b"JSCC-UEP Image Simulator" in raw
    assert b"Harsh" not in raw
    assert b"2023112004" not in raw
    assert b"IEEE" not in raw

    st, hdrs, _ = _dispatch_http("OPTIONS", "/api/evaluate")
    assert st == 204
    assert hdrs.get("access-control-allow-origin") == "*"

    st, _, css_raw = _dispatch_http("GET", "/styles.css")
    assert st == 200
    assert b"--accent:" in css_raw

    st, _, js_raw = _dispatch_http("GET", "/app.js")
    assert st == 200
    assert b"detectBackendMode" in js_raw
    assert b"runPyodideFunction" in js_raw
    assert b"jscc_bundle.json" in js_raw

    st, _, b_raw = _dispatch_http("GET", "/data/jscc_bundle.json")
    assert st == 200
    assert b"jscc/spectral.py" in b_raw

    st, _, s_pdf = _dispatch_http("GET", "/data/report.pdf")
    assert st == 200
    assert s_pdf[:4] == b"%PDF"

    st, _, pdf_raw = _dispatch_http("GET", "/report.pdf")
    assert st == 200
    assert pdf_raw[:4] == b"%PDF"

    st, _, raw = _dispatch_http("GET", "/api/health")
    assert st == 200
    health = json.loads(raw.decode("utf-8"))
    assert health["status"] == "ok"
    assert health["datasets"] == 15

    st, _, raw = _dispatch_http("GET", "/api/overview")
    assert st == 200
    ov = json.loads(raw.decode("utf-8"))
    assert ov["kpis"]["datasets_verified"] == 15
    assert all(v is not None for v in ov["kpis"].values())
    assert ov["kpis"]["post_fec_comp_gain_rmse"] > 1.0
    assert len(ov["presets"]) == 15
    assert len(ov["figures"]) >= 8

    st, _, raw = _dispatch_http("GET", "/api/master-table")
    assert st == 200
    mt = json.loads(raw.decode("utf-8"))
    assert len(mt["rows"]) == 72
    assert all(v is not None for row in mt["rows"] for v in row.values())

    st, _, png_bytes = _dispatch_http("GET", "/api/dataset-preview/lena")
    assert st == 200
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # Security: prevent path traversal
    st, _, _ = _dispatch_http("GET", "/static/../server.py")
    assert st == 404

    # 1. Test evaluation on pre-tested preset (lena BW)
    st, _, raw = _dispatch_http(
        "POST",
        "/api/evaluate",
        {
            "preset_name": "lena",
            "channel_case": "case_a",
            "avg_snr_db": 4.0,
            "target_bpp": 0.5,
            "max_dim": 128,
            "methods": ["jscc_uep_rcpc", "eep_monolithic_spiht"],
        },
    )
    assert st == 200
    res_p = json.loads(raw.decode("utf-8"))
    assert res_p["image_info"]["name"] == "lena"
    assert len(res_p["results"]) == 2
    assert res_p["results"][0]["psnr_db"] > 20.0
    assert res_p["results"][0]["preview_b64"].startswith("data:image/png;base64,")

    # 2. Test evaluation on uploaded custom RGB PNG
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(20, 230, 64, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(230, 30, 64, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    st, _, raw = _dispatch_http(
        "POST",
        "/api/preview-upload",
        {
            "filename": "custom_rgb.png",
            "image_b64": f"data:image/png;base64,{b64_png}",
        },
    )
    assert st == 200
    prev_u = json.loads(raw.decode("utf-8"))
    assert prev_u["original_shape"] == [64, 64, 3]
    assert prev_u["eval_shape"] == [64, 64, 3]
    assert prev_u["original_raw_bytes"] == 64 * 64 * 3
    assert prev_u["upload_file_bytes"] > 0
    assert prev_u["preview_b64"].startswith("data:image/png;base64,")

    st, _, raw = _dispatch_http(
        "POST",
        "/api/evaluate",
        {
            "filename": "custom_rgb.png",
            "image_b64": f"data:image/png;base64,{b64_png}",
            "channel_case": "case_b",
            "avg_snr_db": 6.0,
            "target_bpp": 0.5,
            "methods": ["jscc_uep_rcpc"],
        },
    )
    assert st == 200
    res_u = json.loads(raw.decode("utf-8"))
    assert res_u["image_info"]["modality"] == "rgb"
    assert res_u["image_info"]["original_shape"] == [64, 64, 3]
    assert res_u["image_info"]["eval_shape"] == [64, 64, 3]
    assert res_u["image_info"]["original_raw_bytes"] == 64 * 64 * 3
    assert res_u["image_info"]["upload_file_bytes"] > 0
    assert res_u["results"][0]["recon_shape"] == [64, 64, 3]
    assert res_u["results"][0]["channel_bytes"] > 0
    assert res_u["results"][0]["source_bytes"] > 0
    assert len(res_u["klt_variance_pct"]) == 3
    assert len(res_u["results"][0]["tier_allocation"]) > 0

    # 3. Test evaluation on tested multispectral preset + uploaded custom 5-band .npy cube
    st, _, raw = _dispatch_http(
        "POST",
        "/api/evaluate",
        {
            "preset_name": "indian_pines_8band",
            "channel_case": "case_a",
            "avg_snr_db": 4.0,
            "target_bpp": 0.5,
            "spectral_mode": "klt",
            "methods": ["jscc_uep_rcpc"],
        },
    )
    assert st == 200
    res_ms = json.loads(raw.decode("utf-8"))
    assert res_ms["image_info"]["modality"] == "multispectral"
    assert res_ms["image_info"]["bands"] == 8
    assert len(res_ms["klt_variance_pct"]) == 8

    ms_arr = np.clip(np.random.default_rng(7).normal(120, 35, size=(48, 48, 5)), 0, 255).astype(np.float32)
    npy_buf = io.BytesIO()
    np.save(npy_buf, ms_arr)
    b64_npy = base64.b64encode(npy_buf.getvalue()).decode("ascii")
    st, _, raw = _dispatch_http(
        "POST",
        "/api/evaluate",
        {
            "filename": "custom_5band.npy",
            "image_b64": b64_npy,
            "channel_case": "case_a",
            "avg_snr_db": 6.0,
            "target_bpp": 0.5,
            "spectral_mode": "klt",
            "methods": ["jscc_uep_rcpc"],
        },
    )
    assert st == 200
    res_npy = json.loads(raw.decode("utf-8"))
    assert res_npy["image_info"]["modality"] == "multispectral"
    assert res_npy["image_info"]["bands"] == 5


def test_static_github_pages_and_browser_engine() -> None:
    static_root = PROJECT_ROOT / "web" / "static"
    ov_path = static_root / "data" / "overview.json"
    mt_path = static_root / "data" / "master_table.json"
    bundle_path = static_root / "data" / "jscc_bundle.json"
    assert (PROJECT_ROOT / ".nojekyll").is_file()
    assert (PROJECT_ROOT / "index.html").is_file()
    assert ov_path.is_file() and mt_path.is_file() and bundle_path.is_file()
    assert (static_root / "data" / "report.pdf").is_file()

    ov = json.loads(ov_path.read_text(encoding="utf-8"))
    mt = json.loads(mt_path.read_text(encoding="utf-8"))
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert len(ov["presets"]) == 15
    assert len(mt["rows"]) == 72
    assert "jscc/spectral.py" in bundle
    assert "browser_engine.py" in bundle

    for p in ov["presets"]:
        assert (static_root / "data" / "previews" / f"{p['name']}.png").is_file()
        assert (static_root / p["static_path"]).is_file()
    for f in ov["figures"]:
        assert (static_root / f["static_path"]).is_file()
    for v in ov["visuals"]:
        assert (static_root / v["static_path"]).is_file()

    sys.path.insert(0, str(static_root))
    import browser_engine  # noqa: E402

    arr = np.full((64, 64, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prev = json.loads(
        browser_engine.preview_upload_json(
            json.dumps({"filename": "gh_test.png", "image_b64": b64, "max_dim": 256})
        )
    )
    assert prev["original_shape"] == [64, 64, 3]
    assert prev["eval_shape"] == [64, 64, 3]

    ev = json.loads(
        browser_engine.evaluate_json(
            json.dumps(
                {
                    "filename": "gh_test.png",
                    "image_b64": b64,
                    "channel_case": "case_a",
                    "avg_snr_db": 4.0,
                    "target_bpp": 0.5,
                    "methods": ["jscc_uep_rcpc"],
                }
            )
        )
    )
    assert ev["image_info"]["original_shape"] == [64, 64, 3]
    assert ev["results"][0]["recon_shape"] == [64, 64, 3]
    assert ev["results"][0]["psnr_db"] >= 40.0


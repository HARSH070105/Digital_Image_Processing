(() => {
  const DEFAULT_LOCAL_API = "http://127.0.0.1:8765";
  const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
  const JSCC_MODULE_FILES = [
    "__init__.py",
    "baselines.py",
    "channel.py",
    "fec.py",
    "io_utils.py",
    "metrics.py",
    "pipeline.py",
    "rd_optimizer.py",
    "spectral.py",
    "spiht.py",
    "wavelets.py",
  ];

  const inWebStaticDir = window.location.pathname.includes("/web/static");
  const STATIC_BASE = inWebStaticDir ? "." : "";
  const REPO_BASE = inWebStaticDir ? "../.." : "";

  const state = {
    backendMode: "static", // "api" | "static"
    apiBase: "",
    pyodidePromise: null,
    overview: null,
    masterRows: [],
    presetsByName: {},
    inputMode: "preset", // "preset" | "upload"
    uploadedFile: null,  // { filename, b64, fileBytes, sizeLabel }
    lastEvalResult: null,
    galleryFilter: "all",
  };

  function joinPath(base, rel) {
    if (!base) return rel.startsWith("/") ? rel : `/${rel}`;
    return `${base.replace(/\/$/, "")}/${rel.replace(/^\//, "")}`;
  }

  function apiUrl(path) {
    return `${state.apiBase}${path}`;
  }

  function staticAssetUrl(relPath) {
    return joinPath(STATIC_BASE, relPath);
  }

  function repoAssetUrl(relPath) {
    return joinPath(REPO_BASE, relPath);
  }

  async function tryFetchWithTimeout(url, ms = 750) {
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = ctrl ? setTimeout(() => ctrl.abort(), ms) : null;
    try {
      const resp = await fetch(url, { cache: "no-store", signal: ctrl ? ctrl.signal : undefined });
      if (!resp.ok) return false;
      const data = await resp.json();
      return Boolean(data && data.status === "ok");
    } catch (_err) {
      return false;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async function detectBackendMode() {
    const host = window.location.hostname;
    const isLocalHost = host === "localhost" || host === "127.0.0.1" || host === "";
    const isHttp = window.location.protocol.startsWith("http");

    if (isHttp && isLocalHost) {
      if (await tryFetchWithTimeout("/api/health", 750)) {
        state.backendMode = "api";
        state.apiBase = "";
        return "api";
      }
      if (window.location.origin !== DEFAULT_LOCAL_API) {
        if (await tryFetchWithTimeout(`${DEFAULT_LOCAL_API}/api/health`, 750)) {
          state.backendMode = "api";
          state.apiBase = DEFAULT_LOCAL_API;
          return "api";
        }
      }
    }

    state.backendMode = "static";
    state.apiBase = "";
    return "static";
  }

  function showConnectionBanner(msg) {
    const banner = document.getElementById("connection-banner");
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }

  function hideConnectionBanner() {
    document.getElementById("connection-banner").classList.add("hidden");
  }

  function fmtBer(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    if (v <= 0) return "0";
    if (v < 1e-4) return Number(v).toExponential(1).replace("e-0", "e-");
    return Number(v).toFixed(4);
  }

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    return Number(v).toFixed(digits);
  }

  function fmtBytes(bytes) {
    if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return "-";
    const b = Number(bytes);
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------- Pyodide Static Simulation Engine ----------------
  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${src}"]`);
      if (existing) {
        if (typeof window.loadPyodide === "function") {
          resolve();
          return;
        }
        existing.addEventListener("load", () => resolve());
        existing.addEventListener("error", () => reject(new Error(`Failed to load ${src}`)));
        return;
      }
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error(`Failed to load Pyodide runtime from ${src}`));
      document.head.appendChild(script);
    });
  }

  async function arrayBufferToBase64(buf) {
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  async function ensurePyodideEngine(onProgress) {
    if (state.pyodidePromise) return state.pyodidePromise;

    state.pyodidePromise = (async () => {
      if (onProgress) onProgress("Loading browser Python runtime (Pyodide) for first simulation...");
      await loadScriptOnce(`${PYODIDE_INDEX_URL}pyodide.js`);
      const py = await window.loadPyodide({ indexURL: PYODIDE_INDEX_URL });

      if (onProgress) onProgress("Loading NumPy, SciPy, PyWavelets, Pillow & scikit-image...");
      await py.loadPackage(["numpy", "scipy", "pywavelets", "pillow", "scikit-image"]);
      try {
        await py.loadPackage(["tifffile"]);
      } catch (_ignored) {
        // Optional fallback handled cleanly by Pillow in io_utils.py
      }

      if (onProgress) onProgress("Mounting JSCC source modules...");
      py.FS.mkdirTree("/app/jscc");
      await Promise.all(
        JSCC_MODULE_FILES.map(async (fname) => {
          const resp = await fetch(repoAssetUrl(`src/jscc/${fname}`), { cache: "no-store" });
          if (!resp.ok) throw new Error(`Could not fetch src/jscc/${fname}`);
          py.FS.writeFile(`/app/jscc/${fname}`, await resp.text());
        })
      );

      const engResp = await fetch(staticAssetUrl("browser_engine.py"), { cache: "no-store" });
      if (!engResp.ok) throw new Error("Could not fetch browser_engine.py");
      py.FS.writeFile("/app/browser_engine.py", await engResp.text());

      await py.runPythonAsync(`
import sys
if "/app" not in sys.path:
    sys.path.insert(0, "/app")
import browser_engine
`);
      return py;
    })().catch((err) => {
      state.pyodidePromise = null;
      throw err;
    });

    return state.pyodidePromise;
  }

  async function runPyodideFunction(fnName, payload, onProgress) {
    const py = await ensurePyodideEngine(onProgress);
    if (onProgress) onProgress("Running JSCC-UEP simulation in browser...");
    // Yield one frame so status message renders cleanly before heavy computation
    await new Promise((r) => setTimeout(r, 20));
    py.globals.set("_jscc_payload_json", JSON.stringify(payload));
    const outJson = py.runPython(`browser_engine.${fnName}(_jscc_payload_json)`);
    return JSON.parse(String(outJson));
  }

  // ---------------- Tabs ----------------
  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("jump-to-evaluator").addEventListener("click", () => {
    switchTab("evaluator");
  });

  // ---------------- Lightbox ----------------
  const lightbox = document.getElementById("lightbox");
  function openLightbox(imgUrl, title, desc) {
    document.getElementById("lightbox-img").src = imgUrl;
    document.getElementById("lightbox-title").textContent = title;
    document.getElementById("lightbox-desc").textContent = desc;
    lightbox.classList.remove("hidden");
  }
  function closeLightbox() {
    lightbox.classList.add("hidden");
  }
  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  lightbox.querySelector(".lightbox-backdrop").addEventListener("click", closeLightbox);

  // ---------------- Overview, Summary & Gallery ----------------
  async function loadOverview() {
    const url = state.backendMode === "api" ? apiUrl("/api/overview") : staticAssetUrl("data/overview.json");
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading overview`);
    const data = await resp.json();
    state.overview = data;

    const k = data.kpis || {};
    document.getElementById("kpi-fail").textContent = `${fmtNum(k.gray_0db_failure_rate, 1)}%`;
    document.getElementById("kpi-eep-fail").textContent = `${fmtNum(k.eep_0db_failure_rate, 1)}%`;
    document.getElementById("kpi-gain").textContent = `+${fmtNum(k.gray_0db_gain_over_eep, 2)} dB`;
    document.getElementById("kpi-psnr0").textContent = `${fmtNum(k.gray_0db_psnr, 2)} dB`;
    document.getElementById("kpi-ms-psnr").textContent = `${k.ms_psnr_range_db || "-"} dB`;
    document.getElementById("kpi-ms-sam").textContent = `${fmtNum(k.ms_10db_sam_deg, 2)}°`;
    document.getElementById("kpi-comp").textContent = k.net_compression_range || "-";
    document.getElementById("kpi-comp-gain").textContent = `${fmtNum(k.post_fec_comp_gain_rmse, 2)}x`;

    const reportBtn = document.getElementById("pdf-report-btn");
    reportBtn.href =
      state.backendMode === "api"
        ? apiUrl("/report.pdf")
        : repoAssetUrl("documentation/report.pdf");
    if (!data.has_pdf_report) {
      reportBtn.classList.add("hidden");
    }

    populatePresetDropdown(data.presets || []);
    renderGallery();
  }

  function renderGallery() {
    if (!state.overview) return;
    const grid = document.getElementById("gallery-grid");
    const figureUrl = (f) =>
      state.backendMode === "api" ? apiUrl(`/results/figures/${f.file}`) : repoAssetUrl(`results/figures/${f.file}`);
    const visualUrl = (v) =>
      state.backendMode === "api" ? apiUrl(`/results/visuals/${v.file}`) : repoAssetUrl(`results/visuals/${v.file}`);

    const items = [
      ...(state.overview.figures || []).map((f) => ({ ...f, url: figureUrl(f) })),
      ...(state.overview.visuals || []).map((v) => ({ ...v, url: visualUrl(v) })),
    ].filter((x) => state.galleryFilter === "all" || x.category === state.galleryFilter);

    if (items.length === 0) {
      grid.innerHTML = `<div class="muted-label">No figures in this category.</div>`;
      return;
    }

    grid.innerHTML = items
      .map(
        (item) => `
      <div class="gallery-item" data-url="${escapeHtml(item.url)}" data-title="${escapeHtml(item.title)}" data-desc="${escapeHtml(item.caption)}">
        <img src="${escapeHtml(item.url)}" loading="lazy" alt="${escapeHtml(item.title)}" />
        <div class="gallery-item-body">
          <h4>${escapeHtml(item.title)}</h4>
          <p>${escapeHtml(item.caption)}</p>
        </div>
      </div>`
      )
      .join("");

    grid.querySelectorAll(".gallery-item").forEach((el) => {
      el.addEventListener("click", () => openLightbox(el.dataset.url, el.dataset.title, el.dataset.desc));
    });
  }

  document.getElementById("gallery-filter-pills").addEventListener("click", (e) => {
    const btn = e.target.closest(".ftab");
    if (!btn) return;
    document.querySelectorAll("#gallery-filter-pills .ftab").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    state.galleryFilter = btn.dataset.cat;
    renderGallery();
  });

  // ---------------- Master Table ----------------
  async function loadMasterTable() {
    const url = state.backendMode === "api" ? apiUrl("/api/master-table") : staticAssetUrl("data/master_table.json");
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading master table`);
    const data = await resp.json();
    state.masterRows = data.rows || [];
    renderMasterTable();
  }

  function renderMasterTable() {
    const fMod = document.getElementById("filter-mod").value;
    const fCh = document.getElementById("filter-ch").value;
    const fRate = document.getElementById("filter-rate").value;
    const fSnr = document.getElementById("filter-snr").value;

    const filtered = state.masterRows.filter((r) => {
      if (fMod !== "ALL" && r.modality !== fMod) return false;
      if (fCh !== "ALL" && r.channel_key !== fCh) return false;
      if (fRate !== "ALL" && Math.abs(Number(r.target_bpp) - Number(fRate)) > 1e-4) return false;
      if (fSnr !== "ALL" && Math.round(Number(r.avg_snr_db)) !== Number(fSnr)) return false;
      return true;
    });

    const tbody = document.getElementById("master-table-body");
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="14" class="empty-cell">No rows match the current filter selection.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((r) => {
        const ch = r.channel_key === "case_a" ? "Case A" : "Case B";
        const eepCollapsed = Number(r.eep_psnr) < 15.0;
        const jsccBadge = Number(r.rcpc_psnr) >= Number(r.eep_psnr);
        return `
        <tr class="${jsccBadge ? "row-best" : ""}">
          <td><strong>${escapeHtml(r.modality)}</strong></td>
          <td>${ch}</td>
          <td class="num">${fmtNum(r.target_bpp, 2)}</td>
          <td class="num">${Math.round(Number(r.avg_snr_db))} dB</td>
          <td class="num">${fmtNum(r.rcpc_src_bpp, 2)}</td>
          <td class="num">${fmtNum(r.rcpc_ch_bpp, 2)}</td>
          <td class="num"><strong>${fmtNum(r.rcpc_eff_rc, 2)}</strong></td>
          <td class="num">${fmtBer(r.raw_ber)}</td>
          <td class="num">${fmtBer(r.rcpc_post_ber)}</td>
          <td class="num"><strong>${fmtNum(r.rcpc_rmse, 2)} / ${fmtNum(r.rcpc_psnr, 2)} dB</strong></td>
          <td class="num">${fmtNum(r.ldpc_psnr, 2)} dB</td>
          <td class="num">${fmtBer(r.eep_post_ber)}</td>
          <td class="num" style="${eepCollapsed ? "color:#b84028;font-weight:600;" : ""}">${fmtNum(r.eep_rmse, 2)} / ${fmtNum(r.eep_psnr, 2)} dB</td>
          <td class="num">${fmtNum(r.wf_psnr, 2)} dB</td>
        </tr>`;
      })
      .join("");
  }

  ["filter-mod", "filter-ch", "filter-rate", "filter-snr"].forEach((id) => {
    document.getElementById(id).addEventListener("change", renderMasterTable);
  });

  // ---------------- Live Image Tester ----------------
  function populatePresetDropdown(presets) {
    const sel = document.getElementById("preset-select");
    state.presetsByName = {};
    const groups = {
      grayscale: [],
      rgb: [],
      multispectral: [],
    };
    presets.forEach((p) => {
      state.presetsByName[p.name] = p;
      (groups[p.modality] || groups.grayscale).push(p);
    });

    const labels = {
      grayscale: "BW Grayscale (C=1)",
      rgb: "Color RGB (C=3)",
      multispectral: "Multispectral Cubes (C=8, 16)",
    };

    sel.innerHTML = Object.entries(groups)
      .filter(([, list]) => list.length > 0)
      .map(
        ([k, list]) =>
          `<optgroup label="${escapeHtml(labels[k])}">${list
            .map((p) => {
              const shp = p.shape ? p.shape.join("x") : "";
              return `<option value="${escapeHtml(p.name)}">${escapeHtml(p.name)} (${shp})</option>`;
            })
            .join("")}</optgroup>`
      )
      .join("");

    sel.value = state.presetsByName["lena"] ? "lena" : presets[0]?.name || "";
    updateSourcePreviewFromPreset();
  }

  function computeEvalShape(origShape, maxDimVal) {
    if (!origShape || origShape.length < 2) return origShape;
    if (!maxDimVal || maxDimVal === "native") return origShape;
    const cap = Number(maxDimVal);
    if (!Number.isFinite(cap) || cap <= 0) return origShape;
    const h = origShape[0];
    const w = origShape[1];
    const c = origShape.length > 2 ? origShape[2] : 1;
    if (Math.max(h, w) <= cap) return [h, w, c];
    const scale = cap / Math.max(h, w);
    return [Math.max(32, Math.round(h * scale)), Math.max(32, Math.round(w * scale)), c];
  }

  function renderSourceSizeTags(origShape, evalShape, rawOrigBytes, fileBytes) {
    const el = document.getElementById("source-size-tags");
    if (!el || !origShape) {
      if (el) el.innerHTML = "";
      return;
    }
    const origDimStr = origShape.join("x");
    const evalDimStr = (evalShape || origShape).join("x");
    const rawEvalBytes = evalShape ? evalShape[0] * evalShape[1] * (evalShape[2] || 1) : rawOrigBytes;
    const resizedNote = origDimStr !== evalDimStr ? " (resized)" : " (native)";
    const parts = [
      `<span class="size-tag">Original: <strong>${origDimStr}</strong> (${fmtBytes(rawOrigBytes)} raw${fileBytes ? `, file ${fmtBytes(fileBytes)}` : ""})</span>`,
      `<span class="size-tag">Final Eval: <strong>${evalDimStr}</strong> (${fmtBytes(rawEvalBytes)} raw)${resizedNote}</span>`,
    ];
    el.innerHTML = parts.join("");
  }

  function updateSourcePreviewFromPreset() {
    const name = document.getElementById("preset-select").value;
    const info = state.presetsByName[name];
    if (!info) return;
    const shp = info.shape ? info.shape.join(" x ") : "benchmark";
    document.getElementById("preset-meta").textContent = `${info.modality_label} · Shape: ${shp} · ${info.source}`;
    if (state.inputMode === "preset") {
      document.getElementById("source-preview-img").src =
        state.backendMode === "api"
          ? apiUrl(`/api/dataset-preview/${encodeURIComponent(name)}`)
          : staticAssetUrl(`data/previews/${encodeURIComponent(name)}.png`);
      document.getElementById("source-preview-title").textContent = `${name} (${shp})`;
      document.getElementById("source-preview-desc").textContent = info.description || info.path;
      if (info.shape && info.shape.length >= 2) {
        const c = info.shape.length > 2 ? info.shape[2] : 1;
        const fullOrig = [info.shape[0], info.shape[1], c];
        const evalShp = computeEvalShape(fullOrig, document.getElementById("ctrl-maxdim").value);
        renderSourceSizeTags(fullOrig, evalShp, fullOrig[0] * fullOrig[1] * fullOrig[2], info.file_bytes || null);
      } else {
        renderSourceSizeTags(null);
      }
    }
  }

  document.getElementById("preset-select").addEventListener("change", updateSourcePreviewFromPreset);
  document.getElementById("ctrl-maxdim").addEventListener("change", () => {
    if (state.inputMode === "preset") {
      updateSourcePreviewFromPreset();
    } else if (state.uploadedFile) {
      showUploadPreview(state.uploadedFile);
    }
  });
  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setInputMode("preset");
      const sel = document.getElementById("preset-select");
      if (state.presetsByName[btn.dataset.preset]) {
        sel.value = btn.dataset.preset;
        updateSourcePreviewFromPreset();
      }
    });
  });

  function setInputMode(mode) {
    state.inputMode = mode;
    document.getElementById("mode-btn-preset").classList.toggle("active", mode === "preset");
    document.getElementById("mode-btn-upload").classList.toggle("active", mode === "upload");
    document.getElementById("input-panel-preset").classList.toggle("active", mode === "preset");
    document.getElementById("input-panel-upload").classList.toggle("active", mode === "upload");

    if (mode === "preset") {
      updateSourcePreviewFromPreset();
    } else if (state.uploadedFile) {
      showUploadPreview(state.uploadedFile);
    } else {
      document.getElementById("source-preview-img").removeAttribute("src");
      document.getElementById("source-preview-title").textContent = "Waiting for file";
      document.getElementById("source-preview-desc").textContent = "Choose any .png, .jpg, .tif, .bmp, .webp, .npy, .npz, or .mat file.";
      renderSourceSizeTags(null);
    }
  }

  document.getElementById("mode-btn-preset").addEventListener("click", () => setInputMode("preset"));
  document.getElementById("mode-btn-upload").addEventListener("click", () => setInputMode("upload"));

  function probeBrowserImageSize(b64Url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve([img.naturalHeight, img.naturalWidth]);
      img.onerror = () => resolve(null);
      img.src = b64Url;
    });
  }

  async function showUploadPreview(fileObj) {
    const ext = fileObj.filename.split(".").pop().toLowerCase();
    const isStandardWebImg = ["png", "jpg", "jpeg", "bmp", "webp"].includes(ext);
    document.getElementById("upload-meta").textContent = `Selected: ${fileObj.filename} (${fileObj.sizeLabel})`;
    document.getElementById("source-preview-title").textContent = fileObj.filename;
    document.getElementById("source-preview-desc").textContent = `Uploaded file: ${fileObj.sizeLabel}`;
    renderSourceSizeTags(null);

    if (isStandardWebImg) {
      document.getElementById("source-preview-img").src = fileObj.b64;
    } else {
      document.getElementById("source-preview-img").removeAttribute("src");
    }

    if (state.backendMode === "api") {
      document.getElementById("source-preview-desc").textContent = `Uploaded file: ${fileObj.sizeLabel} — inspecting dimensions...`;
      try {
        const resp = await fetch(apiUrl("/api/preview-upload"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: fileObj.filename,
            image_b64: fileObj.b64,
            max_dim: document.getElementById("ctrl-maxdim").value,
          }),
        });
        if (!resp.ok) {
          const errData = await resp.json().catch(() => ({}));
          throw new Error(errData.error || `HTTP ${resp.status}`);
        }
        const info = await resp.json();
        if (state.inputMode === "upload" && state.uploadedFile && state.uploadedFile.filename === fileObj.filename) {
          document.getElementById("source-preview-img").src = info.preview_b64;
          document.getElementById("source-preview-title").textContent = `${fileObj.filename}`;
          document.getElementById("source-preview-desc").textContent = `${info.modality.toUpperCase()} · Original: ${info.original_shape.join(" x ")} -> Final Eval: ${info.eval_shape.join(" x ")}`;
          renderSourceSizeTags(info.original_shape, info.eval_shape, info.original_raw_bytes, info.upload_file_bytes);
        }
        return;
      } catch (err) {
        document.getElementById("source-preview-desc").textContent = `Ready (${fileObj.sizeLabel}). Preview note: ${err.message}`;
        return;
      }
    }

    // Static / GitHub Pages mode: fast client-side dimension probe for PNG/JPG/BMP/WebP, Pyodide for .tif/.npy/.npz/.mat
    if (isStandardWebImg) {
      const hw = await probeBrowserImageSize(fileObj.b64);
      if (hw) {
        const origShape = [hw[0], hw[1], 3];
        const evalShape = computeEvalShape(origShape, document.getElementById("ctrl-maxdim").value);
        document.getElementById("source-preview-desc").textContent = `Original: ${hw[0]} x ${hw[1]} (file ${fileObj.sizeLabel}) — ready to simulate in browser.`;
        renderSourceSizeTags(origShape, evalShape, hw[0] * hw[1] * 3, fileObj.fileBytes);
      }
    } else if (state.pyodidePromise) {
      try {
        const info = await runPyodideFunction("preview_upload_json", {
          filename: fileObj.filename,
          image_b64: fileObj.b64,
          file_bytes: fileObj.fileBytes,
          max_dim: document.getElementById("ctrl-maxdim").value,
        });
        document.getElementById("source-preview-img").src = info.preview_b64;
        document.getElementById("source-preview-desc").textContent = `${info.modality.toUpperCase()} · Original: ${info.original_shape.join(" x ")} -> Final Eval: ${info.eval_shape.join(" x ")}`;
        renderSourceSizeTags(info.original_shape, info.eval_shape, info.original_raw_bytes, info.upload_file_bytes);
      } catch (_ignored) {
        document.getElementById("source-preview-desc").textContent = `Ready (${fileObj.sizeLabel}) — click Run Simulation to decode and evaluate.`;
      }
    } else {
      document.getElementById("source-preview-desc").textContent = `Uploaded cube (${fileObj.sizeLabel}) — click Run Simulation to decode and evaluate.`;
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    if (file.size > 32 * 1024 * 1024) {
      document.getElementById("upload-meta").textContent = `File too large (${(file.size / (1024 * 1024)).toFixed(1)} MB; limit is 32 MB).`;
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.uploadedFile = {
        filename: file.name,
        b64: String(reader.result),
        fileBytes: file.size,
        sizeLabel: fmtBytes(file.size),
      };
      setInputMode("upload");
      showUploadPreview(state.uploadedFile);
    };
    reader.onerror = () => {
      document.getElementById("upload-meta").textContent = "Could not read the selected file.";
    };
    reader.readAsDataURL(file);
  }

  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("file-input");
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // Sliders
  const snrSlider = document.getElementById("ctrl-snr");
  const bppSlider = document.getElementById("ctrl-bpp");
  snrSlider.addEventListener("input", () => {
    document.getElementById("val-snr").textContent = `${Number(snrSlider.value).toFixed(1)} dB`;
  });
  bppSlider.addEventListener("input", () => {
    const b = Number(bppSlider.value);
    document.getElementById("val-bpp").textContent = `${b.toFixed(2)} bpp/band`;
    document.getElementById("val-netcomp").textContent = `${(8.0 / b).toFixed(1)}x net`;
  });

  // Run Simulation
  document.getElementById("run-eval-btn").addEventListener("click", runLiveEvaluation);

  async function runLiveEvaluation() {
    const btn = document.getElementById("run-eval-btn");
    const status = document.getElementById("eval-status");
    const methods = Array.from(document.querySelectorAll("#methods-checkboxes input:checked")).map((i) => i.value);

    if (methods.length === 0) {
      status.textContent = "Select at least one method.";
      status.classList.add("error");
      return;
    }

    const body = {
      channel_case: document.getElementById("ctrl-channel").value,
      avg_snr_db: Number(snrSlider.value),
      target_bpp: Number(bppSlider.value),
      wavelet: document.getElementById("ctrl-wavelet").value,
      spectral_mode: document.getElementById("ctrl-spectral").value,
      max_dim: document.getElementById("ctrl-maxdim").value,
      seed: Number(document.getElementById("ctrl-seed").value || 42),
      methods,
    };

    if (state.inputMode === "preset") {
      const presetVal = document.getElementById("preset-select").value;
      if (!presetVal) {
        status.textContent = "No dataset loaded yet.";
        status.classList.add("error");
        return;
      }
      body.preset_name = presetVal;
    } else {
      if (!state.uploadedFile) {
        status.textContent = "Upload an image file first, or switch to Tested Datasets.";
        status.classList.add("error");
        return;
      }
      body.image_b64 = state.uploadedFile.b64;
      body.filename = state.uploadedFile.filename;
      body.file_bytes = state.uploadedFile.fileBytes;
    }

    btn.disabled = true;
    status.classList.remove("error");

    try {
      let data;
      if (state.backendMode === "api") {
        status.textContent = "Running simulation on local Python backend...";
        const resp = await fetch(apiUrl("/api/evaluate"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || `HTTP ${resp.status}`);
        }
      } else {
        if (state.inputMode === "preset") {
          const pInfo = state.presetsByName[body.preset_name];
          if (!pInfo || !pInfo.path) throw new Error("Missing preset dataset path.");
          status.textContent = `Fetching ${pInfo.name} dataset...`;
          const pResp = await fetch(repoAssetUrl(pInfo.path));
          if (!pResp.ok) throw new Error(`Could not load dataset file (${pInfo.path})`);
          const buf = await pResp.arrayBuffer();
          body.image_b64 = await arrayBufferToBase64(buf);
          body.filename = pInfo.path.split("/").pop();
          body.display_name = pInfo.name;
          body.file_bytes = buf.byteLength;
        }
        data = await runPyodideFunction("evaluate_json", body, (msg) => {
          status.textContent = msg;
        });
      }

      state.lastEvalResult = data;
      renderEvalOutput(data);
      status.textContent = `Done in ${data.total_elapsed_s}s (${data.results.length} methods).`;
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
      status.classList.add("error");
    } finally {
      btn.disabled = false;
    }
  }

  function renderEvalOutput(data) {
    const wrap = document.getElementById("eval-output");
    wrap.classList.remove("hidden");

    const info = data.image_info;
    const ch = data.channel_profile;
    document.getElementById("source-preview-img").src = data.original_preview_b64;
    document.getElementById("res-title").textContent = `${info.name} (${info.eval_shape.join("x")}, ${info.modality})`;
    document.getElementById("res-subtitle").textContent =
      `${ch.case_name} | Avg SNR: ${ch.avg_snr_db.toFixed(1)} dB | Raw BER: ${fmtBer(ch.avg_uncoded_ber)} | Spectral: ${info.spectral_mode_used} | Wavelet: ${info.wavelet} | ${data.total_elapsed_s}s`;

    const origDimStr = info.original_shape.join(" x ");
    const evalDimStr = info.eval_shape.join(" x ");
    const sizeBar = document.getElementById("size-summary-bar");
    sizeBar.innerHTML = `
      <span>Original Size: <strong>${origDimStr}</strong> (${fmtBytes(info.original_raw_bytes)} raw${info.upload_file_bytes ? `, file ${fmtBytes(info.upload_file_bytes)}` : ""})</span>
      <span>Final Image Size: <strong>${evalDimStr}</strong> (${fmtBytes(info.eval_raw_bytes)} raw)${info.was_resized ? " · Downsampled to Max Spatial Size" : " · Unchanged"}</span>
    `;

    const reconGrid = document.getElementById("recon-grid");
    const multiBandNote = info.bands >= 4 ? " (False-Color)" : "";
    const cards = [
      `
      <div class="recon-card">
        <img src="${data.original_preview_b64}" alt="Original" />
        <div class="recon-card-body">
          <h4>Reference${multiBandNote} <span class="badge badge-ok">Orig</span></h4>
          <div class="recon-stat-row"><span>Original Size</span><strong>${origDimStr} (${fmtBytes(info.original_raw_bytes)})</strong></div>
          <div class="recon-stat-row"><span>Eval Size</span><strong>${evalDimStr} (${fmtBytes(info.eval_raw_bytes)})</strong></div>
          <div class="recon-stat-row"><span>File Size</span><strong>${fmtBytes(info.upload_file_bytes)}</strong></div>
          <div class="recon-stat-row"><span>Raw / +Rc=1/2</span><strong>8.00 / 16.00 bpp</strong></div>
        </div>
      </div>`,
      ...data.results.map((r) => {
        const isProp = r.method.startsWith("jscc_uep");
        const badge = r.catastrophic_failure
          ? `<span class="badge badge-fail">COLLAPSE</span>`
          : isProp
          ? `<span class="badge badge-ok">UEP</span>`
          : `<span class="badge badge-warn">OK</span>`;
        const samRow =
          info.bands > 1
            ? `<div class="recon-stat-row"><span>SAM</span><strong>${fmtNum(r.sam_deg, 2)}&deg;</strong></div>`
            : "";
        const finalDim = r.recon_shape ? r.recon_shape.join("x") : evalDimStr;
        return `
        <div class="recon-card ${isProp ? "proposed" : ""} ${r.catastrophic_failure ? "collapsed" : ""}">
          <img src="${r.preview_b64}" alt="${escapeHtml(r.label)}" />
          <div class="recon-card-body">
            <h4>${escapeHtml(r.label)} ${badge}</h4>
            <div class="recon-stat-row"><span>Final Size</span><strong>${finalDim} · ${fmtBytes(r.channel_bytes)}</strong></div>
            <div class="recon-stat-row"><span>Src / Ch Stream</span><strong>${fmtBytes(r.source_bytes)} / ${fmtBytes(r.channel_bytes)}</strong></div>
            <div class="recon-stat-row"><span>PSNR / RMSE</span><strong>${fmtNum(r.psnr_db, 2)} dB / ${fmtNum(r.rmse, 2)}</strong></div>
            <div class="recon-stat-row"><span>SSIM</span><strong>${fmtNum(r.ssim, 4)}</strong></div>
            ${samRow}
            <div class="recon-stat-row"><span>Post-FEC BER</span><strong>${fmtBer(r.post_fec_ber)}</strong></div>
            <div class="recon-stat-row"><span>Eff. Rc / Rate</span><strong>${fmtNum(r.effective_fec_rate, 2)} / ${fmtNum(r.channel_bpp, 2)} bpp</strong></div>
          </div>
        </div>`;
      }),
    ];
    reconGrid.innerHTML = cards.join("");

    const tbody = document.getElementById("live-metrics-body");
    tbody.innerHTML = data.results
      .map((r) => {
        const statusBadge = r.catastrophic_failure
          ? `<span class="badge badge-fail">Collapse (&lt;15 dB)</span>`
          : `<span class="badge badge-ok">OK</span>`;
        const finalDim = r.recon_shape ? r.recon_shape.join("x") : evalDimStr;
        return `
        <tr class="${r.method === "jscc_uep_rcpc" ? "row-best" : r.catastrophic_failure ? "row-fail" : ""}">
          <td><strong>${escapeHtml(r.label)}</strong></td>
          <td class="num">${finalDim} (${fmtBytes(r.channel_bytes)})</td>
          <td class="num">${fmtNum(r.target_bpp, 2)}</td>
          <td class="num">${fmtNum(r.source_bpp, 3)}</td>
          <td class="num">${fmtNum(r.channel_bpp, 3)}</td>
          <td class="num"><strong>${fmtNum(r.effective_fec_rate, 2)}</strong></td>
          <td class="num">${fmtNum(r.net_compression_ratio, 1)}x</td>
          <td class="num">${fmtBer(r.raw_channel_ber)}</td>
          <td class="num">${fmtBer(r.post_fec_ber)}</td>
          <td class="num">${fmtNum(r.crc_drop_rate * 100, 1)}%</td>
          <td class="num">${fmtNum(r.rmse, 2)}</td>
          <td class="num"><strong>${fmtNum(r.psnr_db, 2)}</strong></td>
          <td class="num">${fmtNum(r.ssim, 4)}</td>
          <td class="num">${info.bands > 1 ? `${fmtNum(r.sam_deg, 2)}&deg;` : "-"}</td>
          <td class="status-cell">${statusBadge}</td>
        </tr>`;
      })
      .join("");

    renderOfdmChart(ch);
    renderKltAndTierTable(data);
    wrap.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderOfdmChart(ch) {
    const wrap = document.getElementById("ofdm-chart-wrap");
    const sc = ch.subcarrier_snrs_db;
    const wf = ch.waterfilling_snrs_db;
    const w = 580;
    const h = 230;
    const padL = 42;
    const padR = 14;
    const padT = 18;
    const padB = 28;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const yMin = -20;
    const yMax = 20;

    const toY = (v) => padT + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * plotH;
    const toX = (i) => padL + (i / Math.max(sc.length - 1, 1)) * plotW;

    const scPts = sc.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
    const wfPts = wf.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
    const yZero = toY(0).toFixed(1);

    const gridLines = [-15, -10, -5, 0, 5, 10, 15]
      .map((gv) => {
        const y = toY(gv).toFixed(1);
        return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="${gv === 0 ? "#a4a399" : "#ebeae4"}" stroke-dasharray="${gv === 0 ? "4,3" : "none"}" />
                <text x="${padL - 6}" y="${Number(y) + 3}" font-size="10" text-anchor="end" fill="#62625c">${gv}</text>`;
      })
      .join("");

    wrap.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="64-Subcarrier OFDM SNR Profile">
        ${gridLines}
        <polyline fill="none" stroke="#175c4b" stroke-width="2" points="${scPts}" />
        <polyline fill="none" stroke="#25537a" stroke-width="1.6" stroke-dasharray="5,3" points="${wfPts}" />
        <line x1="${padL}" y1="${yZero}" x2="${w - padR}" y2="${yZero}" stroke="#8c8b82" stroke-width="0.8" />
        <text x="${w / 2}" y="${h - 5}" font-size="10.5" text-anchor="middle" fill="#62625c">OFDM Subcarrier Index (k = 1..${sc.length})</text>
        <rect x="${padL + 10}" y="4" width="12" height="3" fill="#175c4b" />
        <text x="${padL + 26}" y="9" font-size="10" fill="#1c1c1a">Equal-Power Profile</text>
        <rect x="${padL + 145}" y="4" width="12" height="3" fill="#25537a" />
        <text x="${padL + 161}" y="9" font-size="10" fill="#1c1c1a">Water-Filling Power</text>
      </svg>`;
  }

  function renderKltAndTierTable(data) {
    const kltWrap = document.getElementById("klt-bars-wrap");
    if (data.klt_variance_pct && data.klt_variance_pct.length > 0) {
      const topBands = data.klt_variance_pct.slice(0, 8);
      kltWrap.innerHTML =
        `<div class="field-label">KLT Spectral Energy Compaction (%)</div>` +
        topBands
          .map(
            (pct, idx) => `
          <div class="klt-bar-row">
            <span class="klt-bar-label">PC${idx + 1}</span>
            <div class="klt-bar-track"><div class="klt-bar-fill" style="width:${Math.max(pct, 1)}%"></div></div>
            <span class="klt-bar-val">${pct.toFixed(1)}%</span>
          </div>`
          )
          .join("");
    } else {
      kltWrap.innerHTML = "";
    }

    const rcpcRes = data.results.find((r) => r.method === "jscc_uep_rcpc") || data.results.find((r) => r.tier_allocation && r.tier_allocation.length > 0);
    const tbody = document.getElementById("tier-alloc-body");
    if (!rcpcRes || !rcpcRes.tier_allocation || rcpcRes.tier_allocation.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Select JSCC-UEP (RCPC) or (LDPC) to inspect per-tier allocation.</td></tr>`;
      return;
    }

    tbody.innerHTML = rcpcRes.tier_allocation
      .map((t) => {
        const crcTag =
          t.crc_ok === null
            ? `<span class="muted-label">Pruned</span>`
            : t.crc_ok
            ? `<span class="badge badge-ok">PASS</span>`
            : `<span class="badge badge-fail">DROP</span>`;
        return `
        <tr>
          <td><code>${escapeHtml(t.name)}</code></td>
          <td class="num">${t.source_bits.toLocaleString()}</td>
          <td class="num">${t.channel_bits.toLocaleString()}</td>
          <td class="num"><strong>${escapeHtml(t.fec_rate)}</strong></td>
          <td class="num">${fmtNum(t.eff_snr_db, 2)} dB</td>
          <td class="num">${t.delta_d_mse.toLocaleString()}</td>
          <td>${crcTag}</td>
        </tr>`;
      })
      .join("");
  }

  document.getElementById("download-json-btn").addEventListener("click", () => {
    if (!state.lastEvalResult) return;
    const blob = new Blob([JSON.stringify(state.lastEvalResult, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `jscc_eval_${state.lastEvalResult.image_info.name}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // ---------------- Boot ----------------
  async function boot() {
    await detectBackendMode();
    hideConnectionBanner();
    try {
      await Promise.all([loadOverview(), loadMasterTable()]);
      if (state.backendMode === "static") {
        document.getElementById("eval-status").textContent = "Ready (browser Python engine loads automatically when you click Run Simulation).";
      }
    } catch (err) {
      showConnectionBanner(`Failed to load static or server benchmark data: ${err.message}`);
    }
  }

  boot();
})();

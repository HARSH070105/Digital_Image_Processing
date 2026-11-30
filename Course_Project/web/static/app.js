(() => {
  const state = {
    overview: null,
    masterRows: [],
    presetsByName: {},
    inputMode: "preset", // "preset" | "upload"
    uploadedFile: null,  // { filename, b64 }
    lastEvalResult: null,
    galleryFilter: "all",
  };

  function fmtBer(v) {
    if (v === null || v === undefined) return "-";
    if (v <= 0) return "0";
    if (v < 1e-4) return v.toExponential(1).replace("e-0", "e-");
    return v.toFixed(4);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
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
  document.getElementById("jump-to-table").addEventListener("click", () => {
    document.getElementById("master-table-section").scrollIntoView({ behavior: "smooth" });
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

  // ---------------- Overview, KPIs, Gallery, Presets ----------------
  async function loadOverview() {
    const resp = await fetch("/api/overview");
    const data = await resp.json();
    state.overview = data;

    const k = data.kpis;
    document.getElementById("kpi-fail").textContent = `${k.gray_0db_failure_rate.toFixed(1)}%`;
    document.getElementById("kpi-eep-fail").textContent = `${k.eep_0db_failure_rate.toFixed(1)}%`;
    document.getElementById("kpi-gain").textContent = `+${k.gray_0db_gain_over_eep.toFixed(2)} dB`;
    document.getElementById("kpi-psnr0").textContent = `${k.gray_0db_psnr.toFixed(2)} dB`;
    document.getElementById("kpi-ms-psnr").textContent = `${k.ms_psnr_range_db} dB`;
    document.getElementById("kpi-ms-sam").textContent = `${k.ms_10db_sam_deg.toFixed(2)}°`;
    document.getElementById("kpi-comp").textContent = k.net_compression_range;
    document.getElementById("kpi-comp-gain").textContent = `${k.post_fec_comp_gain_rmse.toFixed(2)}x`;

    if (!data.has_pdf_report) {
      document.getElementById("pdf-report-btn").classList.add("hidden");
    }

    populatePresetDropdown(data.presets);
    renderGallery();
  }

  function renderGallery() {
    if (!state.overview) return;
    const grid = document.getElementById("gallery-grid");
    const items = [
      ...state.overview.figures.map((f) => ({ ...f, url: `/results/figures/${f.file}` })),
      ...state.overview.visuals.map((v) => ({ ...v, url: `/results/visuals/${v.file}` })),
    ].filter((x) => state.galleryFilter === "all" || x.category === state.galleryFilter);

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
    const btn = e.target.closest(".pill");
    if (!btn) return;
    document.querySelectorAll("#gallery-filter-pills .pill").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    state.galleryFilter = btn.dataset.cat;
    renderGallery();
  });

  // ---------------- Master Table ----------------
  async function loadMasterTable() {
    const resp = await fetch("/api/master-table");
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
    tbody.innerHTML = filtered
      .map((r) => {
        const ch = r.channel_key === "case_a" ? "Case A" : "Case B";
        const eepCollapsed = Number(r.eep_psnr) < 15.0;
        const jsccBadge = Number(r.rcpc_psnr) >= Number(r.eep_psnr);
        return `
        <tr class="${jsccBadge ? "row-best" : ""}">
          <td><strong>${escapeHtml(r.modality)}</strong></td>
          <td>${ch}</td>
          <td class="num">${Number(r.target_bpp).toFixed(2)}</td>
          <td class="num">${Math.round(Number(r.avg_snr_db))} dB</td>
          <td class="num">${Number(r.rcpc_src_bpp).toFixed(2)}</td>
          <td class="num">${Number(r.rcpc_ch_bpp).toFixed(2)}</td>
          <td class="num"><strong>${Number(r.rcpc_eff_rc).toFixed(2)}</strong></td>
          <td class="num">${fmtBer(r.raw_ber)}</td>
          <td class="num">${fmtBer(r.rcpc_post_ber)}</td>
          <td class="num"><strong>${Number(r.rcpc_rmse).toFixed(2)} / ${Number(r.rcpc_psnr).toFixed(2)} dB</strong></td>
          <td class="num">${Number(r.ldpc_psnr).toFixed(2)} dB</td>
          <td class="num">${fmtBer(r.eep_post_ber)}</td>
          <td class="num" style="${eepCollapsed ? "color:#c94c32;font-weight:700;" : ""}">${Number(r.eep_rmse).toFixed(2)} / ${Number(r.eep_psnr).toFixed(2)} dB</td>
          <td class="num">${Number(r.wf_psnr).toFixed(2)} dB</td>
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
      grayscale: "BW Grayscale Benchmarks (C=1)",
      rgb: "Color RGB Benchmarks (C=3)",
      multispectral: "Multispectral Satellite Cubes (C=8, 16)",
    };

    sel.innerHTML = Object.entries(groups)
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

  function updateSourcePreviewFromPreset() {
    const name = document.getElementById("preset-select").value;
    const info = state.presetsByName[name];
    if (!info) return;
    const shp = info.shape ? info.shape.join(" x ") : "benchmark";
    document.getElementById("preset-meta").textContent = `${info.modality_label} · Shape: ${shp} · Source: ${info.source}`;
    if (state.inputMode === "preset") {
      document.getElementById("source-preview-img").src = `/api/dataset-preview/${encodeURIComponent(name)}`;
      document.getElementById("source-preview-title").textContent = `${name} (${shp})`;
      document.getElementById("source-preview-desc").textContent = info.description || info.path;
    }
  }

  document.getElementById("preset-select").addEventListener("change", updateSourcePreviewFromPreset);
  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setInputMode("preset");
      document.getElementById("preset-select").value = btn.dataset.preset;
      updateSourcePreviewFromPreset();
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
      document.getElementById("source-preview-title").textContent = "Awaiting image upload";
      document.getElementById("source-preview-desc").textContent = "Select or drop any .png, .jpg, .tif, .npy, .npz, or .mat file.";
    }
  }

  document.getElementById("mode-btn-preset").addEventListener("click", () => setInputMode("preset"));
  document.getElementById("mode-btn-upload").addEventListener("click", () => setInputMode("upload"));

  function showUploadPreview(fileObj) {
    const ext = fileObj.filename.split(".").pop().toLowerCase();
    document.getElementById("upload-meta").textContent = `Ready: ${fileObj.filename} (${fileObj.sizeLabel})`;
    document.getElementById("source-preview-title").textContent = fileObj.filename;
    document.getElementById("source-preview-desc").textContent = `Custom upload (${fileObj.sizeLabel}) — click Run Live JSCC Simulation to evaluate.`;
    if (["png", "jpg", "jpeg", "bmp"].includes(ext)) {
      document.getElementById("source-preview-img").src = fileObj.b64;
    } else {
      document.getElementById("source-preview-img").removeAttribute("src");
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.uploadedFile = {
        filename: file.name,
        b64: String(reader.result),
        sizeLabel: `${(file.size / 1024).toFixed(1)} KB`,
      };
      setInputMode("upload");
      showUploadPreview(state.uploadedFile);
    };
    reader.readAsDataURL(file);
  }

  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("file-input");
  fileInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));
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
      status.textContent = "Please select at least one method.";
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
      body.preset_name = document.getElementById("preset-select").value;
    } else {
      if (!state.uploadedFile) {
        status.textContent = "Please upload an image file first, or switch to a tested dataset.";
        status.classList.add("error");
        return;
      }
      body.image_b64 = state.uploadedFile.b64;
      body.filename = state.uploadedFile.filename;
    }

    btn.disabled = true;
    status.classList.remove("error");
    status.textContent = "Running JSCC-UEP optimization, FEC decoding, and baselines...";

    try {
      const resp = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || "Evaluation failed");
      }
      state.lastEvalResult = data;
      renderEvalOutput(data);
      status.textContent = `Completed in ${data.total_elapsed_s}s (${data.results.length} methods evaluated).`;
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
    document.getElementById("res-title").textContent = `Results for ${info.name} (${info.eval_shape.join("x")}, ${info.modality})`;
    document.getElementById("res-subtitle").textContent =
      `Channel: ${ch.case_name} | Avg SNR: ${ch.avg_snr_db.toFixed(1)} dB | Raw Uncoded BER: ${fmtBer(ch.avg_uncoded_ber)} | Spectral: ${info.spectral_mode_used} | Wavelet: ${info.wavelet} | Runtime: ${data.total_elapsed_s}s`;

    // Visual Cards
    const reconGrid = document.getElementById("recon-grid");
    const multiBandNote = info.bands >= 4 ? " (False-Color Preview)" : "";
    const cards = [
      `
      <div class="recon-card">
        <img src="${data.original_preview_b64}" alt="Original" />
        <div class="recon-card-body">
          <h4>Original Input${multiBandNote} <span class="badge badge-ok">Ref</span></h4>
          <div class="recon-stat-row"><span>Shape</span><strong>${info.eval_shape.join(" x ")}</strong></div>
          <div class="recon-stat-row"><span>Raw Storage</span><strong>8.00 bpp/band</strong></div>
          <div class="recon-stat-row"><span>Raw + Rc=1/2 FEC</span><strong>16.00 bpp/band</strong></div>
        </div>
      </div>`,
      ...data.results.map((r) => {
        const isProp = r.method.startsWith("jscc_uep");
        const badge = r.catastrophic_failure
          ? `<span class="badge badge-fail">COLLAPSE</span>`
          : isProp
          ? `<span class="badge badge-ok">UEP OK</span>`
          : `<span class="badge badge-warn">OK</span>`;
        const samRow =
          info.bands > 1
            ? `<div class="recon-stat-row"><span>SAM (&deg;)</span><strong>${r.sam_deg.toFixed(2)}&deg;</strong></div>`
            : "";
        return `
        <div class="recon-card ${isProp ? "proposed" : ""} ${r.catastrophic_failure ? "collapsed" : ""}">
          <img src="${r.preview_b64}" alt="${escapeHtml(r.label)}" />
          <div class="recon-card-body">
            <h4>${escapeHtml(r.label)} ${badge}</h4>
            <div class="recon-stat-row"><span>PSNR / RMSE</span><strong>${r.psnr_db.toFixed(2)} dB / ${r.rmse.toFixed(2)}</strong></div>
            <div class="recon-stat-row"><span>SSIM</span><strong>${r.ssim.toFixed(4)}</strong></div>
            ${samRow}
            <div class="recon-stat-row"><span>Post-FEC BER</span><strong>${fmtBer(r.post_fec_ber)}</strong></div>
            <div class="recon-stat-row"><span>Eff. FEC / Ch.</span><strong>${r.effective_fec_rate.toFixed(2)} / ${r.channel_bpp.toFixed(2)} bpp</strong></div>
          </div>
        </div>`;
      }),
    ];
    reconGrid.innerHTML = cards.join("");

    // Metrics Table
    const tbody = document.getElementById("live-metrics-body");
    tbody.innerHTML = data.results
      .map((r) => {
        const statusBadge = r.catastrophic_failure
          ? `<span class="badge badge-fail">Collapse (&lt;15 dB)</span>`
          : `<span class="badge badge-ok">Success</span>`;
        return `
        <tr class="${r.method === "jscc_uep_rcpc" ? "row-best" : r.catastrophic_failure ? "row-fail" : ""}">
          <td><strong>${escapeHtml(r.label)}</strong></td>
          <td class="num">${r.target_bpp.toFixed(2)}</td>
          <td class="num">${r.source_bpp.toFixed(3)}</td>
          <td class="num">${r.channel_bpp.toFixed(3)}</td>
          <td class="num"><strong>${r.effective_fec_rate.toFixed(2)}</strong></td>
          <td class="num">${r.net_compression_ratio.toFixed(1)}x</td>
          <td class="num">${fmtBer(r.raw_channel_ber)}</td>
          <td class="num">${fmtBer(r.post_fec_ber)}</td>
          <td class="num">${(r.crc_drop_rate * 100).toFixed(1)}%</td>
          <td class="num">${r.rmse.toFixed(2)}</td>
          <td class="num"><strong>${r.psnr_db.toFixed(2)}</strong></td>
          <td class="num">${r.ssim.toFixed(4)}</td>
          <td class="num">${info.bands > 1 ? `${r.sam_deg.toFixed(2)}&deg;` : "-"}</td>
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
        return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="${gv === 0 ? "#9ab" : "#e8eef4"}" stroke-dasharray="${gv === 0 ? "4,3" : "none"}" />
                <text x="${padL - 6}" y="${Number(y) + 3}" font-size="10" text-anchor="end" fill="#526273">${gv}</text>`;
      })
      .join("");

    wrap.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="64-Subcarrier OFDM SNR Profile">
        ${gridLines}
        <polyline fill="none" stroke="#0b6e4f" stroke-width="2.2" points="${scPts}" />
        <polyline fill="none" stroke="#2e86ab" stroke-width="1.8" stroke-dasharray="5,3" points="${wfPts}" />
        <line x1="${padL}" y1="${yZero}" x2="${w - padR}" y2="${yZero}" stroke="#8899aa" stroke-width="0.8" />
        <text x="${w / 2}" y="${h - 5}" font-size="10.5" text-anchor="middle" fill="#526273">OFDM Subcarrier Index (k = 1..${sc.length})</text>
        <rect x="${padL + 10}" y="4" width="12" height="3" fill="#0b6e4f" />
        <text x="${padL + 26}" y="9" font-size="10" fill="#14212e">Equal-Power Profile</text>
        <rect x="${padL + 145}" y="4" width="12" height="3" fill="#2e86ab" />
        <text x="${padL + 161}" y="9" font-size="10" fill="#14212e">Water-Filling Power</text>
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
      tbody.innerHTML = `<tr><td colspan="7" class="muted-label">Select JSCC-UEP (RCPC) or JSCC-UEP (LDPC) to inspect per-tier Lagrangian allocation.</td></tr>`;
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
          <td class="num">${t.eff_snr_db.toFixed(2)} dB</td>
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
  Promise.all([loadOverview(), loadMasterTable()]).catch((err) => {
    console.error("Failed to initialize workbench:", err);
  });
})();

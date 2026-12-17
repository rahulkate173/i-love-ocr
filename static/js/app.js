(() => {
  const FIELD_PALETTE = [
    "#E5322D",
    "#2563EB",
    "#D97706",
    "#0D9488",
    "#9333EA",
    "#DB2777",
  ];

  const state = {
    doc: null,
    currentPageIndex: 0,
    mode: "draw", // "draw" | "inspect"
    showDetected: true,
    fields: [], // { id, name, page, bbox: [nx0, ny0, nx1, ny1], color, text, confidence, method }
    selectedDetected: null,
    dragStart: null,
    dragCurrent: null,
    hoveredDetectedIdx: -1,
  };

  // Elements
  const dropzone = document.getElementById("dropzone");
  const dropzoneIdle = document.getElementById("dropzone-idle");
  const dropzoneLoading = document.getElementById("dropzone-loading");
  const loadingFilename = document.getElementById("loading-filename");
  const fileInput = document.getElementById("file-input");
  const selectFileBtn = document.getElementById("select-file-btn");
  const newFileBtn = document.getElementById("new-file-btn");
  const ocrModeSelect = document.getElementById("ocr-mode-select");
  const mergeBatchCheckbox = document.getElementById("merge-batch-checkbox");
  const errorBanner = document.getElementById("error-banner");
  const errorMessage = document.getElementById("error-message");
  const dismissErrorBtn = document.getElementById("dismiss-error-btn");

  const workspace = document.getElementById("workspace");
  const navDocLinks = document.querySelectorAll(".nav-requires-doc");

  // Summary
  const docExtBadge = document.getElementById("doc-ext-badge");
  const docFilename = document.getElementById("doc-filename");
  const docEngineMeta = document.getElementById("doc-engine-meta");
  const statPages = document.getElementById("stat-pages");
  const statMethods = document.getElementById("stat-methods");
  const statConfidence = document.getElementById("stat-confidence");
  const statTime = document.getElementById("stat-time");

  // Full text
  const tabCombined = document.getElementById("tab-combined");
  const tabPerPage = document.getElementById("tab-per-page");
  const viewCombined = document.getElementById("view-combined");
  const viewPerPage = document.getElementById("view-per-page");
  const fullTextOutput = document.getElementById("full-text-output");
  const copyTextBtn = document.getElementById("copy-text-btn");
  const downloadTxtBtn = document.getElementById("download-txt-btn");
  const downloadJsonBtn = document.getElementById("download-json-btn");
  const exportFormatSelect = document.getElementById("export-format-select");
  const exportFormatBtn = document.getElementById("export-format-btn");

  // Bbox section
  const prevPageBtn = document.getElementById("prev-page-btn");
  const nextPageBtn = document.getElementById("next-page-btn");
  const pageIndicator = document.getElementById("page-indicator");
  const modeDrawBtn = document.getElementById("mode-draw-btn");
  const modeInspectBtn = document.getElementById("mode-inspect-btn");
  const toggleDetectedBoxes = document.getElementById("toggle-detected-boxes");
  const detectedCountEl = document.getElementById("detected-count");
  const nextFieldNameInput = document.getElementById("next-field-name");
  const presetChips = document.querySelectorAll(".chip[data-preset]");
  const canvasInstruction = document.getElementById("canvas-instruction");
  const canvasCoords = document.getElementById("canvas-coords");

  const pagePreviewImg = document.getElementById("page-preview-img");
  const overlayCanvas = document.getElementById("bbox-overlay-canvas");
  const detectedInspector = document.getElementById("detected-inspector");
  const inspectorText = document.getElementById("inspector-text");
  const inspectorConf = document.getElementById("inspector-conf");
  const saveDetectedAsFieldBtn = document.getElementById("save-detected-as-field-btn");

  // Fields panel
  const fieldsCountEl = document.getElementById("fields-count");
  const fieldsEmpty = document.getElementById("fields-empty");
  const fieldsList = document.getElementById("fields-list");
  const clearFieldsBtn = document.getElementById("clear-fields-btn");
  const scrapeFieldsBtn = document.getElementById("scrape-fields-btn");
  const downloadAnnotatedBtn = document.getElementById("download-annotated-btn");
  const copyFieldsJsonBtn = document.getElementById("copy-fields-json-btn");
  const downloadFieldsJsonBtn = document.getElementById("download-fields-json-btn");
  const downloadFieldsCsvBtn = document.getElementById("download-fields-csv-btn");
  const annotatedPreviewCard = document.getElementById("annotated-preview-card");
  const annotatedPreviewImg = document.getElementById("annotated-preview-img");
  const annotatedPreviewDownload = document.getElementById("annotated-preview-download");

  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2600);
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
  }

  function setLoading(isLoading, filename = "") {
    if (isLoading) {
      loadingFilename.textContent = `Processing "${filename}"…`;
      dropzoneIdle.classList.add("hidden");
      dropzoneLoading.classList.remove("hidden");
    } else {
      dropzoneIdle.classList.remove("hidden");
      dropzoneLoading.classList.add("hidden");
    }
  }

  function downloadBlob(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function fileStem(name) {
    return (name || "document").replace(/\.[^.]+$/, "");
  }

  async function copyToClipboard(text, successMsg) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        showToast(successMsg);
        return;
      }
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      if (!ok) throw new Error("Clipboard copy blocked");
      showToast(successMsg);
    } catch (_err) {
      showError("Clipboard copy failed. Please copy the text manually.");
    }
  }

  // ---------------- Upload & OCR ----------------
  async function handleFilesUpload(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    hideError();
    const label =
      files.length === 1 ? files[0].name : `${files.length} files (${files[0].name}, …)`;
    setLoading(true, label);

    const formData = new FormData();
    if (files.length === 1) {
      formData.append("file", files[0]);
    } else {
      files.forEach((f) => formData.append("files", f));
    }
    formData.append("mode", ocrModeSelect ? ocrModeSelect.value : "standard");
    formData.append(
      "merge",
      mergeBatchCheckbox && !mergeBatchCheckbox.checked ? "false" : "true"
    );

    try {
      const resp = await fetch("/api/ocr", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Request failed (${resp.status})`);
      }
      loadDocumentResult(data);
      const batchNote = data.batch_count > 1 ? ` across ${data.batch_count} files` : "";
      showToast(`Extracted ${data.summary.total_pages} page(s)${batchNote} in ${data.total_seconds}s`);
    } catch (err) {
      showError(err.message || "Failed to process file.");
    } finally {
      setLoading(false);
    }
  }

  function loadDocumentResult(data) {
    state.doc = data;
    state.currentPageIndex = 0;
    state.fields = [];
    state.selectedDetected = null;
    state.hoveredDetectedIdx = -1;
    annotatedPreviewCard.classList.add("hidden");
    detectedInspector.classList.add("hidden");

    workspace.classList.remove("hidden");
    newFileBtn.classList.remove("hidden");
    navDocLinks.forEach((el) => el.classList.remove("hidden"));

    // Summary
    const ext = (data.file_name.split(".").pop() || "PDF").toUpperCase();
    docExtBadge.textContent = ext;
    docFilename.textContent = data.file_name;
    docEngineMeta.textContent = `${data.engine} • ${data.device}`;
    statPages.textContent = String(data.summary.total_pages);
    statMethods.textContent = `${data.summary.ocr_pages} OCR / ${data.summary.text_layer_pages} Digital`;
    statConfidence.textContent =
      data.summary.mean_confidence != null
        ? `${Math.round(data.summary.mean_confidence * 100)}%`
        : "100% (Digital)";
    statTime.textContent = `${data.total_seconds}s`;

    // Full text
    fullTextOutput.value = data.full_text || "(No text detected)";
    renderPerPageText(data.pages || []);

    // Render page 1 in bbox viewer
    renderCurrentPage();
    renderFieldsList();

    workspace.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderPerPageText(pages) {
    viewPerPage.innerHTML = "";
    pages.forEach((p) => {
      const card = document.createElement("div");
      card.className = "page-text-card";

      const head = document.createElement("div");
      head.className = "page-text-head";
      const confStr = p.confidence != null ? ` • conf ${Math.round(p.confidence * 100)}%` : "";
      const methodKey = escapeHtml(p.method || "ocr");
      const methodLabel = escapeHtml(String(p.method || "ocr").replace("_", " "));
      const srcStr = p.source_file ? ` <span style="color: var(--text-muted)">(${escapeHtml(p.source_file)})</span>` : "";
      head.innerHTML = `
        <div>
          <strong>Page ${p.page}</strong>${srcStr}
          <span class="method-badge method-${methodKey}">${methodLabel}</span>
        </div>
        <span style="color: var(--text-muted)">
          ${p.n_chars} chars${confStr} • ${Math.round(p.seconds * 1000)} ms (${escapeHtml(p.reason)})
        </span>
      `;

      const pre = document.createElement("pre");
      pre.className = "page-text-pre";
      pre.textContent = p.text || "(Blank page or no text detected)";

      card.appendChild(head);
      card.appendChild(pre);
      viewPerPage.appendChild(card);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------- Bounding Box Canvas ----------------
  function getCurrentPage() {
    if (!state.doc || !state.doc.pages || !state.doc.pages.length) return null;
    return state.doc.pages[state.currentPageIndex];
  }

  function renderCurrentPage() {
    const page = getCurrentPage();
    state.selectedDetected = null;
    state.hoveredDetectedIdx = -1;
    detectedInspector.classList.add("hidden");
    annotatedPreviewCard.classList.add("hidden");

    if (!page) {
      pageIndicator.textContent = "Page 0 / 0";
      prevPageBtn.disabled = true;
      nextPageBtn.disabled = true;
      detectedCountEl.textContent = "0";
      pagePreviewImg.removeAttribute("src");
      const ctx = overlayCanvas.getContext("2d");
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      return;
    }

    const total = state.doc.pages.length;
    pageIndicator.textContent = `Page ${page.page} / ${total}`;
    prevPageBtn.disabled = state.currentPageIndex === 0;
    nextPageBtn.disabled = state.currentPageIndex >= total - 1;
    detectedCountEl.textContent = String((page.elements || []).length);

    pagePreviewImg.onload = () => {
      syncOverlaySize();
      drawOverlay();
    };
    pagePreviewImg.src = page.preview_url;
  }

  function syncOverlaySize() {
    const w = pagePreviewImg.clientWidth;
    const h = pagePreviewImg.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    overlayCanvas.width = Math.round(w * dpr);
    overlayCanvas.height = Math.round(h * dpr);
    overlayCanvas._logicalWidth = w;
    overlayCanvas._logicalHeight = h;
    const ctx = overlayCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawOverlay() {
    const page = getCurrentPage();
    if (!page) return;
    const ctx = overlayCanvas.getContext("2d");
    const w = overlayCanvas._logicalWidth || overlayCanvas.width;
    const h = overlayCanvas._logicalHeight || overlayCanvas.height;
    ctx.clearRect(0, 0, w, h);

    // 1. Detected OCR / text-layer boxes
    if (state.showDetected && Array.isArray(page.elements)) {
      page.elements.forEach((el, idx) => {
        const [nx0, ny0, nx1, ny1] = el.bbox;
        const x = nx0 * w;
        const y = ny0 * h;
        const bw = Math.max((nx1 - nx0) * w, 2);
        const bh = Math.max((ny1 - ny0) * h, 2);
        const isHovered = idx === state.hoveredDetectedIdx;
        const isSelected = state.selectedDetected && state.selectedDetected._idx === idx;

        ctx.fillStyle = isSelected
          ? "rgba(15, 157, 88, 0.28)"
          : isHovered
          ? "rgba(15, 157, 88, 0.18)"
          : "rgba(15, 157, 88, 0.08)";
        ctx.fillRect(x, y, bw, bh);

        ctx.strokeStyle = isSelected || isHovered ? "#0B7A43" : "rgba(15, 157, 88, 0.68)";
        ctx.lineWidth = isSelected || isHovered ? 2 : 1;
        ctx.strokeRect(x, y, bw, bh);
      });
    }

    // 2. User-defined field bounding boxes on current page
    const pageFields = state.fields.filter((f) => f.page === page.page);
    pageFields.forEach((f) => {
      const [nx0, ny0, nx1, ny1] = f.bbox;
      const x = nx0 * w;
      const y = ny0 * h;
      const bw = Math.max((nx1 - nx0) * w, 4);
      const bh = Math.max((ny1 - ny0) * h, 4);

      ctx.fillStyle = hexToRgba(f.color, 0.14);
      ctx.fillRect(x, y, bw, bh);

      ctx.strokeStyle = f.color;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(x, y, bw, bh);

      // Pill label
      const label = f.name;
      ctx.font = "600 11px Inter, sans-serif";
      const tw = ctx.measureText(label).width;
      const pillW = tw + 12;
      const pillH = 18;
      const py = y - pillH >= 0 ? y - pillH : y;

      ctx.fillStyle = f.color;
      ctx.fillRect(x, py, pillW, pillH);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, x + 6, py + 12.5);
    });

    // 3. Active rubber-band drag box
    if (state.dragStart && state.dragCurrent) {
      const x0 = Math.min(state.dragStart.x, state.dragCurrent.x) * w;
      const y0 = Math.min(state.dragStart.y, state.dragCurrent.y) * h;
      const bw = Math.abs(state.dragCurrent.x - state.dragStart.x) * w;
      const bh = Math.abs(state.dragCurrent.y - state.dragStart.y) * h;

      ctx.fillStyle = "rgba(229, 50, 45, 0.16)";
      ctx.fillRect(x0, y0, bw, bh);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#E5322D";
      ctx.lineWidth = 2;
      ctx.strokeRect(x0, y0, bw, bh);
      ctx.setLineDash([]);
    }
  }

  function hexToRgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function getNormPoint(evt) {
    const rect = overlayCanvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
    return { x: nx, y: ny };
  }

  function findDetectedAt(pt) {
    const page = getCurrentPage();
    if (!page || !page.elements) return -1;
    for (let i = page.elements.length - 1; i >= 0; i--) {
      const [x0, y0, x1, y1] = page.elements[i].bbox;
      if (pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1) {
        return i;
      }
    }
    return -1;
  }

  overlayCanvas.addEventListener("pointerdown", (evt) => {
    const page = getCurrentPage();
    if (!page) return;
    const pt = getNormPoint(evt);

    if (state.mode === "inspect") {
      const idx = findDetectedAt(pt);
      if (idx >= 0) {
        const el = page.elements[idx];
        state.selectedDetected = { ...el, _idx: idx };
        inspectorText.textContent = el.text;
        inspectorConf.textContent =
          el.confidence != null ? `(${Math.round(el.confidence * 100)}% conf)` : "(Digital text)";
        detectedInspector.classList.remove("hidden");
      } else {
        state.selectedDetected = null;
        detectedInspector.classList.add("hidden");
      }
      drawOverlay();
      return;
    }

    overlayCanvas.setPointerCapture(evt.pointerId);
    state.dragStart = pt;
    state.dragCurrent = pt;
    drawOverlay();
  });

  overlayCanvas.addEventListener("pointermove", (evt) => {
    const pt = getNormPoint(evt);
    canvasCoords.textContent = `x: ${pt.x.toFixed(2)}, y: ${pt.y.toFixed(2)}`;

    if (state.mode === "draw" && state.dragStart) {
      state.dragCurrent = pt;
      drawOverlay();
      return;
    }

    if (state.showDetected) {
      const idx = findDetectedAt(pt);
      if (idx !== state.hoveredDetectedIdx) {
        state.hoveredDetectedIdx = idx;
        overlayCanvas.style.cursor =
          state.mode === "inspect" ? (idx >= 0 ? "pointer" : "default") : "crosshair";
        drawOverlay();
      }
    }
  });

  overlayCanvas.addEventListener("pointerup", (evt) => {
    if (state.mode !== "draw" || !state.dragStart) return;
    const pt = getNormPoint(evt);
    const x0 = Math.min(state.dragStart.x, pt.x);
    const y0 = Math.min(state.dragStart.y, pt.y);
    const x1 = Math.max(state.dragStart.x, pt.x);
    const y1 = Math.max(state.dragStart.y, pt.y);

    state.dragStart = null;
    state.dragCurrent = null;

    // Ignore tiny accidental clicks; check if user clicked a detected box
    if (x1 - x0 < 0.012 || y1 - y0 < 0.01) {
      const idx = findDetectedAt(pt);
      if (idx >= 0 && state.showDetected) {
        const el = getCurrentPage().elements[idx];
        state.selectedDetected = { ...el, _idx: idx };
        inspectorText.textContent = el.text;
        inspectorConf.textContent =
          el.confidence != null ? `(${Math.round(el.confidence * 100)}% conf)` : "(Digital text)";
        detectedInspector.classList.remove("hidden");
      }
      drawOverlay();
      return;
    }

    const name = (nextFieldNameInput.value || "").trim() || `field_${state.fields.length + 1}`;
    addField(name, [x0, y0, x1, y1], "", null);
    scrapeAllFields();
  });

  overlayCanvas.addEventListener("pointercancel", () => {
    if (state.dragStart) {
      state.dragStart = null;
      state.dragCurrent = null;
      drawOverlay();
    }
  });

  function uniqueFieldName(baseName, pageNo) {
    const existing = new Set(
      state.fields.filter((f) => f.page === pageNo).map((f) => f.name)
    );
    if (!existing.has(baseName)) return baseName;
    let idx = 2;
    while (existing.has(`${baseName}_${idx}`)) idx += 1;
    return `${baseName}_${idx}`;
  }

  function addField(name, bbox, text = "", confidence = null) {
    const page = getCurrentPage();
    if (!page) return;
    const finalName = uniqueFieldName(name, page.page);
    const color = FIELD_PALETTE[state.fields.length % FIELD_PALETTE.length];
    const id = `field-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    state.fields.push({
      id,
      name: finalName,
      page: page.page,
      bbox: bbox.map((v) => Number(v.toFixed(5))),
      color,
      text,
      confidence,
      method: text ? "detected" : "pending",
    });

    // Advance default next field name nicely
    if (nextFieldNameInput.value === name && /^field_\d+$/.test(name)) {
      nextFieldNameInput.value = `field_${state.fields.length + 1}`;
    }

    renderFieldsList();
    drawOverlay();
  }

  function renderFieldsList() {
    const count = state.fields.length;
    fieldsCountEl.textContent = String(count);
    fieldsEmpty.classList.toggle("hidden", count > 0);

    const hasFields = count > 0;
    scrapeFieldsBtn.disabled = !hasFields;
    downloadAnnotatedBtn.disabled = !hasFields && !state.showDetected;
    copyFieldsJsonBtn.disabled = !hasFields;
    downloadFieldsJsonBtn.disabled = !hasFields;
    downloadFieldsCsvBtn.disabled = !hasFields;

    fieldsList.innerHTML = "";
    state.fields.forEach((f) => {
      const li = document.createElement("li");
      li.className = "field-item";

      const confTxt =
        f.confidence != null ? `conf ${Math.round(f.confidence * 100)}%` : f.method || "pending";

      li.innerHTML = `
        <div class="field-item-top">
          <div class="field-name-wrap">
            <span class="color-swatch" style="background:${f.color}"></span>
            <input type="text" class="field-name-input" value="${escapeHtml(f.name)}" aria-label="Field name" />
          </div>
          <button type="button" class="icon-btn" title="Jump to page" aria-label="Page ${f.page}">P${f.page}</button>
          <button type="button" class="icon-btn delete-field-btn" title="Remove field" aria-label="Remove ${escapeHtml(f.name)}">&times;</button>
        </div>
        <div class="field-meta-row">
          <span>[${f.bbox.map((v) => v.toFixed(2)).join(", ")}]</span>
          <span>${escapeHtml(confTxt)}</span>
        </div>
        <textarea class="field-value-input" rows="2" placeholder="Click 'Scrape Fields' to extract…" aria-label="Scraped value for ${escapeHtml(f.name)}"></textarea>
      `;

      const nameInput = li.querySelector(".field-name-input");
      const valInput = li.querySelector(".field-value-input");
      valInput.value = f.text || "";

      nameInput.addEventListener("input", (e) => {
        f.name = e.target.value;
        drawOverlay();
      });

      valInput.addEventListener("input", (e) => {
        f.text = e.target.value;
      });

      li.querySelector(".delete-field-btn").addEventListener("click", () => {
        state.fields = state.fields.filter((item) => item.id !== f.id);
        renderFieldsList();
        drawOverlay();
      });

      li.querySelector("[title='Jump to page']").addEventListener("click", () => {
        const targetIdx = state.doc.pages.findIndex((p) => p.page === f.page);
        if (targetIdx >= 0 && targetIdx !== state.currentPageIndex) {
          state.currentPageIndex = targetIdx;
          renderCurrentPage();
        }
      });

      fieldsList.appendChild(li);
    });
  }

  async function scrapeFieldsForPage(pageObj, targetFields) {
    const resp = await fetch("/api/scrape-fields", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        page_image: pageObj.preview_url,
        page_method: pageObj.method,
        elements: pageObj.elements || [],
        fields: targetFields.map((f) => ({
          id: f.id,
          name: f.name,
          bbox: f.bbox,
        })),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Field scraping failed");
    }
    return data.fields || [];
  }

  async function scrapeAllFields() {
    if (!state.doc || !state.fields.length) {
      showToast("Draw or add at least one field first.");
      return;
    }

    scrapeFieldsBtn.disabled = true;
    scrapeFieldsBtn.textContent = "Scraping…";

    try {
      const pageGroups = new Map();
      state.fields.forEach((f) => {
        if (!pageGroups.has(f.page)) pageGroups.set(f.page, []);
        pageGroups.get(f.page).push(f);
      });

      let totalScraped = 0;
      for (const [pageNo, groupFields] of pageGroups.entries()) {
        const pageObj = state.doc.pages.find((p) => p.page === pageNo);
        if (!pageObj) continue;
        const results = await scrapeFieldsForPage(pageObj, groupFields);
        const byId = new Map(results.map((item) => [item.id, item]));
        state.fields.forEach((f) => {
          const updated = byId.get(f.id);
          if (updated) {
            f.text = updated.text || "";
            f.confidence = updated.confidence;
            f.method = updated.method;
            totalScraped += 1;
          }
        });
      }

      renderFieldsList();
      renderAnnotatedImagePreview(false);
      showToast(`Scraped ${totalScraped} field(s) via obliq-ocr`);
    } catch (err) {
      showError(err.message || "Failed to scrape fields.");
    } finally {
      scrapeFieldsBtn.disabled = state.fields.length === 0;
      scrapeFieldsBtn.textContent = "Scrape Fields";
    }
  }

  function renderAnnotatedImagePreview(triggerDownload) {
    const page = getCurrentPage();
    if (!page || !pagePreviewImg.naturalWidth) return;

    const offscreen = document.createElement("canvas");
    const w = pagePreviewImg.naturalWidth;
    const h = pagePreviewImg.naturalHeight;
    offscreen.width = w;
    offscreen.height = h;
    const ctx = offscreen.getContext("2d");

    ctx.drawImage(pagePreviewImg, 0, 0, w, h);

    if (state.showDetected && Array.isArray(page.elements)) {
      page.elements.forEach((el) => {
        const [nx0, ny0, nx1, ny1] = el.bbox;
        ctx.fillStyle = "rgba(15, 157, 88, 0.08)";
        ctx.fillRect(nx0 * w, ny0 * h, (nx1 - nx0) * w, (ny1 - ny0) * h);
        ctx.strokeStyle = "rgba(15, 157, 88, 0.65)";
        ctx.lineWidth = Math.max(1, Math.round(w / 700));
        ctx.strokeRect(nx0 * w, ny0 * h, (nx1 - nx0) * w, (ny1 - ny0) * h);
      });
    }

    const pageFields = state.fields.filter((f) => f.page === page.page);
    const fontSize = Math.max(13, Math.round(w / 68));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;

    pageFields.forEach((f) => {
      const [nx0, ny0, nx1, ny1] = f.bbox;
      const x = nx0 * w;
      const y = ny0 * h;
      const bw = Math.max((nx1 - nx0) * w, 4);
      const bh = Math.max((ny1 - ny0) * h, 4);

      ctx.fillStyle = hexToRgba(f.color, 0.14);
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeStyle = f.color;
      ctx.lineWidth = Math.max(2.5, Math.round(w / 360));
      ctx.strokeRect(x, y, bw, bh);

      const previewVal = f.text ? `: ${f.text.replace(/\s+/g, " ").slice(0, 32)}` : "";
      const label = `${f.name}${previewVal}`;
      const tw = ctx.measureText(label).width;
      const pillH = fontSize + 10;
      const pillW = tw + 14;
      const py = y - pillH >= 0 ? y - pillH : y;

      ctx.fillStyle = f.color;
      ctx.fillRect(x, py, pillW, pillH);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, x + 7, py + fontSize + 2);
    });

    const dataUrl = offscreen.toDataURL("image/png");
    const outName = `${fileStem(state.doc.file_name)}_page${page.page}_annotated.png`;

    annotatedPreviewImg.src = dataUrl;
    annotatedPreviewDownload.href = dataUrl;
    annotatedPreviewDownload.download = outName;
    annotatedPreviewCard.classList.remove("hidden");

    if (triggerDownload) {
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = outName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      showToast(`Downloaded ${outName}`);
    }
  }

  function buildFieldsExportObject() {
    return {
      file_name: state.doc ? state.doc.file_name : "",
      engine: state.doc ? state.doc.engine : "obliq-ocr",
      fields: state.fields.map((f) => ({
        name: f.name,
        page: f.page,
        bbox: f.bbox,
        text: f.text,
        confidence: f.confidence,
        method: f.method,
      })),
    };
  }

  function buildFieldsCsv() {
    const header = ["name", "page", "x0", "y0", "x1", "y1", "text", "confidence", "method"];
    const escapeCsv = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
    const rows = state.fields.map((f) =>
      [
        f.name,
        f.page,
        f.bbox[0],
        f.bbox[1],
        f.bbox[2],
        f.bbox[3],
        f.text,
        f.confidence ?? "",
        f.method ?? "",
      ]
        .map(escapeCsv)
        .join(",")
    );
    return [header.join(","), ...rows].join("\n");
  }

  // ---------------- Event Wiring ----------------
  selectFileBtn.addEventListener("click", () => fileInput.click());
  newFileBtn.addEventListener("click", () => {
    fileInput.value = "";
    fileInput.click();
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length) {
      handleFilesUpload(e.target.files);
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length) handleFilesUpload(files);
  });

  dismissErrorBtn.addEventListener("click", hideError);

  // Text view tabs
  tabCombined.addEventListener("click", () => {
    tabCombined.classList.add("active");
    tabPerPage.classList.remove("active");
    tabCombined.setAttribute("aria-selected", "true");
    tabPerPage.setAttribute("aria-selected", "false");
    viewCombined.classList.remove("hidden");
    viewPerPage.classList.add("hidden");
  });

  tabPerPage.addEventListener("click", () => {
    tabPerPage.classList.add("active");
    tabCombined.classList.remove("active");
    tabPerPage.setAttribute("aria-selected", "true");
    tabCombined.setAttribute("aria-selected", "false");
    viewPerPage.classList.remove("hidden");
    viewCombined.classList.add("hidden");
  });

  copyTextBtn.addEventListener("click", async () => {
    if (!state.doc) return;
    await copyToClipboard(state.doc.full_text || "", "Full scraped text copied to clipboard");
  });

  downloadTxtBtn.addEventListener("click", () => {
    if (!state.doc) return;
    downloadBlob(
      state.doc.full_text || "",
      `${fileStem(state.doc.file_name)}.txt`,
      "text/plain;charset=utf-8"
    );
  });

  downloadJsonBtn.addEventListener("click", () => {
    if (!state.doc) return;
    const exportObj = {
      source: state.doc.file_name,
      engine: state.doc.engine,
      device: state.doc.device,
      summary: state.doc.summary,
      pages: (state.doc.pages || []).map((p) => ({
        page: p.page,
        source_file: p.source_file,
        method: p.method,
        reason: p.reason,
        text: p.text,
        n_chars: p.n_chars,
        confidence: p.confidence,
        seconds: p.seconds,
        layout: p.layout,
      })),
    };
    downloadBlob(
      JSON.stringify(exportObj, null, 2),
      `${fileStem(state.doc.file_name)}.json`,
      "application/json;charset=utf-8"
    );
  });

  exportFormatBtn.addEventListener("click", async () => {
    if (!state.doc) return;
    const fmt = exportFormatSelect.value;
    exportFormatBtn.disabled = true;
    const prevLabel = exportFormatBtn.textContent;
    exportFormatBtn.textContent = "Exporting…";

    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format: fmt,
          file_name: state.doc.file_name,
          engine: state.doc.engine,
          device: state.doc.device,
          full_text: state.doc.full_text,
          summary: state.doc.summary,
          pages: state.doc.pages,
        }),
      });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `Export failed (${resp.status})`);
      }
      const blob = await resp.blob();
      const suffix = fmt === "pdf" ? "_searchable.pdf" : `.${fmt}`;
      const filename = `${fileStem(state.doc.file_name)}${suffix}`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Exported ${filename}`);
    } catch (err) {
      showError(err.message || "Export failed.");
    } finally {
      exportFormatBtn.disabled = false;
      exportFormatBtn.textContent = prevLabel;
    }
  });

  // Page navigation
  prevPageBtn.addEventListener("click", () => {
    if (state.currentPageIndex > 0) {
      state.currentPageIndex -= 1;
      renderCurrentPage();
    }
  });

  nextPageBtn.addEventListener("click", () => {
    if (state.doc && state.currentPageIndex < state.doc.pages.length - 1) {
      state.currentPageIndex += 1;
      renderCurrentPage();
    }
  });

  // Mode controls
  function setMode(mode) {
    state.mode = mode;
    modeDrawBtn.classList.toggle("active", mode === "draw");
    modeInspectBtn.classList.toggle("active", mode === "inspect");
    overlayCanvas.style.cursor = mode === "draw" ? "crosshair" : "pointer";
    const fieldName = nextFieldNameInput.value.trim() || "field";
    canvasInstruction.innerHTML =
      mode === "draw"
        ? `Drag directly on the document image to draw a bounding box for <strong>${escapeHtml(fieldName)}</strong>.`
        : "Click any green detected <code>obliq-ocr</code> bounding box to inspect and add it as a field.";
  }

  modeDrawBtn.addEventListener("click", () => setMode("draw"));
  modeInspectBtn.addEventListener("click", () => setMode("inspect"));

  nextFieldNameInput.addEventListener("input", () => {
    if (state.mode === "draw") setMode("draw");
  });

  presetChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      nextFieldNameInput.value = chip.dataset.preset || "field";
      setMode("draw");
      nextFieldNameInput.focus();
    });
  });

  toggleDetectedBoxes.addEventListener("change", (e) => {
    state.showDetected = e.target.checked;
    downloadAnnotatedBtn.disabled = state.fields.length === 0 && !state.showDetected;
    drawOverlay();
  });

  saveDetectedAsFieldBtn.addEventListener("click", () => {
    if (!state.selectedDetected) return;
    const name = (nextFieldNameInput.value || "").trim() || `field_${state.fields.length + 1}`;
    addField(
      name,
      state.selectedDetected.bbox,
      state.selectedDetected.text,
      state.selectedDetected.confidence
    );
    showToast(`Added "${name}" from detected box`);
  });

  clearFieldsBtn.addEventListener("click", () => {
    state.fields = [];
    annotatedPreviewCard.classList.add("hidden");
    renderFieldsList();
    drawOverlay();
  });

  scrapeFieldsBtn.addEventListener("click", scrapeAllFields);

  downloadAnnotatedBtn.addEventListener("click", () => {
    renderAnnotatedImagePreview(true);
  });

  copyFieldsJsonBtn.addEventListener("click", async () => {
    await copyToClipboard(
      JSON.stringify(buildFieldsExportObject(), null, 2),
      "Fields JSON copied to clipboard"
    );
  });

  downloadFieldsJsonBtn.addEventListener("click", () => {
    if (!state.doc) return;
    downloadBlob(
      JSON.stringify(buildFieldsExportObject(), null, 2),
      `${fileStem(state.doc.file_name)}_fields.json`,
      "application/json;charset=utf-8"
    );
  });

  downloadFieldsCsvBtn.addEventListener("click", () => {
    if (!state.doc) return;
    downloadBlob(
      buildFieldsCsv(),
      `${fileStem(state.doc.file_name)}_fields.csv`,
      "text/csv;charset=utf-8"
    );
  });

  window.addEventListener("resize", () => {
    if (state.doc) {
      syncOverlaySize();
      drawOverlay();
    }
  });
})();

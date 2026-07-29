/* ================================================================
   app/static/js/app.js
   ----------------------------------------------------------------
   Client-side logic for the LeafScan EDM demo.

   Responsibilities:
     - Drag-and-drop / click-to-browse image selection + preview
     - POST /predict with a 30s timeout; on ANY failure (timeout,
       network error, non-2xx, missing weights) auto-falls back to
       GET /precomputed/<case_id> and shows the amber "Demo mode" banner
       (Gap 3 fix — fallback is entirely client-driven, per app.py's
       docstring, so the server never needs to guess when to fall back)
     - Renders heatmap as a canvas overlay on top of the uploaded image,
       driven by hot_regions bounding boxes (server does not currently
       ship a pre-rendered heatmap image over JSON, only hot_regions +
       an optional heatmap_path — we render client-side from hot_regions
       so the demo works even when heatmap_path is null, e.g. for
       precomputed/fallback cases)
     - Populates diagnosis card, confidence badge, runner-up chips,
       why-accordion (symptom + differential text), treatment panel
     - Wires the opacity slider to the canvas overlay alpha
     - Never hides the treatment disclaimer (Gap 4 fix — untouched by JS)
   ================================================================ */

(() => {
  "use strict";

  // ----------------------------------------------------------------
  // Config
  // ----------------------------------------------------------------
  const PREDICT_TIMEOUT_MS = 30_000;
  const FALLBACK_CASE_IDS = ["demo1", "demo2", "demo3"];
  const HEATMAP_COLOR = [57, 255, 110]; // matches --phosphor

  // ----------------------------------------------------------------
  // Element references
  // ----------------------------------------------------------------
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const dropIdle = document.getElementById("drop-idle");
  const dropPreview = document.getElementById("drop-preview");
  const previewImg = document.getElementById("preview-img");
  const previewClear = document.getElementById("preview-clear");
  const scanLine = document.getElementById("scan-line");

  const analyseBtn = document.getElementById("analyse-btn");
  const analyseBtnText = analyseBtn.querySelector(".analyse-btn-text");
  const analyseBtnSpinner = analyseBtn.querySelector(".analyse-btn-spinner");

  const demoBanner = document.getElementById("demo-banner");

  const resultsSection = document.getElementById("results-section");
  const resultDisplayName = document.getElementById("result-display-name");
  const resultPathogen = document.getElementById("result-pathogen");
  const confidenceBadge = document.getElementById("confidence-badge");
  const confidenceValue = document.getElementById("confidence-value");
  const confidenceWarning = document.getElementById("confidence-warning");
  const warningText = document.getElementById("warning-text");
  const runnerUpBar = document.getElementById("runner-up-bar");

  const resultOriginal = document.getElementById("result-original");
  const heatmapCanvas = document.getElementById("heatmap-canvas");
  const opacitySlider = document.getElementById("opacity-slider");

  const symptomDescriptionEl = document.getElementById("symptom-description");
  const differentialReasoningEl = document.getElementById("differential-reasoning");

  const treatmentChemical = document.getElementById("treatment-chemical");
  const treatmentCultural = document.getElementById("treatment-cultural");
  const treatmentNotes = document.getElementById("treatment-notes");

  const resetBtn = document.getElementById("reset-btn");

  // ----------------------------------------------------------------
  // State
  // ----------------------------------------------------------------
  let selectedFile = null;
  let lastExplanation = null;
  let heatmapOpacity = 0.5;

  // ================================================================
  // File selection: drag & drop + click-to-browse
  // ================================================================

  function isValidImageFile(file) {
    return file && /^image\/(jpeg|png|webp|bmp)$/.test(file.type);
  }

  function selectFile(file) {
    if (!isValidImageFile(file)) return;
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      dropIdle.hidden = true;
      dropPreview.hidden = false;
      analyseBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  dropZone.addEventListener("click", () => {
    if (dropPreview.hidden) fileInput.click();
  });

  dropZone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && dropPreview.hidden) {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) selectFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) selectFile(file);
  });

  previewClear.addEventListener("click", (e) => {
    e.stopPropagation();
    resetUpload();
  });

  function resetUpload() {
    selectedFile = null;
    fileInput.value = "";
    previewImg.src = "";
    dropIdle.hidden = false;
    dropPreview.hidden = true;
    analyseBtn.disabled = true;
    scanLine.classList.remove("active");
  }

  // ================================================================
  // Analyse button → /predict with timeout + fallback
  // ================================================================

  function setLoading(isLoading) {
    analyseBtn.disabled = isLoading;
    analyseBtnSpinner.hidden = !isLoading;
    analyseBtnText.textContent = isLoading ? "Analysing…" : "Analyse leaf";
    scanLine.classList.toggle("active", isLoading);
  }

  async function fetchWithTimeout(url, options, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      return response;
    } finally {
      clearTimeout(timer);
    }
  }

  function pickFallbackCaseId() {
    // Deterministic-ish rotation so repeated demo failures don't always
    // show the same case; falls back to demo1 if Math.random is unavailable.
    const idx = Math.floor(Math.random() * FALLBACK_CASE_IDS.length);
    return FALLBACK_CASE_IDS[idx] || "demo1";
  }

  async function runPrediction() {
    if (!selectedFile) return;
    setLoading(true);
    demoBanner.hidden = true;

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const mode = document.getElementById("inference-mode")?.value || "OFFLINE";
      const response = await fetchWithTimeout(
        "/predict",
        { method: "POST", body: formData, headers: { "X-Inference-Mode": mode } },
        PREDICT_TIMEOUT_MS
      );

      if (!response.ok) {
        throw new Error(`Predict failed with status ${response.status}`);
      }

      const data = await response.json();
      if (data.error) throw new Error(data.error);

      renderExplanation(data, previewImg.src);
    } catch (err) {
      console.warn("[LeafScan] /predict failed, falling back to precomputed case:", err);
      await runFallback();
    } finally {
      setLoading(false);
    }
  }

  async function runFallback() {
    const caseId = pickFallbackCaseId();
    try {
      const response = await fetch(`/precomputed/${caseId}`);
      if (!response.ok) throw new Error(`Fallback fetch failed: ${response.status}`);
      const data = await response.json();
      demoBanner.hidden = false;
      // Precomputed cases carry no real uploaded image, so reuse whatever
      // preview the user selected purely as a visual backdrop for the
      // heatmap overlay (hot_regions coordinates are demo-authored to
      // roughly match a generic leaf crop, not the user's specific photo).
      renderExplanation(data, previewImg.src);
    } catch (err) {
      console.error("[LeafScan] Fallback also failed:", err);
      alert(
        "Both live inference and the offline demo fallback are unavailable right now. " +
        "Please check the server is running and try again."
      );
    }
  }

  analyseBtn.addEventListener("click", runPrediction);
  resetBtn.addEventListener("click", () => {
    resetUpload();
    resultsSection.hidden = true;
    demoBanner.hidden = true;
  });

  // ================================================================
  // Rendering
  // ================================================================

  function renderExplanation(explanation, imageSrc) {
    lastExplanation = explanation;
    resultsSection.hidden = false;

    const flag = explanation.confidence_flag;
    const isNonLeaf = flag === "non_leaf_input";

    // --- Diagnosis header ---
    resultDisplayName.textContent = isNonLeaf
      ? "No leaf detected"
      : (explanation.display_name || "—");

    const pathogen = explanation.treatment && explanation.treatment.pathogen;
    resultPathogen.textContent = pathogen ? pathogen : "";

    // --- Confidence badge ---
    const confPct = Math.round((explanation.confidence || 0) * 100);
    confidenceValue.textContent = isNonLeaf ? "—" : `${confPct}%`;
    confidenceBadge.style.setProperty("--conf-deg", `${(confPct / 100) * 360}deg`);

    // --- Warning banner (low confidence / non-leaf) ---
    if (isNonLeaf) {
      confidenceWarning.hidden = false;
      warningText.textContent =
        "This doesn't look like a leaf image — the model was not run. Try a clearer, closer photo of a single leaf.";
    } else if (flag === "low_confidence") {
      confidenceWarning.hidden = false;
      warningText.textContent =
        "Low confidence — please verify with a qualified agronomist before taking action.";
    } else {
      confidenceWarning.hidden = true;
    }

    // --- Runner-up chips ---
    runnerUpBar.innerHTML = "";
    (explanation.top_k || []).forEach((entry, i) => {
      const chip = document.createElement("span");
      chip.className = "runner-up-chip";
      const rank = document.createElement("span");
      rank.className = "chip-rank";
      rank.textContent = `#${i + 1}`;
      const name = document.createElement("span");
      name.className = "chip-name";
      name.textContent = displayDiseaseId(entry.disease_id);
      const conf = document.createElement("span");
      conf.className = "chip-conf";
      conf.textContent = `${Math.round(entry.confidence * 100)}%`;
      chip.append(rank, name, conf);
      runnerUpBar.appendChild(chip);
    });

    // --- Why accordion ---
    symptomDescriptionEl.textContent =
      explanation.symptom_description ||
      "No significant lesion regions detected above the activation threshold.";
    differentialReasoningEl.textContent =
      explanation.differential_reasoning || "No differential reasoning available.";

    // --- Treatment panel ---
    const t = explanation.treatment || {};
    treatmentChemical.textContent = t.treatment || "No treatment data available.";
    treatmentCultural.textContent = t.cultural_practice || "—";
    treatmentNotes.textContent = t.notes || "";

    // --- Heatmap overlay ---
    resultOriginal.src = imageSrc;
    resultOriginal.onload = () => {
      drawHeatmapOverlay(explanation.hot_regions || []);
    };
    if (resultOriginal.complete) {
      drawHeatmapOverlay(explanation.hot_regions || []);
    }

    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function displayDiseaseId(id) {
    if (!id) return "—";
    return id
      .split("_")
      .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
      .join(" ");
  }

  // ----------------------------------------------------------------
  // Heatmap canvas rendering
  // ----------------------------------------------------------------
  // Hot regions are given in ORIGINAL image pixel coordinates
  // (see edm/gradcam.py get_hot_regions — bbox is scaled back to the
  // original image size before being returned). We scale them into
  // the canvas's rendered (CSS) pixel space, which may differ from
  // the natural image size because of the `max-height: 400px` /
  // `object-fit: contain` rule in main.css.

  function drawHeatmapOverlay(hotRegions) {
    const rect = resultOriginal.getBoundingClientRect();
    const naturalW = resultOriginal.naturalWidth || 1;
    const naturalH = resultOriginal.naturalHeight || 1;

    // object-fit: contain letterboxing calculation
    const containerAspect = rect.width / rect.height;
    const imageAspect = naturalW / naturalH;

    let renderW, renderH, offsetX, offsetY;
    if (imageAspect > containerAspect) {
      renderW = rect.width;
      renderH = rect.width / imageAspect;
      offsetX = 0;
      offsetY = (rect.height - renderH) / 2;
    } else {
      renderH = rect.height;
      renderW = rect.height * imageAspect;
      offsetY = 0;
      offsetX = (rect.width - renderW) / 2;
    }

    heatmapCanvas.width = rect.width;
    heatmapCanvas.height = rect.height;

    const ctx = heatmapCanvas.getContext("2d");
    ctx.clearRect(0, 0, heatmapCanvas.width, heatmapCanvas.height);

    if (!hotRegions.length) return;

    const scaleX = renderW / naturalW;
    const scaleY = renderH / naturalH;

    hotRegions.forEach((region) => {
      const [x, y, w, h] = region.bbox;
      const cx = offsetX + (x + w / 2) * scaleX;
      const cy = offsetY + (y + h / 2) * scaleY;
      const radius = Math.max(w, h) * 0.5 * Math.max(scaleX, scaleY);
      const strength = region.mean_activation != null ? region.mean_activation : 0.6;

      const gradient = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(radius, 8));
      const [r, g, b] = HEATMAP_COLOR;
      const alpha = Math.min(1, strength) * heatmapOpacity;
      gradient.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha})`);
      gradient.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(radius, 8), 0, Math.PI * 2);
      ctx.fill();
    });
  }

  opacitySlider.addEventListener("input", (e) => {
    heatmapOpacity = Number(e.target.value) / 100;
    if (lastExplanation) {
      drawHeatmapOverlay(lastExplanation.hot_regions || []);
    }
  });

  window.addEventListener("resize", () => {
    if (lastExplanation) {
      drawHeatmapOverlay(lastExplanation.hot_regions || []);
    }
  });
})();

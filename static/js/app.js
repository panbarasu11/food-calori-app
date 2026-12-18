(() => {
  const CONFIDENCE_THRESHOLD = window.APP_CONFIDENCE_THRESHOLD ?? 0.5;

  const state = {
    selectedFile: null,
    originalDataUrl: null,
    overlayDataUrl: null,
    showingOverlay: false,
    selectionMode: false,
    selectionPolygons: [],
    drawingSelection: false,
    currentStroke: [],
    estimation: null,
    activeItemIndex: 0,
    currentNutrition: null,
    densityByFood: {},
    densityProfileByFood: {},
    calculationRequestId: 0,
    cameraStream: null,
    macroChart: null,
    trendChart: null,
  };

  // Elements
  const navBtns = document.querySelectorAll(".nav-btn");
  const views = document.querySelectorAll(".view");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const chooseFileBtn = document.getElementById("chooseFileBtn");
  const openCameraBtn = document.getElementById("openCameraBtn");
  const cameraBox = document.getElementById("cameraBox");
  const cameraVideo = document.getElementById("cameraVideo");
  const snapBtn = document.getElementById("snapBtn");
  const closeCameraBtn = document.getElementById("closeCameraBtn");
  const previewBox = document.getElementById("previewBox");
  const previewImage = document.getElementById("previewImage");
  const selectionCanvas = document.getElementById("selectionCanvas");
  const selectionContext = selectionCanvas.getContext("2d");
  const manualSelectBtn = document.getElementById("manualSelectBtn");
  const clearSelectionBtn = document.getElementById("clearSelectionBtn");
  const selectionHint = document.getElementById("selectionHint");
  const previewModeLabel = document.getElementById("previewModeLabel");
  const toggleOverlayBtn = document.getElementById("toggleOverlayBtn");
  const resetUploadBtn = document.getElementById("resetUploadBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const loadingBox = document.getElementById("loadingBox");
  const scanError = document.getElementById("scanError");

  const emptyResults = document.getElementById("emptyResults");
  const resultsPanel = document.getElementById("resultsPanel");
  const calibrationBadge = document.getElementById("calibrationBadge");
  const itemTabs = document.getElementById("itemTabs");
  const lowConfidenceBanner = document.getElementById("lowConfidenceBanner");
  const topPredictions = document.getElementById("topPredictions");
  const confidenceLabel = document.getElementById("confidenceLabel");
  const confidenceValue = document.getElementById("confidenceValue");
  const foodSelect = document.getElementById("foodSelect");
  const gramsSlider = document.getElementById("gramsSlider");
  const gramsNumber = document.getElementById("gramsNumber");
  const gramsRangeText = document.getElementById("gramsRangeText");
  const geometryMeta = document.getElementById("geometryMeta");
  const measuredWeight = document.getElementById("measuredWeight");

  const kcalVal = document.getElementById("kcalVal");
  const carbsVal = document.getElementById("carbsVal");
  const proteinVal = document.getElementById("proteinVal");
  const fatVal = document.getElementById("fatVal");
  const kcalRange = document.getElementById("kcalRange");
  const carbsRange = document.getElementById("carbsRange");
  const proteinRange = document.getElementById("proteinRange");
  const fatRange = document.getElementById("fatRange");
  const nutritionDisclaimer = document.getElementById("nutritionDisclaimer");

  const addToTodayBtn = document.getElementById("addToTodayBtn");
  const saveSuccess = document.getElementById("saveSuccess");

  const dashboardDate = document.getElementById("dashboardDate");
  const dashTotalKcal = document.getElementById("dashTotalKcal");
  const dashMealsCount = document.getElementById("dashMealsCount");
  const dashTotalCarbs = document.getElementById("dashTotalCarbs");
  const dashTotalProtein = document.getElementById("dashTotalProtein");
  const dashTotalFat = document.getElementById("dashTotalFat");
  const historyList = document.getElementById("historyList");
  const historyCountBadge = document.getElementById("historyCountBadge");

  // Navigation
  navBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      navBtns.forEach((b) => b.classList.toggle("active", b === btn));
      views.forEach((v) => v.classList.toggle("hidden", v.id !== target));
      if (target === "dashboardView") {
        stopCamera();
        loadDashboard();
      }
    });
  });

  // Initialize today date in local timezone (matches backend local log_date)
  function getLocalIsoDate() {
    const now = new Date();
    const year = now.getFullYear();
    const month = String(now.getMonth() + 1).padStart(2, "0");
    const day = String(now.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
  }
  const todayIso = getLocalIsoDate();
  dashboardDate.value = todayIso;
  dashboardDate.addEventListener("change", loadDashboard);

  // Populate food classes
  async function loadClasses() {
    try {
      const res = await fetch("/api/classes");
      const data = await res.json();
      foodSelect.innerHTML = "";
      (data.classes || []).forEach((cls) => {
        const opt = document.createElement("option");
        opt.value = cls.class_name;
        opt.textContent = cls.display_name;
        foodSelect.appendChild(opt);
        const density = Number(cls.density_g_per_cm3);
        if (Number.isFinite(density) && density > 0) {
          state.densityByFood[cls.class_name] = density;
          state.densityProfileByFood[cls.class_name] = cls.density_profile || cls.class_name;
        }
      });
    } catch (err) {
      console.error("Failed to load food classes:", err);
    }
  }
  loadClasses();

  // Drag & Drop + File Upload
  chooseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files?.length) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) {
      handleFileSelected(fileInput.files[0]);
    }
  });

  function handleFileSelected(file) {
    scanError.classList.add("hidden");
    saveSuccess.classList.add("hidden");
    measuredWeight.checked = false;
    state.selectedFile = file;
    state.overlayDataUrl = null;
    state.showingOverlay = false;
    state.selectionMode = false;
    state.selectionPolygons = [];
    state.drawingSelection = false;
    state.currentStroke = [];
    updateSelectionControls();

    const reader = new FileReader();
    reader.onload = () => {
      state.originalDataUrl = reader.result;
      previewImage.src = reader.result;
      requestAnimationFrame(resizeSelectionCanvas);
      previewModeLabel.textContent = "Preview";
      toggleOverlayBtn.classList.add("hidden");
      dropZone.classList.add("hidden");
      cameraBox.classList.add("hidden");
      previewBox.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  }

  // Camera capture via getUserMedia
  openCameraBtn.addEventListener("click", async (e) => {
    e.stopPropagation();
    scanError.classList.add("hidden");
    if (!navigator.mediaDevices?.getUserMedia) {
      fileInput.click();
      return;
    }
    try {
      state.cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      cameraVideo.srcObject = state.cameraStream;
      dropZone.classList.add("hidden");
      cameraBox.classList.remove("hidden");
    } catch (err) {
      showScanError("Camera access unavailable. You can upload an image instead.");
    }
  });

  function resizeSelectionCanvas() {
    const bounds = selectionCanvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const ratio = window.devicePixelRatio || 1;
    selectionCanvas.width = Math.round(bounds.width * ratio);
    selectionCanvas.height = Math.round(bounds.height * ratio);
    selectionContext.setTransform(ratio, 0, 0, ratio, 0, 0);
    drawSelection();
  }

  function drawSelection() {
    const imageBounds = previewImage.getBoundingClientRect();
    const canvasBounds = selectionCanvas.getBoundingClientRect();
    if (!imageBounds.width || !imageBounds.height || !canvasBounds.width || !canvasBounds.height) return;
    selectionContext.clearRect(0, 0, canvasBounds.width, canvasBounds.height);
    selectionContext.strokeStyle = "#ff6b6b";
    selectionContext.lineWidth = 3;
    selectionContext.lineJoin = "round";
    selectionContext.lineCap = "round";
    const drawPolygon = (points, close) => {
      if (!points.length) return;
      selectionContext.beginPath();
      points.forEach((point, index) => {
        const x = point[0] * imageBounds.width + imageBounds.left - canvasBounds.left;
        const y = point[1] * imageBounds.height + imageBounds.top - canvasBounds.top;
        if (index === 0) selectionContext.moveTo(x, y);
        else selectionContext.lineTo(x, y);
      });
      if (close) selectionContext.closePath();
      if (close) {
        selectionContext.fillStyle = "rgba(255, 107, 107, 0.2)";
        selectionContext.fill();
      }
      selectionContext.stroke();
    };
    state.selectionPolygons.forEach((polygon) => drawPolygon(polygon, true));
    if (state.drawingSelection) drawPolygon(state.currentStroke, false);
  }

  function updateSelectionControls() {
    selectionCanvas.classList.toggle("active", state.selectionMode);
    clearSelectionBtn.classList.toggle("hidden", state.selectionPolygons.length === 0);
    clearSelectionBtn.textContent = "Clear selections";
    manualSelectBtn.textContent = state.selectionMode
      ? state.selectionPolygons.length
        ? "Finish selecting"
        : "Cancel selection"
      : state.selectionPolygons.length
        ? "Add another food"
        : "Select food manually";
    selectionHint.textContent = state.selectionMode
      ? "Outline each food item and release after each one. Select Finish when done."
      : state.selectionPolygons.length
        ? `${state.selectionPolygons.length} food item${state.selectionPolygons.length === 1 ? "" : "s"} selected.`
        : "If the automatic mask misses food, draw around one item to select it.";
    drawSelection();
  }

  function finishSelection() {
    if (!state.drawingSelection) return;
    state.drawingSelection = false;
    if (state.currentStroke.length >= 3) {
      state.selectionPolygons.push(state.currentStroke);
      state.currentStroke = [];
    } else {
      state.currentStroke = [];
    }
    updateSelectionControls();
  }

  manualSelectBtn.addEventListener("click", () => {
    if (state.selectionMode) {
      if (state.selectionPolygons.length === 0) {
        state.currentStroke = [];
      }
      state.selectionMode = false;
    } else {
      state.selectionMode = true;
    }
    state.drawingSelection = false;
    state.showingOverlay = false;
    previewImage.src = state.originalDataUrl;
    previewModeLabel.textContent = state.selectionMode ? "Draw food outlines" : "Preview";
    toggleOverlayBtn.classList.add("hidden");
    updateSelectionControls();
  });

  clearSelectionBtn.addEventListener("click", () => {
    state.selectionPolygons = [];
    state.selectionMode = false;
    state.drawingSelection = false;
    state.currentStroke = [];
    previewModeLabel.textContent = "Preview";
    updateSelectionControls();
  });

  selectionCanvas.addEventListener("pointerdown", (event) => {
    if (!state.selectionMode) return;
    event.preventDefault();
    const bounds = previewImage.getBoundingClientRect();
    if (
      event.clientX < bounds.left ||
      event.clientX > bounds.right ||
      event.clientY < bounds.top ||
      event.clientY > bounds.bottom
    ) {
      return;
    }
    const x = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width));
    const y = Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height));
    selectionCanvas.setPointerCapture(event.pointerId);
    state.drawingSelection = true;
    state.currentStroke = [[x, y]];
    drawSelection();
  });

  selectionCanvas.addEventListener("pointermove", (event) => {
    if (!state.drawingSelection) return;
    const bounds = previewImage.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width));
    const y = Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height));
    state.currentStroke.push([x, y]);
    drawSelection();
  });

  selectionCanvas.addEventListener("pointerup", finishSelection);
  selectionCanvas.addEventListener("pointercancel", finishSelection);
  previewImage.addEventListener("load", resizeSelectionCanvas);
  window.addEventListener("resize", resizeSelectionCanvas);

  function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    cameraBox.classList.add("hidden");
  }

  closeCameraBtn.addEventListener("click", () => {
    stopCamera();
    measuredWeight.checked = false;
    dropZone.classList.remove("hidden");
  });

  snapBtn.addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    canvas.width = cameraVideo.videoWidth || 640;
    canvas.height = cameraVideo.videoHeight || 480;
    canvas.getContext("2d").drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (blob) {
        const file = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
        stopCamera();
        handleFileSelected(file);
      }
    }, "image/jpeg", 0.92);
  });

  resetUploadBtn.addEventListener("click", () => {
    stopCamera();
    measuredWeight.checked = false;
    state.selectedFile = null;
    state.estimation = null;
    state.selectionMode = false;
    state.selectionPolygons = [];
    state.drawingSelection = false;
    state.currentStroke = [];
    updateSelectionControls();
    fileInput.value = "";
    previewBox.classList.add("hidden");
    dropZone.classList.remove("hidden");
    resultsPanel.classList.add("hidden");
    emptyResults.classList.remove("hidden");
    calibrationBadge.textContent = "Awaiting photo";
    calibrationBadge.className = "pill pill-muted";
    scanError.classList.add("hidden");
    saveSuccess.classList.add("hidden");
  });

  toggleOverlayBtn.addEventListener("click", () => {
    if (!state.overlayDataUrl) return;
    state.showingOverlay = !state.showingOverlay;
    if (state.showingOverlay) {
      previewImage.src = state.overlayDataUrl;
      previewModeLabel.textContent = state.estimation?.manual_selection
        ? "Manual Selection Mask"
        : "AI Mask Overlay";
      toggleOverlayBtn.textContent = "Show Original";
    } else {
      previewImage.src = state.originalDataUrl;
      previewModeLabel.textContent = "Original Photo";
      toggleOverlayBtn.textContent = "Show Mask Overlay";
    }
  });

  function showScanError(msg) {
    scanError.textContent = msg;
    scanError.classList.remove("hidden");
  }

  // Analyze meal via /api/estimate_portion
  analyzeBtn.addEventListener("click", async () => {
    if (!state.selectedFile) return;
    scanError.classList.add("hidden");
    saveSuccess.classList.add("hidden");
    loadingBox.classList.remove("hidden");
    analyzeBtn.disabled = true;
    if (state.drawingSelection) {
      loadingBox.classList.add("hidden");
      analyzeBtn.disabled = false;
      showScanError("Release the pointer to finish drawing the current food outline.");
      return;
    }
    if (state.selectionMode && state.selectionPolygons.length === 0) {
      loadingBox.classList.add("hidden");
      analyzeBtn.disabled = false;
      showScanError("Draw at least one food outline, or cancel manual selection.");
      return;
    }
    state.selectionMode = false;
    updateSelectionControls();

    const formData = new FormData();
    formData.append("image", state.selectedFile);
    if (state.selectionPolygons.length) {
      formData.append("selection", JSON.stringify(state.selectionPolygons));
    }

    try {
      const res = await fetch("/api/estimate_portion", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to analyze photo.");
      }
      state.estimation = data;
      state.activeItemIndex = 0;

      // Show combined overlay
      if (data.combined_mask_overlay) {
        state.overlayDataUrl = data.combined_mask_overlay;
        state.showingOverlay = true;
        previewImage.src = state.overlayDataUrl;
        previewModeLabel.textContent = data.manual_selection
          ? "Manual Selection Mask"
          : "AI Mask Overlay";
        toggleOverlayBtn.textContent = "Show Original";
        toggleOverlayBtn.classList.remove("hidden");
      }

      renderCalibrationBadge(data.calibration);
      renderItemTabs(data.items || []);
      renderActiveItem();
      state.selectionMode = false;
      updateSelectionControls();

      emptyResults.classList.add("hidden");
      resultsPanel.classList.remove("hidden");
    } catch (err) {
      showScanError(err.message);
    } finally {
      loadingBox.classList.add("hidden");
      analyzeBtn.disabled = false;
    }
  });

  function renderCalibrationBadge(cal) {
    if (!cal) return;
    if (cal.calibrated) {
      calibrationBadge.textContent = `Calibrated (${cal.reference_type.replace(/_/g, " ")})`;
      calibrationBadge.className = "pill pill-success";
    } else {
      calibrationBadge.textContent = "Uncalibrated (low confidence)";
      calibrationBadge.className = "pill pill-warn";
    }
  }

  function renderItemTabs(items) {
    itemTabs.innerHTML = "";
    if (items.length <= 1) {
      itemTabs.classList.add("hidden");
      return;
    }
    itemTabs.classList.remove("hidden");
    items.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `item-tab ${idx === state.activeItemIndex ? "active" : ""}`;
      btn.textContent = `Item ${idx + 1}: ${item.display_name}`;
      btn.addEventListener("click", () => {
        state.activeItemIndex = idx;
        saveSuccess.classList.add("hidden");
        renderItemTabs(items);
        renderActiveItem();
      });
      itemTabs.appendChild(btn);
    });
  }

  function renderActiveItem() {
    state.calculationRequestId += 1;
    const items = state.estimation?.items || [];
    const item = items[state.activeItemIndex];
    if (!item) return;

    // Low confidence warning
    const lowConf = item.confidence < CONFIDENCE_THRESHOLD;
    lowConfidenceBanner.classList.toggle("hidden", !lowConf);
    confidenceLabel.textContent =
      item.top_predictions?.[0]?.prediction_source === "clip+trained_head"
        ? "Ensemble Match Score"
        : "CLIP Match Score";
    confidenceValue.textContent = `${(item.confidence * 100).toFixed(1)}% (${item.portion_confidence})`;

    // Top-3 predictions chips
    topPredictions.innerHTML = "";
    (item.top_predictions || []).forEach((pred) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `pred-chip ${pred.food === item.food ? "active" : ""}`;
      chip.textContent = `${pred.display_name} (${(pred.confidence * 100).toFixed(0)}%)`;
      chip.addEventListener("click", () => {
        document.querySelectorAll(".pred-chip").forEach((c) => c.classList.toggle("active", c === chip));
        if (!foodSelect.querySelector(`option[value="${CSS.escape(pred.food)}"]`)) {
          const opt = document.createElement("option");
          opt.value = pred.food;
          opt.textContent = pred.display_name;
          foodSelect.appendChild(opt);
        }
        foodSelect.value = pred.food;
        updateItemForFoodChange();
        renderItemTabs(state.estimation?.items || []);
        recalculateNutrition();
      });
      topPredictions.appendChild(chip);
    });

    if (foodSelect.querySelector(`option[value="${CSS.escape(item.food)}"]`)) {
      foodSelect.value = item.food;
    }

    const g = Number(item.grams);
    gramsSlider.max = Math.max(1200, Math.ceil(g));
    gramsSlider.value = g;
    gramsNumber.value = g.toFixed(1);
    gramsRangeText.textContent = `(est. range ${item.grams_low}–${item.grams_high} g)`;

    renderGeometryMeta(item);

    if (item.nutrition) {
      state.currentNutrition = item.nutrition;
      renderNutritionCard(item.nutrition);
    } else {
      recalculateNutrition();
    }
  }

  function renderGeometryMeta(item) {
    const heightSource =
      item.height_basis === "relative_depth_prior"
        ? "depth-derived height prior"
        : "equivalent height derived from estimated weight";
    geometryMeta.textContent =
      `Area: ${item.area_cm2} cm² × ${heightSource}: ${item.estimated_height_cm} cm = ` +
      `${item.volume_cm3} cm³ · Density: ${item.density_g_per_cm3} g/cm³ → ` +
      `${item.grams} g (${item.density_profile} density profile) · ` +
      `Depth-height prior: ${item.depth_height_prior_cm} cm · ` +
      `Method: ${item.portion_method}`;
  }

  function rescaleItemRange(item, grams) {
    const oldGrams = Number(item.grams);
    const lowRatio = oldGrams > 0 ? Number(item.grams_low) / oldGrams : 0.7;
    const highRatio = oldGrams > 0 ? Number(item.grams_high) / oldGrams : 1.3;
    item.grams = grams;
    item.grams_low = Math.max(5, Math.round(grams * lowRatio * 10) / 10);
    item.grams_high = Math.round(grams * highRatio * 10) / 10;
    const density = Number(item.density_g_per_cm3);
    const area = Number(item.area_cm2);
    item.volume_range_cm3 = [item.grams_low / density, item.grams_high / density];
    item.estimated_height_range_cm = item.volume_range_cm3.map((volume) => volume / area);
  }

  function updateItemForFoodChange() {
    const item = state.estimation?.items?.[state.activeItemIndex];
    const density = state.densityByFood[foodSelect.value];
    if (!item || !density || !Number.isFinite(Number(item.volume_cm3))) return;

    const grams = Math.round(Number(item.volume_cm3) * density * 10) / 10;
    item.density_g_per_cm3 = density;
    item.density_profile = state.densityProfileByFood[foodSelect.value] || foodSelect.value;
    item.food = foodSelect.value;
    item.display_name = foodSelect.options[foodSelect.selectedIndex]?.textContent || item.display_name;
    rescaleItemRange(item, grams);
    gramsSlider.max = Math.max(1200, Math.ceil(grams));
    gramsNumber.value = grams;
    gramsSlider.value = grams;
    renderGeometryMeta(item);
  }

  function updateItemForWeightChange() {
    const item = state.estimation?.items?.[state.activeItemIndex];
    const grams = Number(gramsNumber.value);
    if (!item || !Number.isFinite(grams) || grams <= 0) return;

    const density = state.densityByFood[foodSelect.value] || Number(item.density_g_per_cm3);
    const area = Number(item.area_cm2);
    if (!Number.isFinite(density) || density <= 0 || !Number.isFinite(area) || area <= 0) return;
    item.density_g_per_cm3 = density;
    rescaleItemRange(item, grams);
    gramsSlider.max = Math.max(1200, Math.ceil(grams));
    gramsSlider.value = grams;
    item.volume_cm3 = grams / density;
    item.estimated_height_cm = item.volume_cm3 / area;
    renderGeometryMeta(item);
  }

  let calcTimer = null;
  function scheduleRecalculate() {
    clearTimeout(calcTimer);
    calcTimer = setTimeout(recalculateNutrition, 80);
  }

  async function recalculateNutrition() {
    const food = foodSelect.value;
    const grams = parseFloat(gramsNumber.value) || 0;
    if (!food) return;
    if (grams <= 0) {
      state.calculationRequestId += 1;
      showScanError("Enter a positive portion weight in grams.");
      return;
    }
    const requestId = ++state.calculationRequestId;

    const item = state.estimation?.items?.[state.activeItemIndex];
    const ratio = item && item.grams > 0 ? grams / item.grams : 1.0;
    const low = item ? Math.max(5, +(item.grams_low * ratio).toFixed(1)) : +(grams * 0.85).toFixed(1);
    const high = item ? +(item.grams_high * ratio).toFixed(1) : +(grams * 1.15).toFixed(1);
    gramsRangeText.textContent = `(est. range ${low}–${high} g)`;

    try {
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          food,
          grams,
          grams_low: low,
          grams_high: high,
          confidence: item?.confidence,
        }),
      });
      const data = await res.json();
      if (requestId !== state.calculationRequestId) return;
      if (res.ok) {
        gramsNumber.value = data.grams;
        gramsSlider.max = Math.max(1200, Math.ceil(data.grams));
        gramsSlider.value = data.grams;
        if (item) {
          item.grams = data.grams;
          item.grams_low = data.ranges.grams[0];
          item.grams_high = data.ranges.grams[1];
          const density = Number(item.density_g_per_cm3);
          const area = Number(item.area_cm2);
          if (density > 0 && area > 0) {
            item.volume_cm3 = data.grams / density;
            item.estimated_height_cm = item.volume_cm3 / area;
            renderGeometryMeta(item);
          }
          gramsRangeText.textContent =
            `(est. range ${item.grams_low}–${item.grams_high} g)`;
        }
        state.currentNutrition = data;
        renderNutritionCard(data);
      } else {
        showScanError(data.error || "Failed to calculate nutrition.");
      }
    } catch (err) {
      if (requestId === state.calculationRequestId) {
        showScanError(`Nutrition calculation failed: ${err.message}`);
      }
    }
  }

  function renderNutritionCard(n) {
    kcalVal.textContent = `${n.kcal} kcal`;
    carbsVal.textContent = `${n.carbs_g} g`;
    proteinVal.textContent = `${n.protein_g} g`;
    fatVal.textContent = `${n.fat_g} g`;
    nutritionDisclaimer.textContent = n.nutrition_match
      ? `Nutrition uses the closest available profile: ${n.nutrition_match.display_name}. Values are approximate.`
      : n.nutrition_source
        ? `${n.nutrition_source}. Recipe and cooking variations affect actual nutrition.`
        : n.disclaimer || "Values are estimates from food-class averages.";

    if (n.ranges) {
      kcalRange.textContent = `${n.ranges.kcal[0]}–${n.ranges.kcal[1]} kcal`;
      carbsRange.textContent = `${n.ranges.carbs_g[0]}–${n.ranges.carbs_g[1]} g`;
      proteinRange.textContent = `${n.ranges.protein_g[0]}–${n.ranges.protein_g[1]} g`;
      fatRange.textContent = `${n.ranges.fat_g[0]}–${n.ranges.fat_g[1]} g`;
    }
  }

  foodSelect.addEventListener("change", () => {
    document.querySelectorAll(".pred-chip").forEach((c) => c.classList.remove("active"));
    updateItemForFoodChange();
    recalculateNutrition();
  });

  gramsSlider.addEventListener("input", () => {
    gramsNumber.value = gramsSlider.value;
    updateItemForWeightChange();
    scheduleRecalculate();
  });

  gramsNumber.addEventListener("input", () => {
    const val = parseFloat(gramsNumber.value) || 10;
    gramsSlider.value = Math.min(1200, Math.max(10, val));
    updateItemForWeightChange();
    scheduleRecalculate();
  });

  // Add to today -> POST /api/log
  addToTodayBtn.addEventListener("click", async () => {
    const food = foodSelect.value;
    const grams = parseFloat(gramsNumber.value);
    const item = state.estimation?.items?.[state.activeItemIndex];
    const n = state.currentNutrition;
    if (!food || !grams || !n) return;

    addToTodayBtn.disabled = true;
    saveSuccess.classList.add("hidden");
    try {
      const res = await fetch("/api/log", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          food,
          grams,
          grams_low: n.ranges?.grams?.[0],
          grams_high: n.ranges?.grams?.[1],
          nutrition: {
            kcal: n.kcal,
            carbs_g: n.carbs_g,
            protein_g: n.protein_g,
            fat_g: n.fat_g,
          },
          confidence: item?.confidence,
          calibrated: Boolean(item?.calibrated),
          measurement_source: measuredWeight.checked ? "measured" : "estimated",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to save meal.");
      saveSuccess.textContent = `Added ${n.display_name} (${grams} g, ${n.kcal} kcal) to today's log!`;
      saveSuccess.classList.remove("hidden");
    } catch (err) {
      showScanError(err.message);
    } finally {
      addToTodayBtn.disabled = false;
    }
  });

  // Dashboard loading & Chart.js rendering
  async function loadDashboard() {
    const dateVal = dashboardDate.value || todayIso;
    try {
      const [sumRes, histRes] = await Promise.all([
        fetch(`/api/summary?date=${encodeURIComponent(dateVal)}`),
        fetch(`/api/history?date=${encodeURIComponent(dateVal)}`),
      ]);
      if (!sumRes.ok || !histRes.ok) {
        throw new Error("Failed to load dashboard data.");
      }
      const summary = await sumRes.json();
      const history = await histRes.json();

      const t = summary.totals || {};
      dashTotalKcal.textContent = `${t.kcal ?? 0} kcal`;
      dashMealsCount.textContent = `${t.entries_count ?? 0} logged meals`;
      dashTotalCarbs.textContent = `${t.carbs_g ?? 0} g`;
      dashTotalProtein.textContent = `${t.protein_g ?? 0} g`;
      dashTotalFat.textContent = `${t.fat_g ?? 0} g`;

      renderMacroChart(t.carbs_g || 0, t.protein_g || 0, t.fat_g || 0);
      renderTrendChart(summary.trend_7d || []);
      renderHistoryList(history.entries || []);
    } catch (err) {
      console.error("Dashboard load error:", err);
    }
  }

  function renderMacroChart(carbs, protein, fat) {
    const ctx = document.getElementById("macroChart").getContext("2d");
    if (state.macroChart) state.macroChart.destroy();
    const hasData = carbs + protein + fat > 0;
    state.macroChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: hasData ? ["Carbs (g)", "Protein (g)", "Fat (g)"] : ["No entries"],
        datasets: [
          {
            data: hasData ? [carbs, protein, fat] : [1],
            backgroundColor: hasData ? ["#79b5a5", "#e8bd59", "#d68568"] : ["#e5e8de"],
            borderColor: "#fffefa",
            borderWidth: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#78837e", boxWidth: 9, usePointStyle: true, pointStyle: "circle" },
          },
        },
      },
    });
  }

  function renderTrendChart(trend) {
    const ctx = document.getElementById("trendChart").getContext("2d");
    if (state.trendChart) state.trendChart.destroy();
    state.trendChart = new Chart(ctx, {
      type: "line",
      data: {
        labels: trend.map((d) => d.date.slice(5)),
        datasets: [
          {
            label: "Daily Calories (kcal)",
            data: trend.map((d) => d.kcal),
            borderColor: "#b9d985",
            backgroundColor: "rgba(185, 217, 133, 0.13)",
            pointBackgroundColor: "#b9d985",
            pointBorderColor: "#26382f",
            pointHoverBackgroundColor: "#ffffff",
            pointRadius: 3,
            pointHoverRadius: 5,
            borderWidth: 2,
            tension: 0.38,
            fill: true,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            ticks: { color: "#c0cac5" },
            grid: { display: false },
            border: { display: false },
          },
          y: {
            beginAtZero: true,
            ticks: { color: "#c0cac5", maxTicksLimit: 5 },
            grid: { color: "rgba(255,255,255,0.09)" },
            border: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
        },
      },
    });
  }

  function renderHistoryList(entries) {
    historyCountBadge.textContent = `${entries.length} items`;
    if (!entries.length) {
      historyList.innerHTML = `<p class="empty-history">No meals logged for this date yet.</p>`;
      return;
    }
    historyList.innerHTML = "";
    entries.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "history-item";
      const timeLabel = entry.logged_at ? entry.logged_at.slice(11, 16) : "";
      const calLabel = entry.calibrated ? "Calibrated" : "Uncalibrated";
      const sourceLabel = entry.measurement_source === "measured" ? "Measured" : "Estimated";

      const leftDiv = document.createElement("div");
      const titleDiv = document.createElement("div");
      titleDiv.className = "history-title";
      titleDiv.textContent = `${String(entry.food_name || "").replace(/_/g, " ")} (${entry.grams} g)`;

      const metaDiv = document.createElement("div");
      metaDiv.className = "history-meta";
      metaDiv.textContent = `${timeLabel} · C: ${entry.carbs_g}g · P: ${entry.protein_g}g · F: ${entry.fat_g}g · ${sourceLabel} · ${calLabel}`;
      leftDiv.append(titleDiv, metaDiv);

      const rightDiv = document.createElement("div");
      rightDiv.className = "history-right";
      const kcalSpan = document.createElement("span");
      kcalSpan.className = "history-kcal";
      kcalSpan.textContent = `${entry.kcal} kcal`;

      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-sm btn-ghost delete-log-btn";
      delBtn.type = "button";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        const delRes = await fetch(`/api/log/${encodeURIComponent(entry.id)}`, { method: "DELETE" });
        if (delRes.ok) {
          loadDashboard();
        }
      });

      rightDiv.append(kcalSpan, delBtn);
      row.append(leftDiv, rightDiv);
      historyList.appendChild(row);
    });
  }
})();

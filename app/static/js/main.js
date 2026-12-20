const form = document.getElementById("analyze-form");
const input = document.getElementById("video-input");
const scanModeInput = document.getElementById("scan-mode-input");
const modeButtons = document.querySelectorAll(".mode-option");
const chooseButton = document.getElementById("choose-file");
const browseInlineButton = document.getElementById("browse-inline");
const changeFileButton = document.getElementById("change-file-button");
const analyzeButton = document.getElementById("analyze-button");
const analyzeButtonLabel = document.getElementById("analyze-button-label");
const exportJsonButton = document.getElementById("export-json-button");
const fileName = document.getElementById("file-name");
const fileSize = document.getElementById("file-size");
const videoStage = document.getElementById("video-stage");
const preview = document.getElementById("video-preview");
const dropzoneEmpty = document.getElementById("dropzone-empty");
const dragOverlay = document.getElementById("drag-overlay");
const stageLoading = document.getElementById("stage-loading");
const loadingTitle = document.getElementById("loading-title");
const loadingSubtitle = document.getElementById("loading-subtitle");
const analyzeError = document.getElementById("analyze-error");
const systemStatus = document.getElementById("system-status");
const statusDot = document.getElementById("status-dot");
const heroSubtitle = document.getElementById("hero-subtitle");
const sessionBanner = document.getElementById("session-banner");
const sessionBannerTitle = document.getElementById("session-banner-title");
const gaugeFill = document.getElementById("gauge-fill");

const frameModal = document.getElementById("frame-modal");
const frameModalTitle = document.getElementById("frame-modal-title");
const frameModalImage = document.getElementById("frame-modal-image");
const frameModalCaption = document.getElementById("frame-modal-caption");
const frameModalClose = document.getElementById("frame-modal-close");
const frameModalJump = document.getElementById("frame-modal-jump");
const frameModalHeatmapBtn = document.getElementById("frame-modal-heatmap-btn");
const heatmapToggle = document.getElementById("heatmap-toggle");
const heatmapToggleButtons = document.querySelectorAll(".view-toggle-btn");
const heatmapLegend = document.getElementById("heatmap-legend");

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 42;

let currentResult = null;
let selectedFile = null;
let currentKeyframes = [];
let currentVideoFps = 0;
let currentVideoDuration = 0;
let activeModalIndex = -1;
let showHeatmapView = false;
let modalShowHeatmap = false;
let dragDepth = 0;

function formatPercent(value, decimals = 1) {
    return `${(Number(value || 0) * 100).toFixed(decimals)}%`;
}

function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    return `${(bytes / Math.pow(1024, index)).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDuration(seconds) {
    const val = Number(seconds);
    if (!Number.isFinite(val) || val <= 0) return "--";
    if (val < 60) return `${val.toFixed(1)} s`;
    const mins = Math.floor(val / 60);
    const secs = (val % 60).toFixed(0).padStart(2, "0");
    return `${mins}m ${secs}s`;
}

function formatTimestamp(seconds) {
    const safe = Math.max(0, Number(seconds) || 0);
    const mins = Math.floor(safe / 60);
    const rem = safe % 60;
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
}

function frameToSeconds(frameNumber) {
    const f = Number(frameNumber) || 0;
    let sec = 0;
    if (currentVideoFps > 0) {
        sec = f / currentVideoFps;
    } else if (currentResult && currentResult.metadata) {
        const total = Number(currentResult.metadata.total_frames || 0);
        const dur = Number(currentResult.metadata.duration_seconds || 0);
        if (total > 0 && dur > 0) {
            sec = (f / total) * dur;
        }
    }
    if (currentVideoDuration > 0) {
        return Math.min(Math.max(0, sec), Math.max(0, currentVideoDuration - 0.05));
    }
    return Math.max(0, sec);
}

function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
}

function setStatus(label, state = "ready") {
    if (systemStatus) systemStatus.textContent = label;
    if (statusDot) statusDot.className = `status-dot status-${state}`;
}

function showError(message) {
    if (!analyzeError) return;
    analyzeError.textContent = message;
    analyzeError.hidden = false;
}

function clearError() {
    if (!analyzeError) return;
    analyzeError.hidden = true;
    analyzeError.textContent = "";
}

function getScanMode() {
    return scanModeInput && scanModeInput.value === "deep" ? "deep" : "fast";
}

function setScanMode(mode) {
    const normalized = mode === "deep" ? "deep" : "fast";
    if (scanModeInput) scanModeInput.value = normalized;
    modeButtons.forEach((btn) => {
        const isActive = btn.dataset.mode === normalized;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-pressed", isActive ? "true" : "false");
    });
    if (heroSubtitle) {
        heroSubtitle.textContent =
            normalized === "deep"
                ? "Deep Scan analyzes three temporal segments across the full video for higher stability."
                : "Drop a video below to check for facial manipulation with fast or multi-segment analysis.";
    }
}

function setLoading(isLoading) {
    const isDeep = getScanMode() === "deep";
    if (analyzeButton) analyzeButton.disabled = isLoading || !selectedFile;
    if (analyzeButtonLabel) {
        analyzeButtonLabel.textContent = isLoading
            ? isDeep
                ? "Running Deep Scan..."
                : "Analyzing..."
            : "Analyze Video";
    }
    if (stageLoading) stageLoading.hidden = !isLoading;
    if (loadingTitle) {
        loadingTitle.textContent = isDeep ? "Running Deep Scan (3 segments)..." : "Analyzing video...";
    }
    if (loadingSubtitle) {
        loadingSubtitle.textContent = isDeep
            ? "Evaluating opening, middle, and closing facial sequences"
            : "Extracting faces and evaluating visual consistency";
    }
}

function updateGauge(confidence, verdict) {
    if (!gaugeFill) return;
    const clamped = Math.max(0, Math.min(1, Number(confidence) || 0));
    const offset = GAUGE_CIRCUMFERENCE * (1 - clamped);
    gaugeFill.style.strokeDasharray = `${GAUGE_CIRCUMFERENCE.toFixed(2)}`;
    gaugeFill.style.strokeDashoffset = `${offset.toFixed(2)}`;
    gaugeFill.classList.remove("is-fake", "is-real");
    if (verdict === "Fake") gaugeFill.classList.add("is-fake");
    if (verdict === "Real") gaugeFill.classList.add("is-real");
}

function setActiveKeyframe(index) {
    const cards = document.querySelectorAll(".keyframe");
    cards.forEach((card, i) => {
        card.classList.toggle("is-active", i === index);
    });
}

function seekVideoToFrame(frame, index) {
    if (!preview || !preview.src) return;
    const targetSeconds = frameToSeconds(frame.frame_number);
    setActiveKeyframe(index);

    const applySeek = () => {
        try {
            preview.currentTime = targetSeconds;
            preview.pause();
        } catch {
            // Ignore seek errors before metadata is ready
        }
    };

    if (preview.readyState >= 1) {
        applySeek();
    } else {
        preview.addEventListener("loadedmetadata", applySeek, { once: true });
    }

    if (videoStage) {
        const rect = videoStage.getBoundingClientRect();
        if (rect.top < 72 || rect.bottom > window.innerHeight) {
            videoStage.scrollIntoView({ behavior: "smooth", block: "center" });
        }
    }
}

function getFrameImageUrl(frame, useHeatmap) {
    if (useHeatmap && frame && frame.heatmap_url) {
        return frame.heatmap_url;
    }
    return frame ? frame.thumbnail_url : "";
}

function setHeatmapView(enabled) {
    const hasAnyHeatmap = currentKeyframes.some((f) => Boolean(f.heatmap_url));
    showHeatmapView = Boolean(enabled) && hasAnyHeatmap;

    heatmapToggleButtons.forEach((btn) => {
        const isActive = (btn.dataset.view === "heatmap") === showHeatmapView;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-pressed", isActive ? "true" : "false");
    });

    if (heatmapLegend) {
        heatmapLegend.hidden = !showHeatmapView;
    }

    const images = document.querySelectorAll(".keyframe-media img");
    images.forEach((img, idx) => {
        const frame = currentKeyframes[idx];
        if (frame) {
            img.src = getFrameImageUrl(frame, showHeatmapView);
        }
    });
}

function updateModalImage() {
    const frame = currentKeyframes[activeModalIndex];
    if (!frame || !frameModalImage) return;
    const hasMap = Boolean(frame.heatmap_url);
    const showingMap = modalShowHeatmap && hasMap;
    frameModalImage.src = getFrameImageUrl(frame, showingMap);
    if (frameModalHeatmapBtn) {
        frameModalHeatmapBtn.hidden = !hasMap;
        frameModalHeatmapBtn.textContent = showingMap ? "Show Original" : "Show Focus Map";
    }
}

function openFrameModal(index) {
    if (!frameModal || !frameModalImage || !frameModalCaption) return;
    const frame = currentKeyframes[index];
    if (!frame) return;

    activeModalIndex = index;
    modalShowHeatmap = showHeatmapView && Boolean(frame.heatmap_url);
    const timestamp = formatTimestamp(frameToSeconds(frame.frame_number));
    if (frameModalTitle) frameModalTitle.textContent = `Moment ${index + 1} of ${currentKeyframes.length} · ${timestamp}`;
    frameModalImage.alt = `Analyzed face at ${timestamp}`;
    updateModalImage();
    const clarity = frame.confidence != null ? `Face clarity ${Number(frame.confidence).toFixed(0)}%` : "Analyzed face";
    frameModalCaption.textContent = `Timestamp ${timestamp} · ${clarity}`;
    frameModal.hidden = false;
    document.body.classList.add("modal-open");
    if (frameModalClose) frameModalClose.focus();
}

function closeFrameModal() {
    if (!frameModal || !frameModalImage) return;
    frameModal.hidden = true;
    frameModalImage.src = "";
    activeModalIndex = -1;
    document.body.classList.remove("modal-open");
}

function renderClipBreakdown(clipProbs) {
    const container = document.getElementById("clip-breakdown");
    const list = document.getElementById("clip-list");
    const note = document.getElementById("clip-breakdown-note");
    if (!container || !list) return;

    if (!Array.isArray(clipProbs) || clipProbs.length <= 1) {
        container.hidden = true;
        list.innerHTML = "";
        return;
    }

    const labels = clipProbs.length === 3 ? ["Opening", "Middle", "Closing"] : [];
    if (note) note.textContent = `${clipProbs.length} averaged segments`;
    list.innerHTML = "";

    clipProbs.forEach((prob, idx) => {
        const pct = Math.max(0, Math.min(100, Number(prob) * 100));
        const row = document.createElement("div");
        row.className = "clip-row";

        const label = document.createElement("span");
        label.className = "clip-label";
        label.textContent = labels[idx] || `Segment ${idx + 1}`;

        const bar = document.createElement("div");
        bar.className = "clip-bar";
        const fill = document.createElement("span");
        fill.style.width = `${pct.toFixed(1)}%`;
        fill.className = pct >= 50 ? "is-fake" : "is-real";
        bar.appendChild(fill);

        const score = document.createElement("strong");
        score.className = "clip-score";
        score.textContent = `${pct.toFixed(1)}%`;

        row.append(label, bar, score);
        list.appendChild(row);
    });
    container.hidden = false;
}

function renderKeyframes(keyframes, facesDetected) {
    const container = document.getElementById("keyframes");
    if (!container) return;

    currentKeyframes = Array.isArray(keyframes) ? keyframes : [];
    container.innerHTML = "";

    const hasAnyHeatmap = currentKeyframes.some((f) => Boolean(f.heatmap_url));
    if (heatmapToggle) heatmapToggle.hidden = !hasAnyHeatmap;
    if (!hasAnyHeatmap) {
        showHeatmapView = false;
        if (heatmapLegend) heatmapLegend.hidden = true;
    }

    if (currentKeyframes.length === 0) {
        container.innerHTML =
            '<div class="empty-frames"><strong>No facial moments extracted</strong><span>Try a clearer video with a visible face.</span></div>';
        return;
    }

    const totalDetected = Number(facesDetected || currentKeyframes.length);
    setText(
        "keyframes-subtitle",
        `Showing ${currentKeyframes.length} key moments from ${totalDetected} detected facial frames`
    );

    currentKeyframes.forEach((frame, index) => {
        const timestamp = formatTimestamp(frameToSeconds(frame.frame_number));
        const card = document.createElement("article");
        card.className = "keyframe";

        const seekBtn = document.createElement("button");
        seekBtn.type = "button";
        seekBtn.className = "keyframe-seek";
        seekBtn.setAttribute("aria-label", `Jump video to ${timestamp}`);
        seekBtn.addEventListener("click", () => seekVideoToFrame(frame, index));

        const media = document.createElement("div");
        media.className = "keyframe-media";

        const img = document.createElement("img");
        img.src = getFrameImageUrl(frame, showHeatmapView);
        img.alt = `Face snapshot at ${timestamp}`;
        img.loading = "lazy";

        const timeBadge = document.createElement("span");
        timeBadge.className = "keyframe-time-badge";
        timeBadge.textContent = timestamp;

        media.append(img, timeBadge);

        const footer = document.createElement("div");
        footer.className = "keyframe-footer";
        const momentLabel = document.createElement("strong");
        momentLabel.textContent = `Moment ${index + 1}`;
        const claritySpan = document.createElement("span");
        claritySpan.textContent = frame.confidence != null ? `${Number(frame.confidence).toFixed(0)}%` : "";
        footer.append(momentLabel, claritySpan);

        seekBtn.append(media, footer);

        const zoomBtn = document.createElement("button");
        zoomBtn.type = "button";
        zoomBtn.className = "keyframe-zoom";
        zoomBtn.setAttribute("aria-label", `Inspect moment ${index + 1} in full view`);
        zoomBtn.innerHTML =
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>';
        zoomBtn.addEventListener("click", (event) => {
            event.stopPropagation();
            openFrameModal(index);
        });

        card.append(seekBtn, zoomBtn);
        container.appendChild(card);
    });
}

function updateResult(result) {
    currentResult = result;
    const verdict = result.verdict || "Unknown";
    const isFake = verdict === "Fake";
    const fakeProbability = Number(result.fake_probability || 0);
    const realProbability = Number(result.real_probability ?? 1 - fakeProbability);
    const confidence = Number(result.confidence || 0);
    const meta = result.metadata || {};
    const scanMode = result.scan_mode || meta.scan_mode || "fast";

    currentVideoFps = Number(meta.fps || 0);
    currentVideoDuration = Number(meta.duration_seconds || 0);

    const displayName = meta.original_filename || meta.filename || "Analyzed video";
    setText("result-subtitle", displayName);
    setText("confidence-score", formatPercent(confidence, 1));
    setText("fake-score", formatPercent(fakeProbability, 1));
    setText("real-score", formatPercent(realProbability, 1));
    updateGauge(confidence, verdict);

    const pill = document.getElementById("verdict-pill");
    if (pill) {
        pill.textContent = isFake ? "Likely Deepfake" : "Likely Authentic";
        pill.className = `pill ${isFake ? "fake" : "real"}`;
    }

    const modeBadge = document.getElementById("result-mode-badge");
    if (modeBadge) {
        modeBadge.textContent = scanMode === "deep" ? "Deep Scan" : "Fast Scan";
        modeBadge.className = `badge-mode mode-${scanMode}`;
        modeBadge.hidden = false;
    }

    setText("verdict-headline", isFake ? "Manipulation Detected" : "Authentic Video");
    setText(
        "verdict-note",
        isFake
            ? "Facial patterns show strong indicators of synthetic alteration."
            : "Facial patterns appear consistent with authentic video footage."
    );

    renderClipBreakdown(result.clip_probabilities);

    setText("meta-duration", formatDuration(meta.duration_seconds));
    setText("meta-resolution", meta.width && meta.height ? `${meta.width} × ${meta.height}` : "--");
    setText("meta-fps", meta.fps ? `${Number(meta.fps).toFixed(1)} fps` : "--");
    setText("meta-frames", meta.total_frames != null ? Number(meta.total_frames).toLocaleString() : "--");
    setText(
        "meta-faces",
        meta.faces_detected != null
            ? String(meta.faces_detected)
            : meta.faces_used != null
            ? String(meta.faces_used)
            : "--"
    );
    setText("meta-elapsed", meta.elapsed_seconds != null ? `${Number(meta.elapsed_seconds).toFixed(2)} s` : "--");

    if (exportJsonButton) exportJsonButton.disabled = false;

    renderKeyframes(result.keyframes, meta.faces_detected);
}

function showVideoInStage(srcUrl) {
    if (preview) {
        preview.src = srcUrl;
        preview.style.display = "block";
    }
    if (dropzoneEmpty) dropzoneEmpty.style.display = "none";
    if (changeFileButton) changeFileButton.hidden = false;
}

function selectVideoFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("video/")) {
        showError("Please choose a valid video file (MP4, MOV, AVI, MKV, or WEBM).");
        return;
    }
    clearError();
    selectedFile = file;
    if (sessionBanner) sessionBanner.hidden = true;
    if (fileName) fileName.textContent = file.name;
    if (fileSize) fileSize.textContent = formatBytes(file.size);
    if (analyzeButton) analyzeButton.disabled = false;

    const objectUrl = URL.createObjectURL(file);
    showVideoInStage(objectUrl);
}

async function loadArchivedSession(sessionId) {
    try {
        setStatus("Loading...", "running");
        const response = await fetch(`/api/session/${encodeURIComponent(sessionId)}`);
        const payload = await response.json();
        if (!response.ok || !payload.ok) {
            throw new Error(payload.error || "Saved analysis not found.");
        }
        const result = payload.result;
        const meta = result.metadata || {};
        const displayName = meta.original_filename || meta.filename || "Saved video";

        setScanMode(result.scan_mode || "fast");
        updateResult(result);

        if (fileName) fileName.textContent = displayName;
        if (fileSize) fileSize.textContent = "Loaded from Archive";

        if (result.video_url) {
            showVideoInStage(result.video_url);
        }
        if (sessionBanner && sessionBannerTitle) {
            sessionBannerTitle.textContent = displayName;
            sessionBanner.hidden = false;
        }
        setStatus("Saved Report", "ready");
    } catch (error) {
        showError(error.message);
        setStatus("Error", "error");
    }
}

async function checkEngineHealth() {
    try {
        const res = await fetch("/api/health");
        if (!res.ok) return;
        const data = await res.json();
        if (data.ok && systemStatus && systemStatus.textContent === "Ready") {
            setStatus("Engine Ready", "ready");
        }
    } catch {
        // Ignore transient health errors
    }
}

/* ── Event Listeners ─────────────────────────────────────────────────────── */

modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setScanMode(btn.dataset.mode));
});

function triggerFilePicker() {
    if (input) input.click();
}

if (chooseButton) {
    chooseButton.addEventListener("click", (event) => {
        event.stopPropagation();
        triggerFilePicker();
    });
}
if (browseInlineButton) browseInlineButton.addEventListener("click", triggerFilePicker);
if (changeFileButton) changeFileButton.addEventListener("click", triggerFilePicker);

if (dropzoneEmpty) {
    dropzoneEmpty.addEventListener("click", triggerFilePicker);
    dropzoneEmpty.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            triggerFilePicker();
        }
    });
}

if (input) {
    input.addEventListener("change", () => {
        if (input.files && input.files[0]) {
            selectVideoFile(input.files[0]);
        }
    });
}

// Full-stage & form drag-and-drop
[videoStage, form].filter(Boolean).forEach((zone) => {
    zone.addEventListener("dragenter", (event) => {
        event.preventDefault();
        dragDepth += 1;
        if (videoStage) videoStage.classList.add("is-dragging");
        if (dragOverlay && preview && preview.style.display === "block") {
            dragOverlay.hidden = false;
        }
    });

    zone.addEventListener("dragover", (event) => {
        event.preventDefault();
    });

    zone.addEventListener("dragleave", (event) => {
        event.preventDefault();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0) {
            if (videoStage) videoStage.classList.remove("is-dragging");
            if (dragOverlay) dragOverlay.hidden = true;
        }
    });

    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        dragDepth = 0;
        if (videoStage) videoStage.classList.remove("is-dragging");
        if (dragOverlay) dragOverlay.hidden = true;
        const dropped = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
        if (dropped) {
            selectVideoFile(dropped);
        }
    });
});

// Sync active keyframe card as video plays
if (preview) {
    preview.addEventListener("loadedmetadata", () => {
        if (Number.isFinite(preview.duration) && preview.duration > 0) {
            currentVideoDuration = preview.duration;
        }
    });

    preview.addEventListener("timeupdate", () => {
        if (!currentKeyframes.length) return;
        const now = preview.currentTime;
        let closestIndex = 0;
        let closestDiff = Infinity;
        currentKeyframes.forEach((frame, idx) => {
            const diff = Math.abs(frameToSeconds(frame.frame_number) - now);
            if (diff < closestDiff) {
                closestDiff = diff;
                closestIndex = idx;
            }
        });
        setActiveKeyframe(closestIndex);
    });
}

if (frameModalClose) frameModalClose.addEventListener("click", closeFrameModal);
if (frameModalHeatmapBtn) {
    frameModalHeatmapBtn.addEventListener("click", () => {
        modalShowHeatmap = !modalShowHeatmap;
        updateModalImage();
    });
}
heatmapToggleButtons.forEach((btn) => {
    btn.addEventListener("click", () => setHeatmapView(btn.dataset.view === "heatmap"));
});
if (frameModalJump) {
    frameModalJump.addEventListener("click", () => {
        if (activeModalIndex >= 0 && currentKeyframes[activeModalIndex]) {
            const idx = activeModalIndex;
            const frame = currentKeyframes[idx];
            closeFrameModal();
            seekVideoToFrame(frame, idx);
        }
    });
}
if (frameModal) {
    frameModal.addEventListener("click", (event) => {
        if (event.target === frameModal) closeFrameModal();
    });
}

document.addEventListener("keydown", (event) => {
    if (!frameModal || frameModal.hidden) return;
    if (event.key === "Escape") {
        closeFrameModal();
    } else if (event.key === "ArrowRight" && currentKeyframes.length > 1) {
        openFrameModal((activeModalIndex + 1) % currentKeyframes.length);
    } else if (event.key === "ArrowLeft" && currentKeyframes.length > 1) {
        openFrameModal((activeModalIndex - 1 + currentKeyframes.length) % currentKeyframes.length);
    }
});

if (form) {
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        clearError();
        if (!selectedFile) return;

        const mode = getScanMode();
        const data = new FormData();
        data.append("video", selectedFile);
        data.append("scan_mode", mode);

        try {
            setLoading(true);
            setStatus(mode === "deep" ? "Deep Scanning..." : "Analyzing...", "running");
            const response = await fetch("/api/analyze", {
                method: "POST",
                body: data,
            });
            const payload = await response.json();
            if (!response.ok || !payload.ok) {
                throw new Error(payload.error || "Unable to analyze this video.");
            }
            updateResult(payload.result);
            setStatus("Complete", "ready");
        } catch (error) {
            showError(error.message);
            setStatus("Error", "error");
        } finally {
            setLoading(false);
        }
    });
}

if (exportJsonButton) {
    exportJsonButton.addEventListener("click", () => {
        if (!currentResult) return;
        const meta = currentResult.metadata || {};
        const baseName = String(meta.original_filename || "analysis")
            .replace(/\.[^.]+$/, "")
            .replace(/[^A-Za-z0-9_-]+/g, "_")
            .slice(0, 48);
        const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `deepfake_report_${baseName || "result"}.json`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    });
}

const params = new URLSearchParams(window.location.search);
const requestedSession = params.get("session");
if (requestedSession) {
    loadArchivedSession(requestedSession);
} else {
    checkEngineHealth();
}

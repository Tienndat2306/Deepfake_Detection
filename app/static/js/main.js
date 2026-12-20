const form = document.getElementById("analyze-form");
const input = document.getElementById("video-input");
const scanModeInput = document.getElementById("scan-mode-input");
const modeButtons = document.querySelectorAll(".mode-option");
const chooseButton = document.getElementById("choose-file");
const analyzeButton = document.getElementById("analyze-button");
const exportJsonButton = document.getElementById("export-json-button");
const fileName = document.getElementById("file-name");
const fileSize = document.getElementById("file-size");
const preview = document.getElementById("video-preview");
const emptyPreview = document.getElementById("empty-preview");
const systemStatus = document.getElementById("system-status");
const systemDetail = document.getElementById("system-detail");
const statusDot = document.getElementById("status-dot");
const heroSubtitle = document.getElementById("hero-subtitle");
const sessionBanner = document.getElementById("session-banner");
const sessionBannerTitle = document.getElementById("session-banner-title");
const frameModal = document.getElementById("frame-modal");
const frameModalImage = document.getElementById("frame-modal-image");
const frameModalCaption = document.getElementById("frame-modal-caption");
const frameModalClose = document.getElementById("frame-modal-close");

let currentResult = null;
let selectedFile = null;

function formatPercent(value) {
    return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    return `${(bytes / Math.pow(1024, index)).toFixed(index === 0 ? 0 : 2)} ${units[index]}`;
}

function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
}

function setStatus(title, detail = "", state = "ready") {
    if (systemStatus) systemStatus.textContent = title;
    if (systemDetail) systemDetail.textContent = detail;
    if (statusDot) {
        statusDot.className = `status-dot status-${state}`;
    }
}

function showError(message) {
    const existing = document.querySelector(".toast");
    if (existing) existing.remove();
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    if (form) form.insertAdjacentElement("afterend", toast);
}

function clearError() {
    const existing = document.querySelector(".toast");
    if (existing) existing.remove();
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
                ? "Deep Scan evaluates 3 temporal clips across the full video for higher stability and per-clip scoring."
                : "Upload a video to run Fast Scan (1 clip) or switch to Deep Scan (3 clips) for multi-clip forensic analysis.";
    }
}

function setLoading(isLoading) {
    if (!analyzeButton) return;
    analyzeButton.disabled = isLoading || !selectedFile;
    const modeLabel = getScanMode() === "deep" ? "Deep Scanning (3 clips)..." : "Analyzing...";
    analyzeButton.textContent = isLoading ? modeLabel : "Analyze";
}

function openFrameModal(frame) {
    if (!frameModal || !frameModalImage || !frameModalCaption) return;
    frameModalImage.src = frame.thumbnail_url;
    frameModalImage.alt = `Frame ${frame.frame_number}`;
    const conf = frame.confidence != null ? ` · Face confidence ${Number(frame.confidence).toFixed(1)}%` : "";
    frameModalCaption.textContent = `Frame ${frame.frame_number}${conf}`;
    frameModal.hidden = false;
    document.body.classList.add("modal-open");
}

function closeFrameModal() {
    if (!frameModal || !frameModalImage) return;
    frameModal.hidden = true;
    frameModalImage.src = "";
    document.body.classList.remove("modal-open");
}

function renderClipBreakdown(clipProbs, scanMode) {
    const container = document.getElementById("clip-breakdown");
    const list = document.getElementById("clip-list");
    const note = document.getElementById("clip-breakdown-note");
    if (!container || !list) return;

    if (!Array.isArray(clipProbs) || clipProbs.length <= 1) {
        container.hidden = true;
        list.innerHTML = "";
        return;
    }

    const labels = clipProbs.length === 3 ? ["Clip 1 (Start)", "Clip 2 (Middle)", "Clip 3 (End)"] : [];
    if (note) {
        note.textContent = `Averaged across ${clipProbs.length} clips (${scanMode === "deep" ? "Deep Scan" : "Multi-clip"})`;
    }
    list.innerHTML = "";
    clipProbs.forEach((prob, idx) => {
        const pct = Math.max(0, Math.min(100, Number(prob) * 100));
        const row = document.createElement("div");
        row.className = "clip-row";

        const label = document.createElement("span");
        label.className = "clip-label";
        label.textContent = labels[idx] || `Clip ${idx + 1}`;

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

function updateResult(result) {
    currentResult = result;
    const verdict = result.verdict || "Unknown";
    const fakeProbability = Number(result.fake_probability || 0);
    const realProbability = Number(result.real_probability ?? 1 - fakeProbability);
    const confidence = Number(result.confidence || 0);
    const meta = result.metadata || {};
    const scanMode = result.scan_mode || meta.scan_mode || "fast";
    const numClips = Number(result.num_clips || meta.num_clips || 1);
    const modeLabel = scanMode === "deep" ? `Deep Scan (${numClips} clips)` : `Fast Scan (${numClips} clip)`;

    setText("result-subtitle", `Session ${result.session_id}`);
    setText("fake-score", formatPercent(fakeProbability));
    setText("real-score", formatPercent(realProbability));
    setText("confidence-score", formatPercent(confidence));

    const fakeMeter = document.getElementById("fake-meter");
    if (fakeMeter) {
        fakeMeter.style.width = `${Math.round(fakeProbability * 100)}%`;
        fakeMeter.className = fakeProbability >= 0.5 ? "meter-fake" : "meter-real";
    }

    const modeBadge = document.getElementById("result-mode-badge");
    if (modeBadge) {
        modeBadge.textContent = scanMode === "deep" ? `DEEP · ${numClips} CLIPS` : "FAST · 1 CLIP";
        modeBadge.className = `badge-mode mode-${scanMode}`;
        modeBadge.hidden = false;
    }

    const pill = document.getElementById("verdict-pill");
    if (pill) {
        pill.textContent = verdict;
        pill.className = `pill ${verdict.toLowerCase()}`;
    }

    renderClipBreakdown(result.clip_probabilities, scanMode);

    setText("meta-mode", modeLabel);
    setText("meta-frames", meta.total_frames ?? "--");
    setText("meta-resolution", meta.width && meta.height ? `${meta.width} x ${meta.height}` : "--");
    setText("meta-duration", meta.duration_seconds ? `${Number(meta.duration_seconds).toFixed(2)}s` : "--");
    setText("meta-elapsed", meta.elapsed_seconds != null ? `${Number(meta.elapsed_seconds).toFixed(2)}s` : "--");
    setText("meta-device", meta.device ? String(meta.device).toUpperCase() : "--");

    if (exportJsonButton) {
        exportJsonButton.disabled = false;
    }

    const frames = document.getElementById("keyframes");
    if (!frames) return;
    frames.innerHTML = "";
    if (!result.keyframes || result.keyframes.length === 0) {
        frames.innerHTML = '<div class="empty-frames">No keyframes extracted!</div>';
        return;
    }

    setText(
        "keyframes-subtitle",
        `${result.keyframes.length} representative aligned face crops (${meta.faces_detected || result.keyframes.length} detected)`
    );

    result.keyframes.forEach((frame) => {
        const item = document.createElement("article");
        item.className = "keyframe";

        const button = document.createElement("button");
        button.className = "keyframe-preview";
        button.type = "button";
        button.setAttribute("aria-label", `Open frame ${frame.frame_number}`);

        const image = document.createElement("img");
        image.src = frame.thumbnail_url;
        image.alt = `Frame ${frame.frame_number}`;
        button.appendChild(image);
        button.addEventListener("click", () => openFrameModal(frame));

        const footer = document.createElement("footer");
        const frameNumber = document.createElement("span");
        frameNumber.textContent = `Frame ${frame.frame_number}`;
        const confSpan = document.createElement("span");
        confSpan.textContent = `${Number(frame.confidence || 0).toFixed(1)}%`;
        footer.append(frameNumber, confSpan);

        item.append(button, footer);
        frames.appendChild(item);
    });
}

function selectVideoFile(file) {
    if (!file) return;
    clearError();
    selectedFile = file;
    if (sessionBanner) sessionBanner.hidden = true;
    if (fileName) fileName.textContent = file.name;
    if (fileSize) fileSize.textContent = formatBytes(file.size);
    if (analyzeButton) analyzeButton.disabled = false;

    const url = URL.createObjectURL(file);
    if (preview) {
        preview.src = url;
        preview.style.display = "block";
    }
    if (emptyPreview) {
        emptyPreview.style.display = "none";
    }
}

async function loadArchivedSession(sessionId) {
    try {
        setStatus("LOADING", `Session ${sessionId}`, "running");
        const response = await fetch(`/api/session/${encodeURIComponent(sessionId)}`);
        const payload = await response.json();
        if (!response.ok || !payload.ok) {
            throw new Error(payload.error || "Session not found.");
        }
        const result = payload.result;
        const meta = result.metadata || {};
        const displayName = meta.original_filename || meta.filename || result.session_id;

        setScanMode(result.scan_mode || "fast");
        updateResult(result);

        if (fileName) fileName.textContent = displayName;
        if (fileSize) fileSize.textContent = `Archived session · ${result.session_id}`;

        if (result.video_url && preview) {
            preview.src = result.video_url;
            preview.style.display = "block";
            if (emptyPreview) emptyPreview.style.display = "none";
        }
        if (sessionBanner && sessionBannerTitle) {
            sessionBannerTitle.textContent = `${displayName} (${result.session_id})`;
            sessionBanner.hidden = false;
        }
        setStatus("ARCHIVED", `Loaded ${result.session_id}`, "ready");
    } catch (error) {
        showError(error.message);
        setStatus("ERROR", error.message, "error");
    }
}

async function fetchHealth() {
    try {
        const res = await fetch("/api/health");
        if (!res.ok) return;
        const data = await res.json();
        if (data.ok && systemStatus && systemStatus.textContent === "READY") {
            setStatus("READY", `Device: ${String(data.device || "cpu").toUpperCase()}`, "ready");
        }
    } catch {
        // Ignore transient health check failures
    }
}

modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setScanMode(btn.dataset.mode));
});

if (frameModalClose) {
    frameModalClose.addEventListener("click", closeFrameModal);
}

if (frameModal) {
    frameModal.addEventListener("click", (event) => {
        if (event.target === frameModal) closeFrameModal();
    });
}

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && frameModal && !frameModal.hidden) {
        closeFrameModal();
    }
});

if (chooseButton && input) {
    chooseButton.addEventListener("click", () => input.click());
}

if (input) {
    input.addEventListener("change", () => {
        if (input.files && input.files[0]) {
            selectVideoFile(input.files[0]);
        }
    });
}

if (form) {
    ["dragenter", "dragover"].forEach((evtName) => {
        form.addEventListener(evtName, (event) => {
            event.preventDefault();
            form.classList.add("is-dragging");
        });
    });

    ["dragleave", "drop"].forEach((evtName) => {
        form.addEventListener(evtName, (event) => {
            event.preventDefault();
            form.classList.remove("is-dragging");
        });
    });

    form.addEventListener("drop", (event) => {
        const dropped = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
        if (dropped) {
            selectVideoFile(dropped);
        }
    });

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
            setStatus(
                "RUNNING",
                mode === "deep" ? "Deep Scan (3 clips) in progress..." : "Fast Scan (1 clip) in progress...",
                "running"
            );
            const response = await fetch("/api/analyze", {
                method: "POST",
                body: data,
            });
            const payload = await response.json();
            if (!response.ok || !payload.ok) {
                throw new Error(payload.error || "Failed to analyze video.");
            }
            updateResult(payload.result);
            const elapsed = payload.result.metadata && payload.result.metadata.elapsed_seconds;
            setStatus("DONE", elapsed != null ? `Completed in ${Number(elapsed).toFixed(2)}s` : "Completed", "ready");
        } catch (error) {
            showError(error.message);
            setStatus("ERROR", "Analysis failed", "error");
        } finally {
            setLoading(false);
        }
    });
}

if (exportJsonButton) {
    exportJsonButton.addEventListener("click", () => {
        if (!currentResult) return;
        const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `deepfake_report_${currentResult.session_id || "result"}.json`;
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
    fetchHealth();
}

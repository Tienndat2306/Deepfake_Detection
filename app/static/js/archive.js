const archiveList = document.getElementById("archive-list");
const archiveToast = document.getElementById("archive-toast");
const searchInput = document.getElementById("archive-search");
const verdictFilter = document.getElementById("filter-verdict");
const modeFilter = document.getElementById("filter-mode");
const refreshButton = document.getElementById("refresh-archive");
const clearAllButton = document.getElementById("clear-all-button");

const statTotal = document.getElementById("stat-total");
const statTotalLimit = document.getElementById("stat-total-limit");
const statFake = document.getElementById("stat-fake");
const statReal = document.getElementById("stat-real");
const statStorage = document.getElementById("stat-storage");
const statStorageLimit = document.getElementById("stat-storage-limit");
const storageBarFill = document.getElementById("storage-bar-fill");

let searchTimer = null;

function formatBytes(bytes) {
    const val = Number(bytes || 0);
    if (val <= 0) return "0 MB";
    const units = ["B", "KB", "MB", "GB"];
    const idx = Math.min(Math.floor(Math.log(val) / Math.log(1024)), units.length - 1);
    const decimals = idx <= 1 ? 0 : idx === 2 ? 1 : 2;
    return `${(val / Math.pow(1024, idx)).toFixed(decimals)} ${units[idx]}`;
}

function showArchiveError(message) {
    if (!archiveToast) return;
    archiveToast.textContent = message;
    archiveToast.hidden = false;
}

function clearArchiveError() {
    if (!archiveToast) return;
    archiveToast.hidden = true;
    archiveToast.textContent = "";
}

function formatPercent(value) {
    return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function formatDate(isoText) {
    if (!isoText) return "--";
    const parsed = new Date(isoText);
    if (Number.isNaN(parsed.getTime())) return isoText;
    return parsed.toLocaleString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
    });
}

async function exportSessionJson(sessionId, filename) {
    try {
        const res = await fetch(`/api/session/${encodeURIComponent(sessionId)}`);
        const payload = await res.json();
        if (!res.ok || !payload.ok) {
            throw new Error(payload.error || "Unable to export report.");
        }
        const safeName = String(filename || "report")
            .replace(/\.[^.]+$/, "")
            .replace(/[^A-Za-z0-9_-]+/g, "_")
            .slice(0, 48);
        const blob = new Blob([JSON.stringify(payload.result, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `deepfake_report_${safeName || sessionId}.json`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    } catch (error) {
        showArchiveError(error.message);
    }
}

async function deleteSession(sessionId, filename) {
    const confirmed = window.confirm(`Remove "${filename}" from your history?`);
    if (!confirmed) return;

    try {
        clearArchiveError();
        const res = await fetch(`/api/session/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
        const payload = await res.json();
        if (!res.ok || !payload.ok) {
            throw new Error(payload.error || "Unable to delete this record.");
        }
        await loadArchive();
    } catch (error) {
        showArchiveError(error.message);
    }
}

function renderSessions(sessions, stats) {
    const total = Number(stats.total ?? 0);
    const maxSessions = Number(stats.max_sessions ?? 30);
    const totalBytes = Number(stats.total_bytes ?? 0);
    const maxBytes = Number(stats.max_bytes ?? 500 * 1024 * 1024);

    if (statTotal) statTotal.textContent = String(total);
    if (statTotalLimit) statTotalLimit.textContent = `Keeps up to ${maxSessions} recent`;
    if (statFake) statFake.textContent = String(stats.fake_count ?? 0);
    if (statReal) statReal.textContent = String(stats.real_count ?? 0);

    if (statStorage) statStorage.textContent = formatBytes(totalBytes);
    if (statStorageLimit) {
        const pct = maxBytes > 0 ? Math.min(100, Math.round((totalBytes / maxBytes) * 100)) : 0;
        statStorageLimit.textContent = `${pct}% of ${formatBytes(maxBytes)} · Auto-cleanup`;
        if (storageBarFill) {
            storageBarFill.style.width = `${pct}%`;
            storageBarFill.className = pct >= 90 ? "is-high" : pct >= 75 ? "is-warn" : "";
        }
    }

    if (clearAllButton) clearAllButton.disabled = total === 0;

    if (!archiveList) return;
    archiveList.innerHTML = "";

    if (!sessions || sessions.length === 0) {
        const empty = document.createElement("div");
        empty.className = "archive-empty";
        if ((stats.total ?? 0) === 0) {
            empty.innerHTML =
                '<p>No saved video analyses yet.</p><a href="/dashboard" class="btn btn-primary">Analyze Your First Video</a>';
        } else {
            empty.innerHTML = "<p>No records match your current search or filter.</p>";
        }
        archiveList.appendChild(empty);
        return;
    }

    sessions.forEach((session) => {
        const isFake = String(session.verdict || "").toLowerCase() === "fake";
        const card = document.createElement("article");
        card.className = "archive-item";

        const thumbWrap = document.createElement("a");
        thumbWrap.className = "archive-thumb";
        thumbWrap.href = `/dashboard?session=${encodeURIComponent(session.session_id)}`;
        thumbWrap.setAttribute("aria-label", `Open analysis for ${session.filename}`);
        if (session.thumbnail_url) {
            const img = document.createElement("img");
            img.src = session.thumbnail_url;
            img.alt = session.filename;
            img.loading = "lazy";
            thumbWrap.appendChild(img);
        } else {
            const placeholder = document.createElement("span");
            placeholder.className = "thumb-placeholder";
            placeholder.textContent = "VIDEO";
            thumbWrap.appendChild(placeholder);
        }

        const info = document.createElement("div");
        info.className = "archive-info";

        const titleRow = document.createElement("div");
        titleRow.className = "archive-title-row";

        const title = document.createElement("a");
        title.className = "archive-filename";
        title.href = `/dashboard?session=${encodeURIComponent(session.session_id)}`;
        title.textContent = session.filename;

        const modeBadge = document.createElement("span");
        modeBadge.className = `badge-mode mode-${session.scan_mode || "fast"}`;
        modeBadge.textContent = session.scan_mode === "deep" ? "Deep Scan" : "Fast Scan";

        titleRow.append(title, modeBadge);

        const metaRow = document.createElement("div");
        metaRow.className = "archive-meta-row";
        const parts = [
            formatDate(session.created_at),
            session.duration_seconds ? `${Number(session.duration_seconds).toFixed(1)} s` : null,
            session.width && session.height ? `${session.width} × ${session.height}` : null,
            session.size_bytes ? formatBytes(session.size_bytes) : null,
            session.elapsed_seconds != null ? `Analyzed in ${Number(session.elapsed_seconds).toFixed(2)} s` : null,
        ].filter(Boolean);
        metaRow.textContent = parts.join("  ·  ");

        const scoreRow = document.createElement("div");
        scoreRow.className = "archive-score-row";

        const verdictPill = document.createElement("span");
        verdictPill.className = `pill ${isFake ? "fake" : "real"}`;
        verdictPill.textContent = isFake ? "Likely Deepfake" : "Likely Authentic";

        const probLabel = document.createElement("span");
        probLabel.className = "archive-prob";
        probLabel.textContent = `Risk ${formatPercent(session.fake_probability)} · Confidence ${formatPercent(session.confidence)}`;

        const miniMeter = document.createElement("div");
        miniMeter.className = "mini-meter";
        const miniFill = document.createElement("span");
        const pct = Math.max(0, Math.min(100, Number(session.fake_probability || 0) * 100));
        miniFill.style.width = `${pct.toFixed(1)}%`;
        miniFill.className = pct >= 50 ? "is-fake" : "is-real";
        miniMeter.appendChild(miniFill);

        scoreRow.append(verdictPill, probLabel, miniMeter);
        info.append(titleRow, metaRow, scoreRow);

        const actions = document.createElement("div");
        actions.className = "archive-actions";

        const openLink = document.createElement("a");
        openLink.className = "btn btn-primary btn-sm";
        openLink.href = `/dashboard?session=${encodeURIComponent(session.session_id)}`;
        openLink.textContent = "Open";

        const exportBtn = document.createElement("button");
        exportBtn.type = "button";
        exportBtn.className = "btn btn-secondary btn-sm";
        exportBtn.textContent = "Export";
        exportBtn.addEventListener("click", () => exportSessionJson(session.session_id, session.filename));

        const deleteBtn = document.createElement("button");
        deleteBtn.type = "button";
        deleteBtn.className = "btn btn-danger btn-sm";
        deleteBtn.textContent = "Delete";
        deleteBtn.addEventListener("click", () => deleteSession(session.session_id, session.filename));

        actions.append(openLink, exportBtn, deleteBtn);

        card.append(thumbWrap, info, actions);
        archiveList.appendChild(card);
    });
}

async function loadArchive() {
    clearArchiveError();
    const params = new URLSearchParams();
    if (searchInput && searchInput.value.trim()) params.set("q", searchInput.value.trim());
    if (verdictFilter && verdictFilter.value) params.set("verdict", verdictFilter.value);
    if (modeFilter && modeFilter.value) params.set("mode", modeFilter.value);

    const query = params.toString() ? `?${params.toString()}` : "";
    try {
        const res = await fetch(`/api/sessions${query}`);
        const payload = await res.json();
        if (!res.ok || !payload.ok) {
            throw new Error(payload.error || "Unable to load saved analyses.");
        }
        renderSessions(payload.sessions || [], payload.stats || {});
    } catch (error) {
        showArchiveError(error.message);
        if (archiveList) {
            archiveList.innerHTML = '<div class="archive-empty">Could not load saved analyses.</div>';
        }
    }
}

if (searchInput) {
    searchInput.addEventListener("input", () => {
        if (searchTimer) clearTimeout(searchTimer);
        searchTimer = setTimeout(loadArchive, 200);
    });
}

if (verdictFilter) verdictFilter.addEventListener("change", loadArchive);
if (modeFilter) modeFilter.addEventListener("change", loadArchive);
if (refreshButton) refreshButton.addEventListener("click", loadArchive);

if (clearAllButton) {
    clearAllButton.addEventListener("click", async () => {
        const confirmed = window.confirm("Remove all saved analyses and uploaded videos? This cannot be undone.");
        if (!confirmed) return;
        try {
            clearArchiveError();
            const res = await fetch("/api/sessions", { method: "DELETE" });
            const payload = await res.json();
            if (!res.ok || !payload.ok) {
                throw new Error(payload.error || "Unable to clear archive.");
            }
            await loadArchive();
        } catch (error) {
            showArchiveError(error.message);
        }
    });
}

loadArchive();

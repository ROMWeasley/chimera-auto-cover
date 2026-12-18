/* Stage viewport metadata, source resolution, and streaming Drag & Drop upload. */

import { formatBytes, formatDuration } from "./dom.js";

function findArtifact(workspace, name) {
  for (const stage of workspace.stages || []) {
    for (const art of stage.artifacts || []) {
      if (art.name === name) {
        return art;
      }
    }
  }
  return null;
}

export function resolveAvailableSources(workspace, rev) {
  const origAudio = findArtifact(workspace, "audio_48k.wav");
  const dry = findArtifact(workspace, "chimera_dry.wav");
  const coverMp4 = findArtifact(workspace, "cover.mp4");
  const coverWav = findArtifact(workspace, "cover.wav");
  const hasVideo = Boolean(workspace.media_info && workspace.media_info.has_video);
  const coverArt = hasVideo && coverMp4 ? coverMp4 : coverWav || coverMp4;

  const toEntry = (art, label) =>
    art
      ? {
          available: true,
          isVideo: art.mime_type.startsWith("video/"),
          url: `${art.url}?t=${rev}`,
          downloadUrl: art.download_url,
          name: art.name,
          label,
        }
      : { available: false, isVideo: false, url: "", downloadUrl: "", name: "", label };

  let origEntry;
  if (!workspace.has_media) {
    origEntry = toEntry(null, "Original");
  } else if (hasVideo || !origAudio) {
    const rawName = workspace.original_filename || "original_media";
    origEntry = {
      available: true,
      isVideo: hasVideo,
      url: `/api/workspace/media?t=${rev}`,
      downloadUrl: "/api/workspace/media?download=1",
      name: rawName,
      label: `Original input (${rawName})`,
    };
  } else {
    origEntry = toEntry(origAudio, "Original 48 kHz audio (audio_48k.wav)");
  }

  return {
    orig: origEntry,
    dry: toEntry(dry, "Dry CHIMERA vocal (chimera_dry.wav)"),
    cover: toEntry(coverArt, coverArt ? `Final Cover (${coverArt.name})` : "Final Cover"),
  };
}

export function initDropzone(elements, onFileSelected, isBusy) {
  const { emptyState, fileInput } = elements;

  const handleFiles = (files) => {
    if (!files || files.length === 0 || isBusy()) {
      return;
    }
    onFileSelected(files[0]);
  };

  fileInput.addEventListener("change", () => {
    handleFiles(fileInput.files);
    fileInput.value = "";
  });

  emptyState.addEventListener("dragenter", (e) => {
    e.preventDefault();
    if (!isBusy()) {
      emptyState.classList.add("drag-over");
    }
  });

  emptyState.addEventListener("dragover", (e) => {
    e.preventDefault();
  });

  emptyState.addEventListener("dragleave", (e) => {
    if (!emptyState.contains(e.relatedTarget)) {
      emptyState.classList.remove("drag-over");
    }
  });

  emptyState.addEventListener("drop", (e) => {
    e.preventDefault();
    emptyState.classList.remove("drag-over");
    handleFiles(e.dataTransfer && e.dataTransfer.files);
  });
}

export function renderStage(elements, state, { manageMedia = true } = {}) {
  const ws = state.workspace;
  const maxBytes = state.session.max_upload_bytes;
  elements.emptyLimitNote.textContent = `Max streaming upload size: ${formatBytes(maxBytes)} · Local 127.0.0.1 session`;

  if (state.upload.active) {
    elements.uploadProgressBox.hidden = false;
    const total = state.upload.total || 0;
    const pct = total > 0 ? Math.min(100, Math.round((state.upload.loaded / total) * 100)) : 0;
    elements.uploadProgress.value = pct;
    elements.uploadProgressLabel.textContent =
      total > 0
        ? `Uploading ${state.upload.filename}: ${pct}% (${formatBytes(state.upload.loaded)} / ${formatBytes(total)})`
        : `Uploading ${state.upload.filename}: ${formatBytes(state.upload.loaded)}…`;
  } else {
    elements.uploadProgressBox.hidden = true;
  }

  if (!ws.has_media) {
    elements.emptyState.hidden = false;
    elements.activeStage.hidden = true;
    if (manageMedia) {
      clearMediaElement(elements.stageVideo);
      clearMediaElement(elements.stageAudio);
    }
    return;
  }

  elements.emptyState.hidden = true;
  elements.activeStage.hidden = false;

  const mi = ws.media_info || {};
  const parts = [formatDuration(mi.duration_sec || 0)];
  parts.push(mi.has_video ? `Video ${mi.video_width || "?"}x${mi.video_height || "?"}` : "Audio-only");
  if (ws.resolved_language) {
    parts.push(`Lang: ${ws.resolved_language.toUpperCase()}`);
  }
  elements.stageFilename.textContent = ws.original_filename || "Uploaded media";
  elements.stageTrackMeta.textContent = parts.join(" · ");

  elements.mp4StaleBar.hidden = !ws.mp4_stale;
  elements.btnStaleRemux.disabled = Boolean(state.activeJob || state.upload.active);
  elements.btnClearWorkspace.disabled = Boolean(state.activeJob || state.upload.active);

  const sources = resolveAvailableSources(ws, state.mediaRevision);
  let activeKey = state.selectedSource;
  if (activeKey === "auto" || !sources[activeKey] || !sources[activeKey].available) {
    activeKey = sources.cover.available ? "cover" : sources.dry.available ? "dry" : "orig";
  }

  for (const btn of elements.sourceButtons) {
    const key = btn.dataset.source;
    const avail = Boolean(sources[key] && sources[key].available);
    btn.disabled = !avail;
    btn.classList.toggle("active", key === activeKey && avail);
  }

  const chosen = sources[activeKey];
  if (!chosen || !chosen.available) {
    elements.viewportLabel.textContent = "Media loaded. Run Ingest or Full Pipeline to preview audio.";
    elements.stageDownload.hidden = true;
    if (manageMedia) {
      clearMediaElement(elements.stageVideo);
      clearMediaElement(elements.stageAudio);
    }
    elements.mediaEmptyNote.hidden = false;
    elements.mediaEmptyNote.textContent = "Click Run Full Pipeline above or open Stage Inspector to run individual stages.";
    return;
  }

  elements.viewportLabel.textContent = chosen.label;
  elements.stageDownload.hidden = false;
  elements.stageDownload.href = chosen.downloadUrl;
  elements.stageDownload.setAttribute("download", chosen.name);
  elements.mediaEmptyNote.hidden = true;

  if (manageMedia) {
    if (chosen.isVideo) {
      clearMediaElement(elements.stageAudio);
      assignMediaSource(elements.stageVideo, chosen.url);
    } else {
      clearMediaElement(elements.stageVideo);
      assignMediaSource(elements.stageAudio, chosen.url);
    }
  }
}

function assignMediaSource(mediaEl, url) {
  mediaEl.hidden = false;
  if (mediaEl.dataset.currentSrc !== url) {
    mediaEl.dataset.currentSrc = url;
    mediaEl.src = url;
  }
}

function clearMediaElement(mediaEl) {
  if (!mediaEl.hidden || mediaEl.dataset.currentSrc) {
    mediaEl.pause();
    mediaEl.removeAttribute("src");
    delete mediaEl.dataset.currentSrc;
    mediaEl.load();
    mediaEl.hidden = true;
  }
}

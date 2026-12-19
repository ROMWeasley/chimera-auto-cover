/* Main entry point for Chimera Auto-Cover Web Studio. */

import { createAbPlayer } from "./js/ab_player.js";
import * as api from "./js/api.js";
import { el, formatDuration, setChildren } from "./js/dom.js";
import { renderLicensesDrawer, renderMixConsole, renderModelManager } from "./js/drawers.js";
import { renderRibbon } from "./js/ribbon.js";
import { initDropzone, renderStage } from "./js/stage_basic.js";
import { renderStageInspector } from "./js/stage_inspector.js";
import {
  buildPreparePayload,
  buildRemixPayload,
  buildSynthesizePayload,
  canonicalStageId,
  createInitialState,
  STAGE_META,
} from "./js/state.js";

const THEME_STORAGE_KEY = "chimera_theme";

const state = createInitialState();
let uploadHandle = null;
let jobStreamUnsub = null;
let modelStreamUnsub = null;
let lastAnnouncedKey = "";
let refreshPromise = null;
let pendingRefreshSyncLyrics = false;
let pendingRefreshTimeline = false;

const els = {
  srStatus: document.getElementById("sr-status"),
  fileInput: document.getElementById("file-input"),
  btnChooseFile: document.getElementById("btn-choose-file"),
  btnEmptyChoose: document.getElementById("btn-empty-choose"),
  btnEmptyModels: document.getElementById("btn-empty-models"),
  btnCancelUpload: document.getElementById("btn-cancel-upload"),
  quickLang: document.getElementById("quick-lang"),
  quickVoice: document.getElementById("quick-voice"),
  btnRunFull: document.getElementById("btn-run-full"),
  btnTheme: document.getElementById("btn-theme"),
  btnFooterLicenses: document.getElementById("btn-footer-licenses"),
  drawerButtons: Array.from(document.querySelectorAll("[data-drawer]")),
  modalButtons: Array.from(document.querySelectorAll("[data-modal]")),
  statusBanner: document.getElementById("status-banner"),
  pipelineRibbon: document.getElementById("pipeline-ribbon"),
  mainWorkspace: document.getElementById("main-workspace"),
  emptyState: document.getElementById("empty-state"),
  emptyLimitNote: document.getElementById("empty-limit-note"),
  uploadProgressBox: document.getElementById("upload-progress-box"),
  uploadProgress: document.getElementById("upload-progress"),
  uploadProgressLabel: document.getElementById("upload-progress-label"),
  activeStage: document.getElementById("active-stage"),
  stageFilename: document.getElementById("stage-filename"),
  stageTrackMeta: document.getElementById("stage-track-meta"),
  viewButtons: Array.from(document.querySelectorAll("[data-view]")),
  sourceButtons: Array.from(document.querySelectorAll("[data-source]")),
  btnShowDrawer: document.getElementById("btn-show-drawer"),
  btnClearWorkspace: document.getElementById("btn-clear-workspace"),
  mp4StaleBar: document.getElementById("mp4-stale-bar"),
  btnStaleRemux: document.getElementById("btn-stale-remux"),
  mediaViewport: document.getElementById("media-viewport"),
  viewportLabel: document.getElementById("viewport-label"),
  stageDownload: document.getElementById("stage-download"),
  stageVideo: document.getElementById("stage-video"),
  stageAudio: document.getElementById("stage-audio"),
  stageWaveWrap: document.getElementById("stage-wave-wrap"),
  stageWaveCanvas: document.getElementById("stage-wave-canvas"),
  stageHead2dWrap: document.getElementById("stage-head2d-wrap"),
  stageHead3dWrap: document.getElementById("stage-head3d-wrap"),
  syncSlot: document.getElementById("stage-sync-slot"),
  mediaEmptyNote: document.getElementById("media-empty-note"),
  drawer: document.getElementById("drawer"),
  drawerHeading: document.getElementById("drawer-heading"),
  drawerBody: document.getElementById("drawer-body"),
  btnCloseDrawer: document.getElementById("btn-close-drawer"),
  utilityModal: document.getElementById("utility-modal"),
  modalHeading: document.getElementById("modal-heading"),
  modalBody: document.getElementById("modal-body"),
  btnCloseModal: document.getElementById("btn-close-modal"),
};

function announce(text, key = "") {
  if (!text || (key && key === lastAnnouncedKey)) {
    return;
  }
  if (key) {
    lastAnnouncedKey = key;
  }
  els.srStatus.textContent = text;
}

function setBanner(tone, message, { progress = null, warnings = [], actions = [] } = {}) {
  state.banner = { tone, message, progress, warnings, actions };
  renderBanner();
}

function clearBanner() {
  state.banner = null;
  renderBanner();
}

function renderBanner() {
  if (state.activeJob && state.activeJob.status === "running") {
    const j = state.activeJob;
    const pct = j.total ? Math.min(100, Math.round(((j.done || 0) / j.total) * 100)) : null;
    const elapsed = j.started_at ? ` · ${formatDuration(Math.max(0, Date.now() / 1000 - j.started_at))}` : "";
    const label = `${j.stage ? `[${j.stage}] ` : ""}${j.message || "Running…"}${elapsed}`;

    els.statusBanner.hidden = false;
    els.statusBanner.className = "status-banner tone-info";
    setChildren(
      els.statusBanner,
      el(
        "div",
        { className: "status-row" },
        el("div", { className: "status-main", textContent: label }),
        el(
          "div",
          { className: "status-actions" },
          el("button", {
            type: "button",
            className: "btn-danger",
            textContent: "Cancel",
            onClick: () => actions.cancelJob(j.job_id),
          })
        )
      ),
      el("progress", pct !== null ? { max: 100, value: pct } : { max: 100 }),
      j.warnings && j.warnings.length
        ? el(
            "ul",
            { className: "status-warnings" },
            j.warnings.map((w) => el("li", { textContent: w }))
          )
        : null
    );
    return;
  }

  if (!state.banner) {
    els.statusBanner.hidden = true;
    setChildren(els.statusBanner);
    return;
  }

  const b = state.banner;
  els.statusBanner.hidden = false;
  els.statusBanner.className = `status-banner tone-${b.tone || "info"}`;
  setChildren(
    els.statusBanner,
    el(
      "div",
      { className: "status-row" },
      el("div", { className: "status-main", textContent: b.message }),
      el(
        "div",
        { className: "status-actions" },
        ...(b.actions || []).map((act) =>
          el("button", { type: "button", className: act.primary ? "btn-primary" : "ghost-pill", textContent: act.label, onClick: act.onClick })
        ),
        el("button", { type: "button", className: "ghost-pill", textContent: "Dismiss", onClick: clearBanner })
      )
    ),
    b.warnings && b.warnings.length
      ? el(
          "ul",
          { className: "status-warnings" },
          b.warnings.map((w) => el("li", { textContent: w }))
        )
      : null
  );
}

function renderTopBar() {
  const busy = Boolean(state.activeJob || state.upload.active);
  const hasMedia = Boolean(state.workspace.has_media);
  const fileName = state.workspace.original_filename || "";
  els.btnChooseFile.textContent = hasMedia ? "Replace File…" : "Choose File…";
  els.btnChooseFile.title = hasMedia
    ? `Current file: ${fileName}. Click to upload a different audio or video file.`
    : "Choose an audio or video file to upload";
  els.btnChooseFile.setAttribute(
    "aria-label",
    hasMedia ? `Replace active file (${fileName})` : "Choose audio or video file"
  );
  els.btnChooseFile.disabled = busy;
  els.btnEmptyChoose.disabled = busy;
  els.btnRunFull.disabled = busy || !hasMedia;
  els.btnShowDrawer.hidden = !hasMedia || Boolean(state.activeDrawer);
  els.quickLang.value = state.config.prepare.language;
  els.quickVoice.value = state.config.plan.voice_preset;
}

function renderDrawer() {
  const mode = state.activeDrawer;
  for (const btn of els.drawerButtons) {
    const active = btn.dataset.drawer === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }

  if (!mode) {
    els.drawer.hidden = true;
    els.mainWorkspace.classList.remove("with-drawer");
    return;
  }

  els.drawer.hidden = false;
  els.mainWorkspace.classList.add("with-drawer");

  if (mode === "stage") {
    const meta = STAGE_META.find((s) => s.id === state.selectedStage) || STAGE_META[0];
    els.drawerHeading.textContent = `Stage ${meta.idx} · ${meta.title}`;
    renderStageInspector(els.drawerBody, state, actions);
  } else if (mode === "mix") {
    els.drawerHeading.textContent = "Instant Mix Console";
    renderMixConsole(els.drawerBody, state, actions);
  }
}

function renderModal() {
  const mode = state.activeModal;
  for (const btn of els.modalButtons) {
    const active = btn.dataset.modal === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  }

  if (!mode) {
    if (els.utilityModal.open) {
      els.utilityModal.close();
    }
    return;
  }

  if (mode === "models") {
    els.modalHeading.textContent = "Local Model Manager";
    renderModelManager(els.modalBody, state, actions);
  } else if (mode === "licenses") {
    els.modalHeading.textContent = "Licenses & Attribution";
    renderLicensesDrawer(els.modalBody, state);
  }

  if (!els.utilityModal.open) {
    els.utilityModal.showModal();
  }
}

const abPlayer = createAbPlayer(els, {
  onStatusError: (msg) => setBanner("error", msg),
});

function renderAll() {
  renderTopBar();
  renderBanner();
  renderRibbon(els.pipelineRibbon, state, (stageId) => {
    state.selectedStage = stageId;
    state.activeDrawer = "stage";
    renderAll();
  });
  renderStage(els, state, { manageMedia: false });
  abPlayer.sync(state);
  renderDrawer();
  renderModal();
}

async function refreshTimeline() {
  if (!state.workspace.has_media) {
    abPlayer.reset();
    return;
  }
  try {
    const tl = await api.getTimeline();
    abPlayer.setTimeline(tl);
  } catch {
    // Keep existing timeline view on transient refresh errors.
  }
}

function scheduleWorkspaceRefresh({ syncLyrics = false, syncTimeline = false } = {}) {
  pendingRefreshSyncLyrics = pendingRefreshSyncLyrics || syncLyrics;
  pendingRefreshTimeline = pendingRefreshTimeline || syncTimeline;
  if (refreshPromise) {
    return refreshPromise;
  }
  refreshPromise = (async () => {
    try {
      while (true) {
        const useLyrics = pendingRefreshSyncLyrics;
        const useTimeline = pendingRefreshTimeline;
        pendingRefreshSyncLyrics = false;
        pendingRefreshTimeline = false;
        await refreshWorkspace({ syncLyrics: useLyrics, syncTimeline: useTimeline });
        if (!pendingRefreshSyncLyrics && !pendingRefreshTimeline) {
          break;
        }
      }
    } finally {
      refreshPromise = null;
    }
  })();
  return refreshPromise;
}

async function refreshWorkspace({ syncLyrics = false, syncTimeline = false } = {}) {
  const ws = await api.getWorkspace();
  const prevRun = state.workspace.run_id;
  state.workspace = ws;
  const runChanged = ws.run_id !== prevRun;
  if (runChanged) {
    state.artifactPreviewCache = {};
    state.selectedSource = "auto";
    state.lyrics = { text: "", savedText: "", customActive: false, loadedForRunId: null };
    if (!ws.has_media) {
      abPlayer.reset();
    }
  }
  if (ws.has_media && ws.has_lyrics && (syncLyrics || state.lyrics.loadedForRunId !== ws.run_id)) {
    const lyr = await api.getLyrics();
    if (lyr.exists) {
      state.lyrics.text = lyr.text;
      state.lyrics.savedText = lyr.text;
      state.lyrics.loadedForRunId = ws.run_id;
    }
  }
  renderAll();
  if (ws.has_media && (syncTimeline || runChanged)) {
    await refreshTimeline();
  }
}

async function refreshModels() {
  const res = await api.getModels();
  state.models = res.models || [];
  renderModal();
}

function attachJobStream(job, { isModel = false } = {}) {
  if (isModel) {
    if (modelStreamUnsub) modelStreamUnsub();
    state.activeModelJob = job;
  } else {
    if (jobStreamUnsub) jobStreamUnsub();
    state.activeJob = job;
    state.runningStage = canonicalStageId(job.stage) || state.runningStage;
  }
  renderAll();

  const unsub = api.subscribeJobEvents(
    job.job_id,
    async (eventName, snap) => {
      if (!snap) return;
      if (isModel) {
        state.activeModelJob = snap;
      } else {
        state.activeJob = snap;
        const prevRunning = state.runningStage;
        const mappedStage = canonicalStageId(snap.stage);
        if (mappedStage) {
          state.runningStage = mappedStage;
        }
        if (
          eventName === "stage_done" ||
          eventName === "stage_cached" ||
          (mappedStage && prevRunning && mappedStage !== prevRunning)
        ) {
          scheduleWorkspaceRefresh({
            syncLyrics: mappedStage === "transcribe" || mappedStage === "align",
            syncTimeline: ["ingest", "analyze", "plan", "render", "mix"].includes(mappedStage || prevRunning || ""),
          });
        }
      }

      if (eventName === "stage_start" && snap.stage) {
        announce(`Running stage ${snap.stage}`, `stage:${snap.job_id}:${snap.stage}`);
      }

      if (snap.status === "done" || snap.status === "failed" || snap.status === "cancelled") {
        if (isModel) {
          state.activeModelJob = null;
          await refreshModels();
        } else {
          state.activeJob = null;
          state.runningStage = null;
          state.mediaRevision += 1;
          await scheduleWorkspaceRefresh({ syncLyrics: true, syncTimeline: true });
        }

        if (snap.status === "done") {
          const msg = isModel ? "Model download verified and ready." : `${snap.kind} completed.`;
          setBanner("info", msg, { warnings: snap.warnings || [] });
          announce(msg, `done:${snap.job_id}`);
        } else if (snap.status === "cancelled") {
          setBanner("warn", `${snap.kind} cancelled.`);
          announce(`${snap.kind} cancelled`, `cancel:${snap.job_id}`);
        } else {
          setBanner("error", snap.error || `${snap.kind} failed.`);
          announce(`Job failed: ${snap.error || snap.kind}`, `fail:${snap.job_id}`);
        }
        return;
      }

      renderTopBar();
      renderBanner();
      if (isModel && state.activeModal === "models") {
        renderModal();
      } else if (!isModel) {
        renderRibbon(els.pipelineRibbon, state, (stageId) => {
          state.selectedStage = stageId;
          state.activeDrawer = "stage";
          renderAll();
        });
      }
    },
    () => {
      if (isModel) {
        state.activeModelJob = null;
      } else {
        state.activeJob = null;
        state.runningStage = null;
      }
      renderAll();
    }
  );

  if (isModel) {
    modelStreamUnsub = unsub;
  } else {
    jobStreamUnsub = unsub;
  }
}

async function runPreflightOrWarn(kind, prepare, synthesize) {
  const pf = await api.postPreflight({ kind, prepare, synthesize });
  if (!pf.ok && pf.missing_models && pf.missing_models.length > 0) {
    setBanner(
      "warn",
      `Missing local model(s): ${pf.missing_models.join(", ")}. Download them in Model Manager first.`,
      {
        warnings: pf.warnings || [],
        actions: [
          {
            label: "Open Model Manager",
            primary: true,
            onClick: () => actions.openModal("models"),
          },
        ],
      }
    );
    announce(`Missing models: ${pf.missing_models.join(", ")}`);
    return false;
  }
  return true;
}

const actions = {
  syncTopQuickControls() {
    renderTopBar();
    abPlayer.syncVoicePreview(state.config.plan);
  },

  openDrawer(mode) {
    state.activeDrawer = mode;
    renderAll();
  },

  openModal(mode) {
    state.activeModal = state.activeModal === mode ? null : mode;
    renderModal();
  },

  closeModal() {
    state.activeModal = null;
    renderModal();
  },

  async saveLyrics() {
    try {
      const res = await api.putLyrics(state.lyrics.text);
      state.lyrics.savedText = res.text;
      state.lyrics.customActive = Boolean(res.text.trim());
      await refreshWorkspace();
      setBanner("info", "Saved lyrics.txt to workspace.");
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async runFullPipeline() {
    try {
      const prepare = buildPreparePayload(state);
      const synthesize = buildSynthesizePayload(state);
      if (!(await runPreflightOrWarn("cover", prepare, synthesize))) return;
      clearBanner();
      const job = await api.submitJob({ kind: "cover", prepare, synthesize, use_cache: true });
      attachJobStream(job);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async runStage(stageId) {
    try {
      const needsPrepare = ["ingest", "separate", "analyze", "transcribe", "align"].includes(stageId);
      const prepare = needsPrepare ? buildPreparePayload(state, { allowAutoWithCustomLyrics: stageId !== "align" }) : {};
      const synthesize = !needsPrepare ? buildSynthesizePayload(state) : {};
      clearBanner();
      const job = await api.submitJob({
        kind: "stage",
        target_stage: stageId,
        prepare,
        synthesize,
        use_cache: true,
      });
      attachJobStream(job);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async runDownstream(stageId) {
    try {
      const meta = STAGE_META.find((s) => s.id === stageId);
      const kind = meta ? meta.downstream : "cover";
      const prepare = kind === "cover" ? buildPreparePayload(state) : {};
      const synthesize = buildSynthesizePayload(state);
      if (!(await runPreflightOrWarn(kind, prepare, synthesize))) return;
      clearBanner();
      const job = await api.submitJob({ kind, prepare, synthesize, use_cache: true });
      attachJobStream(job);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async runRemix() {
    try {
      clearBanner();
      const job = await api.submitJob({ kind: "remix", remix: buildRemixPayload(state, { remuxVideo: false }) });
      attachJobStream(job);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async runRemux() {
    try {
      clearBanner();
      const job = await api.submitJob({ kind: "remux", remix: buildRemixPayload(state, { remuxVideo: true }) });
      attachJobStream(job);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async cancelJob(jobId) {
    try {
      await api.cancelJob(jobId);
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async downloadModel(modelId, force) {
    try {
      clearBanner();
      const job = await api.downloadModel(modelId, force);
      attachJobStream(job, { isModel: true });
    } catch (err) {
      setBanner("error", err.message);
    }
  },

  async verifyModel(modelId) {
    try {
      const res = await api.verifyModel(modelId);
      state.verifyFeedback[modelId] = res.ok ? "SHA-256 verified OK." : `Verification failed: ${res.detail}`;
      await refreshModels();
    } catch (err) {
      state.verifyFeedback[modelId] = err.message;
      renderModal();
    }
  },

  async clearWorkspace() {
    try {
      await api.deleteWorkspace();
      state.selectedSource = "auto";
      state.lyrics = { text: "", savedText: "", customActive: false, loadedForRunId: null };
      clearBanner();
      await refreshWorkspace();
      announce("Workspace cleared");
    } catch (err) {
      setBanner("error", err.message);
    }
  },
};

function applyTheme(theme) {
  const effective =
    theme === "dark" ||
    (theme !== "light" && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches)
      ? "dark"
      : "light";
  document.documentElement.dataset.theme = effective;
  els.btnTheme.textContent = effective === "dark" ? "Theme: Dark" : "Theme: Light";
  els.btnTheme.setAttribute("aria-pressed", effective === "dark" ? "true" : "false");
  abPlayer.refreshTheme();
}

function initTheme() {
  let saved = null;
  try {
    saved = window.localStorage.getItem(THEME_STORAGE_KEY);
  } catch {
    saved = null;
  }
  applyTheme(saved);
  els.btnTheme.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Ignore storage denial in restricted contexts.
    }
  });
}

async function handleFileUpload(file) {
  clearBanner();
  state.upload = { active: true, loaded: 0, total: file.size || 0, filename: file.name };
  renderAll();

  uploadHandle = api.uploadMedia(file, (loaded, total) => {
    state.upload.loaded = loaded;
    state.upload.total = total;
    renderStage(els, state, { manageMedia: false });
  });

  try {
    await uploadHandle.promise;
    state.upload.active = false;
    state.mediaRevision += 1;
    state.selectedStage = "ingest";
    state.activeDrawer = state.activeDrawer || "stage";
    await refreshWorkspace({ syncTimeline: true });
    announce(`Uploaded ${file.name}`);
  } catch (err) {
    state.upload.active = false;
    if (!err.aborted) {
      setBanner("error", err.message);
    }
    renderAll();
  } finally {
    uploadHandle = null;
  }
}

function bindEvents() {
  const openPicker = () => {
    if (!state.activeJob && !state.upload.active) {
      els.fileInput.click();
    }
  };
  els.btnChooseFile.addEventListener("click", openPicker);
  els.btnEmptyChoose.addEventListener("click", openPicker);
  els.btnEmptyModels.addEventListener("click", () => actions.openModal("models"));
  els.btnCancelUpload.addEventListener("click", () => {
    if (uploadHandle) uploadHandle.abort();
  });

  initDropzone(els, handleFileUpload, () => Boolean(state.activeJob || state.upload.active));

  els.quickLang.addEventListener("change", (e) => {
    state.config.prepare.language = e.target.value;
    if (state.activeDrawer === "stage") renderDrawer();
  });
  els.quickVoice.addEventListener("change", (e) => {
    state.config.plan.voice_preset = e.target.value;
    abPlayer.syncVoicePreview(state.config.plan);
    if (state.activeDrawer === "stage") renderDrawer();
  });

  els.btnRunFull.addEventListener("click", () => actions.runFullPipeline());
  els.btnShowDrawer.addEventListener("click", () => {
    state.activeDrawer = state.activeDrawer || "stage";
    renderAll();
  });
  els.btnClearWorkspace.addEventListener("click", () => actions.clearWorkspace());
  els.btnStaleRemux.addEventListener("click", () => actions.runRemux());
  els.btnFooterLicenses.addEventListener("click", () => {
    state.activeModal = "licenses";
    renderModal();
  });

  for (const btn of els.drawerButtons) {
    btn.addEventListener("click", () => actions.openDrawer(btn.dataset.drawer));
  }
  els.btnCloseDrawer.addEventListener("click", () => {
    state.activeDrawer = null;
    renderAll();
  });

  for (const btn of els.modalButtons) {
    btn.addEventListener("click", () => actions.openModal(btn.dataset.modal));
  }
  els.btnCloseModal.addEventListener("click", () => actions.closeModal());
  els.utilityModal.addEventListener("close", () => {
    if (state.activeModal !== null) {
      state.activeModal = null;
      renderModal();
    }
  });
  els.utilityModal.addEventListener("click", (e) => {
    if (e.target === els.utilityModal) {
      actions.closeModal();
    }
  });

  for (const btn of els.sourceButtons) {
    btn.addEventListener("click", () => {
      state.selectedSource = btn.dataset.source;
      renderStage(els, state, { manageMedia: false });
      abPlayer.sync(state);
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !state.activeModal && state.activeDrawer) {
      state.activeDrawer = null;
      renderAll();
    }
  });
}

async function bootstrap() {
  initTheme();
  bindEvents();
  try {
    state.session = await api.initSession();
    const [ws, modelsRes, notices, jobsRes] = await Promise.all([
      api.getWorkspace(),
      api.getModels(),
      api.getNotices(),
      api.getJobs(),
    ]);
    state.workspace = ws;
    state.models = modelsRes.models || [];
    state.notices = notices;
    if (ws.has_media && !state.activeDrawer) {
      state.activeDrawer = "stage";
    }

    if (ws.has_media && ws.has_lyrics) {
      const lyr = await api.getLyrics();
      if (lyr.exists) {
        state.lyrics.text = lyr.text;
        state.lyrics.savedText = lyr.text;
        state.lyrics.loadedForRunId = ws.run_id;
      }
    }

    for (const j of jobsRes.jobs || []) {
      if (j.status === "running") {
        attachJobStream(j, { isModel: j.slot === "model" });
      }
    }
    renderAll();
    if (ws.has_media) {
      await refreshTimeline();
    }
  } catch (err) {
    setBanner("error", `Failed to initialize Web Studio session: ${err.message}`);
  }
}

bootstrap();

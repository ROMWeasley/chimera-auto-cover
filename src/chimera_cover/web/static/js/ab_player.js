/* Unified A/B playback controller, custom transport, view switcher, and sync loop. */

import { getAnatomy } from "./api.js";
import { el, formatDuration, setChildren } from "./dom.js";
import { createHead2dView } from "./head_2d.js";
import { createHead3dView } from "./head_3d.js";
import { createPitchLyricsView } from "./pitch_lyrics.js";
import { resolveAvailableSources } from "./stage_basic.js";
import { createWaveformView } from "./waveform.js";

function hasTeleArtifact(workspace) {
  if (!workspace || !Array.isArray(workspace.stages)) {
    return false;
  }
  for (const stage of workspace.stages) {
    for (const art of stage.artifacts || []) {
      if (art.name === "chimera.tele") {
        return true;
      }
    }
  }
  return false;
}

const KEYBOARD_SEEK_STEP_SEC = 5.0;
const SCRUB_STEPS = 1000;

function isTypingTarget(target) {
  if (!target || !(target instanceof Element)) {
    return false;
  }
  const tag = target.tagName.toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select" || target.isContentEditable;
}

function isInteractiveButton(target) {
  if (!target || !(target instanceof Element)) {
    return false;
  }
  const tag = target.tagName.toLowerCase();
  return tag === "button" || tag === "a" || tag === "summary";
}

function createFullscreenIcon() {
  return el(
    "span",
    { className: "fs-icon", "aria-hidden": "true" },
    el("span", { className: "fs-corner fs-tl" }),
    el("span", { className: "fs-corner fs-tr" }),
    el("span", { className: "fs-corner fs-bl" }),
    el("span", { className: "fs-corner fs-br" })
  );
}

function createTransportDom() {
  const playBtn = el("button", {
    type: "button",
    className: "play-btn",
    "aria-label": "Play",
    "aria-pressed": "false",
    textContent: "\u25B6",
  });

  const waveCanvas = el("canvas", {
    className: "transport-wave-canvas",
    "aria-hidden": "true",
  });
  const scrubRange = el("input", {
    type: "range",
    className: "waveform-range-overlay",
    min: "0",
    max: String(SCRUB_STEPS),
    value: "0",
    "aria-label": "Playback position",
    "aria-valuetext": "0:00.0 of 0:00.0",
  });
  const waveWrap = el("div", { className: "waveform-scrub-wrap" }, waveCanvas, scrubRange);

  const timecodeEl = el("span", { className: "timecode", textContent: "0:00.0 / 0:00.0" });

  const muteBtn = el("button", {
    type: "button",
    className: "ghost-pill mute-btn",
    "aria-label": "Mute audio",
    "aria-pressed": "false",
    textContent: "Vol",
  });
  const volumeRange = el("input", {
    type: "range",
    className: "volume-slider",
    min: "0",
    max: "1",
    step: "0.05",
    value: "1",
    "aria-label": "Volume",
    "aria-valuetext": "100%",
  });
  const fullscreenBtn = el(
    "button",
    {
      type: "button",
      className: "ghost-pill fullscreen-btn",
      "aria-label": "Enter video fullscreen",
      title: "Fullscreen",
      hidden: true,
    },
    createFullscreenIcon()
  );

  const transportEl = el(
    "div",
    { className: "transport", role: "group", "aria-label": "Playback transport" },
    playBtn,
    waveWrap,
    timecodeEl,
    muteBtn,
    volumeRange,
    fullscreenBtn
  );

  return {
    transportEl,
    playBtn,
    waveWrap,
    waveCanvas,
    scrubRange,
    timecodeEl,
    muteBtn,
    volumeRange,
    fullscreenBtn,
  };
}

export function createAbPlayer(els, { onStatusError = null } = {}) {
  const { stageVideo, stageAudio, mediaViewport, stageWaveWrap, stageWaveCanvas, stageHead2dWrap, stageHead3dWrap, syncSlot, viewButtons } = els;

  const karaokeBlock = el("section", { className: "karaoke-block", "aria-label": "Synced lyrics and pitch contour" });
  const t = createTransportDom();
  setChildren(syncSlot, t.transportEl, karaokeBlock);

  let activeEl = null;
  let activeUrl = "";
  let activeIsVideo = false;
  let currentView = "stage";
  let timeline = null;
  let volume = 1.0;
  let muted = false;
  let lastKnownDuration = 0;
  let rafId = 0;
  let pendingSwitch = null;

  const resetMediaEl = (mediaEl) => {
    if (!mediaEl.hidden || mediaEl.dataset.currentSrc) {
      mediaEl.pause();
      mediaEl.removeAttribute("src");
      delete mediaEl.dataset.currentSrc;
      mediaEl.load();
      mediaEl.hidden = true;
    }
  };

  const getDuration = () => {
    if (activeEl && Number.isFinite(activeEl.duration) && activeEl.duration > 0) {
      return activeEl.duration;
    }
    if (timeline && Number.isFinite(timeline.duration_sec) && timeline.duration_sec > 0) {
      return timeline.duration_sec;
    }
    return lastKnownDuration;
  };

  const getCurrentTime = () => (activeEl && Number.isFinite(activeEl.currentTime) ? activeEl.currentTime : 0);

  const seekTo = (sec) => {
    if (!activeEl) {
      return;
    }
    const dur = getDuration();
    const clamped = dur > 0 ? Math.max(0, Math.min(dur, sec)) : Math.max(0, sec);
    if (activeEl.readyState >= 1) {
      activeEl.currentTime = clamped;
    } else {
      pendingSwitch = { time: clamped, shouldPlay: !activeEl.paused };
    }
    renderFrame(clamped);
  };

  const stageWave = createWaveformView(stageWaveCanvas, { variant: "stage", onSeek: seekTo });
  const compactWave = createWaveformView(t.waveCanvas, { variant: "compact", onSeek: null });
  const pitchLyrics = createPitchLyricsView(karaokeBlock, { onSeek: seekTo });
  const head2d = stageHead2dWrap ? createHead2dView(stageHead2dWrap, { getAnatomyFn: getAnatomy }) : null;
  const head3d = stageHead3dWrap ? createHead3dView(stageHead3dWrap, { getAnatomyFn: getAnatomy }) : null;

  const isPlayingNow = () => Boolean(activeEl && !activeEl.paused && !activeEl.ended);

  const renderFrame = (timeOverride = null) => {
    const dur = getDuration();
    const cur = timeOverride !== null ? timeOverride : getCurrentTime();
    const frac = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;

    t.scrubRange.value = String(Math.round(frac * SCRUB_STEPS));
    t.scrubRange.setAttribute("aria-valuetext", `${formatDuration(cur)} of ${formatDuration(dur)}`);
    t.timecodeEl.textContent = `${formatDuration(cur)} / ${formatDuration(dur)}`;

    compactWave.setProgress(cur, dur);
    if (!stageWaveWrap.hidden) {
      stageWave.setProgress(cur, dur);
    }
    if (head2d && currentView === "head2d") {
      head2d.setTime(cur, isPlayingNow());
    }
    if (head3d && currentView === "head3d") {
      head3d.setTime(cur, isPlayingNow());
    }
    pitchLyrics.setTime(cur);
  };

  const updatePlayButton = () => {
    const playing = Boolean(activeEl && !activeEl.paused && !activeEl.ended);
    t.playBtn.textContent = playing ? "\u275A\u275A" : "\u25B6";
    t.playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
    t.playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
  };

  const updateVolumeControls = () => {
    const effectiveVol = muted ? 0 : volume;
    t.muteBtn.textContent = muted || effectiveVol === 0 ? "Muted" : "Vol";
    t.muteBtn.setAttribute("aria-label", muted ? "Unmute audio" : "Mute audio");
    t.muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
    t.volumeRange.value = String(effectiveVol);
    t.volumeRange.setAttribute("aria-valuetext", `${Math.round(effectiveVol * 100)}%`);
  };

  const stopLoop = () => {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  const tick = () => {
    rafId = 0;
    if (!activeEl || activeEl.paused || activeEl.ended) {
      updatePlayButton();
      renderFrame();
      return;
    }
    renderFrame();
    rafId = requestAnimationFrame(tick);
  };

  const startLoop = () => {
    if (!rafId && activeEl && !activeEl.paused) {
      rafId = requestAnimationFrame(tick);
    }
  };

  const applyViewLayout = () => {
    const isFocus = currentView === "lyrics";
    const isHead2d = currentView === "head2d";
    const isHead3d = currentView === "head3d";
    for (const btn of viewButtons) {
      const mode = btn.dataset.view;
      const selected = mode === currentView;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      if (mode === "stage") {
        btn.textContent = activeIsVideo ? "Video Focus" : "Waveform";
      }
    }

    mediaViewport.hidden = isFocus;
    if (activeEl) {
      stageVideo.hidden = isFocus || isHead2d || isHead3d || !activeIsVideo;
      stageWaveWrap.hidden = isFocus || isHead2d || isHead3d || activeIsVideo;
    } else {
      stageVideo.hidden = true;
      stageWaveWrap.hidden = true;
    }
    if (stageHead2dWrap) {
      stageHead2dWrap.hidden = !isHead2d;
    }
    if (stageHead3dWrap) {
      stageHead3dWrap.hidden = !isHead3d;
    }
    t.fullscreenBtn.hidden = !activeIsVideo || isFocus || isHead2d || isHead3d;
    pitchLyrics.setFocusMode(isFocus);

    if (!stageWaveWrap.hidden) {
      stageWave.resize();
      stageWave.setProgress(getCurrentTime(), getDuration());
    }
    if (head2d) {
      head2d.setVisible(isHead2d);
      if (isHead2d) {
        head2d.setTime(getCurrentTime(), isPlayingNow());
      }
    }
    if (head3d) {
      head3d.setVisible(isHead3d);
      if (isHead3d) {
        head3d.setTime(getCurrentTime(), isPlayingNow());
      }
    }
    pitchLyrics.resize();
  };

  const togglePlay = async () => {
    if (!activeEl) {
      return;
    }
    if (activeEl.paused || activeEl.ended) {
      try {
        await activeEl.play();
      } catch (err) {
        if (onStatusError) {
          onStatusError(`Playback could not start: ${err.message}`);
        }
      }
    } else {
      activeEl.pause();
    }
  };

  const wireMediaEvents = (mediaEl) => {
    mediaEl.addEventListener("loadedmetadata", () => {
      if (mediaEl !== activeEl) {
        return;
      }
      if (Number.isFinite(mediaEl.duration) && mediaEl.duration > 0) {
        lastKnownDuration = mediaEl.duration;
      }
      mediaEl.volume = volume;
      mediaEl.muted = muted;
      if (pendingSwitch) {
        const { time, shouldPlay } = pendingSwitch;
        pendingSwitch = null;
        const clamped = Number.isFinite(mediaEl.duration) && mediaEl.duration > 0
          ? Math.min(time, Math.max(0, mediaEl.duration - 0.05))
          : time;
        if (clamped > 0) {
          mediaEl.currentTime = clamped;
        }
        if (shouldPlay) {
          mediaEl.play().catch(() => {
            updatePlayButton();
          });
        }
      }
      renderFrame();
      updatePlayButton();
    });

    mediaEl.addEventListener("play", () => {
      if (mediaEl !== activeEl) {
        return;
      }
      updatePlayButton();
      startLoop();
    });

    mediaEl.addEventListener("pause", () => {
      if (mediaEl !== activeEl) {
        return;
      }
      stopLoop();
      updatePlayButton();
      renderFrame();
    });

    mediaEl.addEventListener("ended", () => {
      if (mediaEl !== activeEl) {
        return;
      }
      stopLoop();
      updatePlayButton();
      renderFrame();
    });

    mediaEl.addEventListener("timeupdate", () => {
      if (mediaEl === activeEl && !rafId) {
        renderFrame();
      }
    });

    mediaEl.addEventListener("seeked", () => {
      if (mediaEl === activeEl) {
        renderFrame();
      }
    });
  };

  wireMediaEvents(stageVideo);
  wireMediaEvents(stageAudio);

  t.playBtn.addEventListener("click", () => {
    togglePlay();
  });

  t.scrubRange.addEventListener("input", () => {
    const dur = getDuration();
    if (dur <= 0) {
      return;
    }
    const frac = Number(t.scrubRange.value) / SCRUB_STEPS;
    seekTo(frac * dur);
  });

  t.scrubRange.addEventListener("pointermove", (evt) => {
    const rect = t.scrubRange.getBoundingClientRect();
    if (rect.width <= 0 || getDuration() <= 0) {
      compactWave.setHoverFraction(null);
      return;
    }
    compactWave.setHoverFraction((evt.clientX - rect.left) / rect.width);
  });

  t.scrubRange.addEventListener("pointerleave", () => {
    compactWave.setHoverFraction(null);
  });

  t.muteBtn.addEventListener("click", () => {
    muted = !muted;
    if (activeEl) {
      activeEl.muted = muted;
    }
    updateVolumeControls();
  });

  t.volumeRange.addEventListener("input", () => {
    const val = Math.max(0, Math.min(1, Number(t.volumeRange.value)));
    volume = val;
    muted = val === 0;
    if (activeEl) {
      activeEl.volume = volume;
      activeEl.muted = muted;
    }
    updateVolumeControls();
  });

  const updateFullscreenButton = () => {
    const isFull = document.fullscreenElement === stageVideo;
    t.fullscreenBtn.classList.toggle("is-exit", isFull);
    t.fullscreenBtn.setAttribute("aria-label", isFull ? "Exit video fullscreen" : "Enter video fullscreen");
    t.fullscreenBtn.title = isFull ? "Exit fullscreen" : "Fullscreen";
  };

  t.fullscreenBtn.addEventListener("click", () => {
    if (!activeIsVideo || !stageVideo.requestFullscreen) {
      return;
    }
    if (document.fullscreenElement === stageVideo) {
      document.exitFullscreen().catch(() => {});
    } else {
      stageVideo.requestFullscreen().catch(() => {});
    }
  });

  document.addEventListener("fullscreenchange", updateFullscreenButton);

  for (const btn of viewButtons) {
    btn.addEventListener("click", () => {
      currentView = btn.dataset.view;
      applyViewLayout();
    });
  }

  document.addEventListener("keydown", (evt) => {
    if (!activeEl || evt.metaKey || evt.ctrlKey || evt.altKey) {
      return;
    }
    if (evt.code === "Space") {
      if (isTypingTarget(evt.target) || isInteractiveButton(evt.target)) {
        return;
      }
      evt.preventDefault();
      togglePlay();
    } else if (evt.key === "ArrowLeft") {
      if (isTypingTarget(evt.target) || (evt.target instanceof Element && evt.target.classList.contains("stage-head3d-canvas"))) {
        return;
      }
      evt.preventDefault();
      seekTo(getCurrentTime() - KEYBOARD_SEEK_STEP_SEC);
    } else if (evt.key === "ArrowRight") {
      if (isTypingTarget(evt.target) || (evt.target instanceof Element && evt.target.classList.contains("stage-head3d-canvas"))) {
        return;
      }
      evt.preventDefault();
      seekTo(getCurrentTime() + KEYBOARD_SEEK_STEP_SEC);
    }
  });

  const sync = (state) => {
    const ws = state.workspace;
    if (!ws.has_media) {
      stopLoop();
      resetMediaEl(stageVideo);
      resetMediaEl(stageAudio);
      activeEl = null;
      activeUrl = "";
      activeIsVideo = false;
      pendingSwitch = null;
      lastKnownDuration = 0;
      t.playBtn.disabled = true;
      t.scrubRange.disabled = true;
      stageWaveWrap.hidden = true;
      if (stageHead2dWrap) {
        stageHead2dWrap.hidden = true;
      }
      if (stageHead3dWrap) {
        stageHead3dWrap.hidden = true;
      }
      if (head2d) {
        head2d.reset();
      }
      if (head3d) {
        head3d.reset();
      }
      t.fullscreenBtn.hidden = true;
      renderFrame(0);
      updatePlayButton();
      return;
    }

    const teleInfo = {
      runKey: `${ws.run_id || ""}:${state.mediaRevision}`,
      hasTele: hasTeleArtifact(ws),
    };
    if (head2d) {
      head2d.setWorkspaceTelemetry(teleInfo);
      head2d.setVoicePreview(state.config && state.config.plan);
    }
    if (head3d) {
      head3d.setWorkspaceTelemetry(teleInfo);
      head3d.setVoicePreview(state.config && state.config.plan);
    }

    const sources = resolveAvailableSources(ws, state.mediaRevision);
    let activeKey = state.selectedSource;
    if (activeKey === "auto" || !sources[activeKey] || !sources[activeKey].available) {
      activeKey = sources.cover.available ? "cover" : sources.dry.available ? "dry" : "orig";
    }
    const chosen = sources[activeKey];
    if (!chosen || !chosen.available) {
      stopLoop();
      resetMediaEl(stageVideo);
      resetMediaEl(stageAudio);
      activeEl = null;
      activeUrl = "";
      activeIsVideo = false;
      t.playBtn.disabled = true;
      t.scrubRange.disabled = true;
      applyViewLayout();
      renderFrame(0);
      updatePlayButton();
      return;
    }

    t.playBtn.disabled = false;
    t.scrubRange.disabled = false;
    lastKnownDuration = Math.max(lastKnownDuration, Number(ws.media_info && ws.media_info.duration_sec) || 0);

    const nextEl = chosen.isVideo ? stageVideo : stageAudio;
    const otherEl = chosen.isVideo ? stageAudio : stageVideo;
    const sourceChanged = chosen.url !== activeUrl || nextEl !== activeEl;

    if (sourceChanged) {
      const prevTime = activeEl ? getCurrentTime() : 0;
      const wasPlaying = Boolean(activeEl && !activeEl.paused && !activeEl.ended);
      stopLoop();
      if (activeEl) {
        activeEl.pause();
      }
      resetMediaEl(otherEl);

      activeEl = nextEl;
      activeUrl = chosen.url;
      activeIsVideo = chosen.isVideo;
      activeEl.volume = volume;
      activeEl.muted = muted;
      activeEl.dataset.currentSrc = chosen.url;
      pendingSwitch = prevTime > 0 || wasPlaying ? { time: prevTime, shouldPlay: wasPlaying } : null;
      activeEl.src = chosen.url;
    }

    applyViewLayout();
    renderFrame();
    updatePlayButton();
    updateVolumeControls();
  };

  return {
    sync,
    setTimeline(nextTimeline) {
      timeline = nextTimeline || null;
      if (timeline && Number.isFinite(timeline.duration_sec) && timeline.duration_sec > 0) {
        lastKnownDuration = Math.max(lastKnownDuration, timeline.duration_sec);
      }
      const peaks = timeline && Array.isArray(timeline.waveform_peaks) ? timeline.waveform_peaks : [];
      stageWave.setPeaks(peaks);
      compactWave.setPeaks(peaks);
      pitchLyrics.setTimeline(timeline);
      renderFrame();
    },
    syncVoicePreview(planCfg) {
      if (head2d) head2d.setVoicePreview(planCfg);
      if (head3d) head3d.setVoicePreview(planCfg);
    },
    refreshTheme() {
      stageWave.refreshTheme();
      compactWave.refreshTheme();
      pitchLyrics.refreshTheme();
      if (head2d) head2d.refreshTheme();
      if (head3d) head3d.refreshTheme();
    },
    reset() {
      timeline = null;
      lastKnownDuration = 0;
      currentView = "stage";
      stageWave.setPeaks([]);
      compactWave.setPeaks([]);
      pitchLyrics.setTimeline(null);
      if (head2d) head2d.reset();
      if (head3d) head3d.reset();
      updateVolumeControls();
      renderFrame(0);
    },
  };
}

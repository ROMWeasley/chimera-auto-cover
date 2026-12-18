/* Windowed pitch-contour canvas and word-zoom synced lyrics strip. */

import { el, setChildren } from "./dom.js";

const FALLBACK_WINDOW_SEC = 8.0;
const FALLBACK_MAX_WORDS = 8;
const FALLBACK_GAP_BREAK_SEC = 0.65;
const WINDOW_PAD_SEC = 0.25;
const MAX_F0_GAP_SEC = 0.25;
const MIN_MIDI_SPAN = 12;
const MIDI_MARGIN = 2;
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function midiToNoteName(midi) {
  if (!Number.isFinite(midi)) {
    return "";
  }
  const rounded = Math.round(midi);
  if (rounded < 0 || rounded > 127) {
    return "";
  }
  return `${NOTE_NAMES[rounded % 12]}${Math.floor(rounded / 12) - 1}`;
}

function readPitchPalette() {
  const styles = getComputedStyle(document.documentElement);
  const get = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  return {
    chimera: get("--accent", "#2f5d50"),
    chimeraSoft: get("--accent-soft", "#dce6e2"),
    original: get("--muted", "#5c5a53"),
    grid: get("--surface-elev", "#fbfaf7"),
    playhead: get("--warm", "#9e4f33"),
    ink: get("--ink", "#1d1d1b"),
    muted: get("--muted", "#5c5a53"),
  };
}

function hasOverlap(a0, a1, b0, b1) {
  return Math.min(a1, b1) - Math.max(a0, b0) > 1e-4;
}

function groupFallbackWords(words) {
  const windows = [];
  let bucket = [];
  for (const w of words) {
    if (bucket.length > 0) {
      const prev = bucket[bucket.length - 1];
      const gap = w.start_sec - prev.end_sec;
      const span = w.end_sec - bucket[0].start_sec;
      if (bucket.length >= FALLBACK_MAX_WORDS || gap > FALLBACK_GAP_BREAK_SEC || span > FALLBACK_WINDOW_SEC) {
        windows.push({
          t0: Math.max(0, bucket[0].start_sec - WINDOW_PAD_SEC),
          t1: bucket[bucket.length - 1].end_sec + WINDOW_PAD_SEC,
          vibratoCents: null,
          notes: [],
          words: bucket,
        });
        bucket = [];
      }
    }
    bucket.push(w);
  }
  if (bucket.length > 0) {
    windows.push({
      t0: Math.max(0, bucket[0].start_sec - WINDOW_PAD_SEC),
      t1: bucket[bucket.length - 1].end_sec + WINDOW_PAD_SEC,
      vibratoCents: null,
      notes: [],
      words: bucket,
    });
  }
  return windows;
}

function buildPhraseWindows(timeline) {
  if (!timeline) {
    return [];
  }
  const phrases = Array.isArray(timeline.phrases) ? timeline.phrases : [];
  const words = Array.isArray(timeline.words) ? timeline.words : [];

  if (phrases.length > 0) {
    const usedWordIndices = new Set();
    const windows = [];

    for (const phrase of phrases) {
      const notes = Array.isArray(phrase.notes) ? phrase.notes : [];
      if (notes.length === 0) {
        continue;
      }
      const pStart = Number(notes[0].t0_sec);
      const pEnd = Number(notes[notes.length - 1].t1_sec);
      if (!Number.isFinite(pStart) || !Number.isFinite(pEnd) || pEnd <= pStart) {
        continue;
      }

      const matchedWords = [];
      words.forEach((w, idx) => {
        if (!usedWordIndices.has(idx) && hasOverlap(w.start_sec, w.end_sec, pStart, pEnd)) {
          usedWordIndices.add(idx);
          matchedWords.push(w);
        }
      });

      const tokens =
        matchedWords.length > 0
          ? matchedWords
          : notes.map((n) => ({
              text: n.text || "~",
              start_sec: n.t0_sec,
              end_sec: n.t1_sec,
              midi: n.midi,
              note_name: n.note_name || midiToNoteName(n.midi),
            }));

      windows.push({
        t0: Math.max(0, pStart - WINDOW_PAD_SEC),
        t1: pEnd + WINDOW_PAD_SEC,
        vibratoCents: Number.isFinite(phrase.vibrato_cents) ? phrase.vibrato_cents : null,
        notes,
        words: tokens,
      });
    }

    const unmatched = words.filter((_, idx) => !usedWordIndices.has(idx));
    if (unmatched.length > 0) {
      windows.push(...groupFallbackWords(unmatched));
    }
    windows.sort((a, b) => a.t0 - b.t0);
    return windows;
  }

  if (words.length > 0) {
    return groupFallbackWords(words);
  }

  const totalDur = Number(timeline.duration_sec) || 0;
  const hasF0 =
    (Array.isArray(timeline.chimera_f0) && timeline.chimera_f0.length > 0) ||
    (Array.isArray(timeline.original_f0) && timeline.original_f0.length > 0);
  if (totalDur > 0 && hasF0) {
    const windows = [];
    for (let t = 0; t < totalDur; t += FALLBACK_WINDOW_SEC) {
      windows.push({
        t0: t,
        t1: Math.min(totalDur, t + FALLBACK_WINDOW_SEC),
        vibratoCents: null,
        notes: [],
        words: [],
      });
    }
    return windows;
  }

  return [];
}

function findWindowIndex(windows, timeSec) {
  if (windows.length === 0) {
    return -1;
  }
  for (let i = 0; i < windows.length; i += 1) {
    if (timeSec >= windows[i].t0 && timeSec <= windows[i].t1) {
      return i;
    }
  }
  for (let i = 0; i < windows.length; i += 1) {
    if (timeSec < windows[i].t0) {
      return i;
    }
  }
  return windows.length - 1;
}

function sliceTrackPoints(points, t0, t1) {
  if (!Array.isArray(points) || points.length === 0) {
    return [];
  }
  const pad = MAX_F0_GAP_SEC;
  const loTime = t0 - pad;
  const hiTime = t1 + pad;

  let lo = 0;
  let hi = points.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].t < loTime) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  const out = [];
  for (let i = lo; i < points.length; i += 1) {
    const pt = points[i];
    if (pt.t > hiTime) {
      break;
    }
    if (Number.isFinite(pt.midi)) {
      out.push(pt);
    }
  }
  return out;
}

function findNearestF0(points, timeSec) {
  if (!points || points.length === 0) {
    return null;
  }
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].t < timeSec) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  let best = points[lo];
  if (lo > 0 && Math.abs(points[lo - 1].t - timeSec) < Math.abs(best.t - timeSec)) {
    best = points[lo - 1];
  }
  return Math.abs(best.t - timeSec) <= MAX_F0_GAP_SEC ? best : null;
}

function computeMidiBounds(chimeraPts, origPts, notes) {
  let minMidi = Infinity;
  let maxMidi = -Infinity;
  const include = (m) => {
    if (Number.isFinite(m)) {
      if (m < minMidi) minMidi = m;
      if (m > maxMidi) maxMidi = m;
    }
  };
  for (const p of chimeraPts) include(p.midi);
  for (const p of origPts) include(p.midi);
  for (const n of notes) include(n.midi);

  if (!Number.isFinite(minMidi) || !Number.isFinite(maxMidi)) {
    return { min: 55, max: 72 };
  }
  let lo = Math.floor(minMidi - MIDI_MARGIN);
  let hi = Math.ceil(maxMidi + MIDI_MARGIN);
  if (hi - lo < MIN_MIDI_SPAN) {
    const center = (hi + lo) / 2;
    lo = Math.floor(center - MIN_MIDI_SPAN / 2);
    hi = Math.ceil(center + MIN_MIDI_SPAN / 2);
  }
  return { min: lo, max: hi };
}

function phrasePreviewText(win) {
  if (!win || !win.words || win.words.length === 0) {
    return "";
  }
  return win.words.map((w) => w.text).join(" ");
}

export function createPitchLyricsView(container, { onSeek = null } = {}) {
  const headingTitle = el("span", { className: "karaoke-title", textContent: "Live Lyrics & Pitch Contour" });
  const legendEl = el(
    "div",
    { className: "pitch-legend", "aria-hidden": "true" },
    el("span", { className: "legend-item" }, el("span", { className: "legend-swatch swatch-chimera" }), "Chimera F0"),
    el("span", { className: "legend-item" }, el("span", { className: "legend-swatch swatch-orig" }), "Original F0")
  );
  const metaEl = el("span", { className: "pitch-readout", textContent: "No timeline data yet" });
  const headEl = el("div", { className: "karaoke-head" }, el("div", { className: "karaoke-head-left" }, headingTitle, legendEl), metaEl);

  const canvas = el("canvas", {
    className: "pitch-canvas",
    "aria-label": "Pitch contour timeline. Click to seek within current phrase.",
  });
  const prevLineEl = el("button", { type: "button", className: "lyric-context lyric-prev", hidden: true });
  const wordsLineEl = el("div", { className: "lyrics-line", role: "group", "aria-label": "Synced lyrics" });
  const nextLineEl = el("button", { type: "button", className: "lyric-context lyric-next", hidden: true });
  const emptyNoteEl = el("p", {
    className: "hint karaoke-empty",
    textContent: "Run Pitch F0 or SongIR Plan to see live pitch contours and synced word-zoom lyrics.",
  });

  setChildren(container, headEl, canvas, prevLineEl, wordsLineEl, nextLineEl, emptyNoteEl);

  const ctx = canvas.getContext("2d");
  let timeline = null;
  let windows = [];
  let activeWinIdx = -1;
  let wordNodes = [];
  let currentTime = 0;
  let focusMode = false;
  let palette = readPitchPalette();
  let width = 0;
  let height = 0;
  let dpr = 1;
  let destroyed = false;

  let cachedChimeraSlice = [];
  let cachedOrigSlice = [];
  let cachedBounds = { min: 55, max: 72 };
  let lastMetaText = "";

  const setMeta = (text) => {
    if (text !== lastMetaText) {
      lastMetaText = text;
      metaEl.textContent = text;
    }
  };

  prevLineEl.addEventListener("click", () => {
    const prev = windows[activeWinIdx - 1];
    if (prev && onSeek) {
      onSeek(prev.words[0] ? prev.words[0].start_sec : prev.t0);
    }
  });

  nextLineEl.addEventListener("click", () => {
    const next = windows[activeWinIdx + 1];
    if (next && onSeek) {
      onSeek(next.words[0] ? next.words[0].start_sec : next.t0);
    }
  });

  const resize = () => {
    if (destroyed) {
      return;
    }
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    drawCanvas();
  };

  const drawCurve = (points, toX, toY, { strokeStyle, lineWidth, dashed }) => {
    if (points.length === 0) {
      return;
    }
    ctx.save();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    if (dashed) {
      ctx.setLineDash([5, 5]);
    }
    ctx.beginPath();
    let started = false;
    let prevT = -Infinity;
    for (const pt of points) {
      const x = toX(pt.t);
      const y = toY(pt.midi);
      if (!started || pt.t - prevT > MAX_F0_GAP_SEC) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      prevT = pt.t;
    }
    ctx.stroke();
    ctx.restore();
  };

  const drawCanvas = () => {
    if (destroyed || !ctx || width <= 0 || height <= 0) {
      return;
    }
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const win = windows[activeWinIdx];
    if (!win) {
      ctx.restore();
      return;
    }

    const padLeft = 36;
    const padRight = 12;
    const padTop = 10;
    const padBottom = 10;
    const plotW = Math.max(20, width - padLeft - padRight);
    const plotH = Math.max(20, height - padTop - padBottom);
    const spanT = Math.max(0.25, win.t1 - win.t0);
    const spanM = Math.max(1, cachedBounds.max - cachedBounds.min);

    const toX = (t) => padLeft + ((t - win.t0) / spanT) * plotW;
    const toY = (m) => padTop + (1 - (m - cachedBounds.min) / spanM) * plotH;

    // Horizontal grid lines at clean pitch steps (every 6 semitones / half-octave).
    const startStep = Math.ceil(cachedBounds.min / 6) * 6;
    ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let m = startStep; m <= cachedBounds.max; m += 6) {
      const y = toY(m);
      ctx.strokeStyle = palette.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - padRight, y);
      ctx.stroke();

      ctx.fillStyle = palette.muted;
      ctx.fillText(midiToNoteName(m), padLeft - 6, y);
    }

    // Subtle target note capsules from SongIR notes inside the active phrase.
    if (win.notes && win.notes.length > 0) {
      ctx.fillStyle = palette.chimeraSoft;
      for (const note of win.notes) {
        const x0 = Math.max(padLeft, toX(note.t0_sec));
        const x1 = Math.min(width - padRight, toX(note.t1_sec));
        if (x1 > x0) {
          const y = toY(note.midi);
          ctx.fillRect(x0, y - 3, x1 - x0, 6);
        }
      }
    }

    // Clip curves to plot area so padded lead/tail points stay crisp.
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, 0, plotW, height);
    ctx.clip();

    drawCurve(cachedOrigSlice, toX, toY, {
      strokeStyle: palette.original,
      lineWidth: 1.6,
      dashed: true,
    });
    drawCurve(cachedChimeraSlice, toX, toY, {
      strokeStyle: palette.chimera,
      lineWidth: 2.6,
      dashed: false,
    });

    if (currentTime >= win.t0 && currentTime <= win.t1) {
      const px = toX(currentTime);
      ctx.strokeStyle = palette.playhead;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, padTop - 4);
      ctx.lineTo(px, height - padBottom + 4);
      ctx.stroke();

      const activePt = findNearestF0(cachedChimeraSlice, currentTime) || findNearestF0(cachedOrigSlice, currentTime);
      if (activePt) {
        ctx.fillStyle = palette.playhead;
        ctx.beginPath();
        ctx.arc(px, toY(activePt.midi), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
    ctx.restore();
  };

  const renderContextLines = () => {
    const prev = focusMode && activeWinIdx > 0 ? windows[activeWinIdx - 1] : null;
    const next = focusMode && activeWinIdx >= 0 && activeWinIdx < windows.length - 1 ? windows[activeWinIdx + 1] : null;

    const prevText = phrasePreviewText(prev);
    prevLineEl.hidden = !prevText;
    prevLineEl.textContent = prevText;

    const nextText = phrasePreviewText(next);
    nextLineEl.hidden = !nextText;
    nextLineEl.textContent = nextText;
  };

  const rebuildWindowDom = (idx) => {
    activeWinIdx = idx;
    wordNodes = [];
    const win = windows[idx];
    if (!win) {
      canvas.hidden = true;
      prevLineEl.hidden = true;
      nextLineEl.hidden = true;
      wordsLineEl.hidden = true;
      emptyNoteEl.hidden = false;
      cachedChimeraSlice = [];
      cachedOrigSlice = [];
      setMeta("No timeline data yet");
      return;
    }

    canvas.hidden = false;
    emptyNoteEl.hidden = true;
    cachedChimeraSlice = sliceTrackPoints(timeline.chimera_f0, win.t0, win.t1);
    cachedOrigSlice = sliceTrackPoints(timeline.original_f0, win.t0, win.t1);
    cachedBounds = computeMidiBounds(cachedChimeraSlice, cachedOrigSlice, win.notes);

    if (win.words && win.words.length > 0) {
      wordsLineEl.hidden = false;
      const nodes = win.words.map((w) => {
        const noteLabel = w.note_name || (Number.isFinite(w.midi) ? midiToNoteName(w.midi) : "");
        const btn = el(
          "button",
          {
            type: "button",
            className: "lyric-word",
            title: `Seek to ${Number(w.start_sec).toFixed(2)} s`,
            onClick: () => {
              if (onSeek) {
                onSeek(w.start_sec);
              }
            },
          },
          el("span", { className: "word-pitch", textContent: noteLabel || " " }),
          el("span", { className: "word-text", textContent: w.text })
        );
        wordNodes.push({ btn, start: w.start_sec, end: w.end_sec });
        return btn;
      });
      setChildren(wordsLineEl, nodes);
    } else {
      wordsLineEl.hidden = true;
      setChildren(wordsLineEl);
    }

    renderContextLines();
    resize();
  };

  const updateWordHighlightsAndMeta = () => {
    const win = windows[activeWinIdx];
    if (!win) {
      return;
    }

    for (const item of wordNodes) {
      const isAct = currentTime >= item.start && currentTime < item.end;
      const isPast = currentTime >= item.end;
      item.btn.classList.toggle("active", isAct);
      item.btn.classList.toggle("past", isPast && !isAct);
      if (isAct) {
        item.btn.setAttribute("aria-current", "true");
      } else {
        item.btn.removeAttribute("aria-current");
      }
    }

    const parts = [`Phrase ${activeWinIdx + 1}/${windows.length}`];
    if (win.vibratoCents !== null && win.vibratoCents > 0) {
      parts.push(`Vibrato ${Math.round(win.vibratoCents)} c`);
    }
    const chPt = findNearestF0(cachedChimeraSlice, currentTime);
    const orPt = findNearestF0(cachedOrigSlice, currentTime);
    const pt = chPt || orPt;
    if (pt) {
      const tag = chPt ? midiToNoteName(pt.midi) : `Orig ${midiToNoteName(pt.midi)}`;
      parts.push(`${tag} (${Math.round(pt.hz)} Hz)`);
    }
    setMeta(parts.join(" · "));
  };

  const handleCanvasSeek = (evt) => {
    if (!onSeek || evt.button !== 0) {
      return;
    }
    const win = windows[activeWinIdx];
    if (!win || width <= 0) {
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const padLeft = 36;
    const padRight = 12;
    const plotW = Math.max(20, rect.width - padLeft - padRight);
    const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left - padLeft) / plotW));
    onSeek(win.t0 + frac * (win.t1 - win.t0));
  };

  canvas.addEventListener("pointerdown", handleCanvasSeek);

  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (observer) {
    observer.observe(canvas);
  }

  return {
    setTimeline(nextTimeline) {
      timeline = nextTimeline || null;
      windows = buildPhraseWindows(timeline);
      const nextIdx = findWindowIndex(windows, currentTime);
      rebuildWindowDom(nextIdx);
      updateWordHighlightsAndMeta();
      drawCanvas();
    },
    setTime(timeSec) {
      currentTime = Number.isFinite(timeSec) ? Math.max(0, timeSec) : 0;
      const nextIdx = findWindowIndex(windows, currentTime);
      if (nextIdx !== activeWinIdx) {
        rebuildWindowDom(nextIdx);
      }
      updateWordHighlightsAndMeta();
      drawCanvas();
    },
    setFocusMode(enabled) {
      focusMode = Boolean(enabled);
      container.classList.toggle("lyrics-focus", focusMode);
      renderContextLines();
      resize();
    },
    refreshTheme() {
      palette = readPitchPalette();
      drawCanvas();
    },
    resize,
    destroy() {
      destroyed = true;
      if (observer) {
        observer.disconnect();
      }
      canvas.removeEventListener("pointerdown", handleCanvasSeek);
    },
  };
}

/* Interactive DPR-scaled waveform canvas (stage audio-only view + compact scrubber). */

import { formatDuration } from "./dom.js";

const STAGE_MIN_BAR_PX = 2;
const STAGE_BAR_GAP_PX = 2;
const COMPACT_BAR_GAP_PX = 1.5;
const MIN_BAR_HEIGHT_RATIO = 0.05;
const MAX_BAR_HEIGHT_RATIO = 0.9;
const MAX_BAR_RADIUS_PX = 3;

function readPalette(variant) {
  const styles = getComputedStyle(document.documentElement);
  const get = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  const accent = get("--accent", "#2f5d50");
  const warm = get("--warm", "#9e4f33");
  const muted = get("--muted", "#5c5a53");
  if (variant === "stage") {
    return {
      played: get("--media-wave-played", "#82bfa9"),
      unplayed: get("--media-wave-unplayed", "rgba(242, 239, 233, 0.24)"),
      baseline: "rgba(242, 239, 233, 0.16)",
      playhead: get("--warm", "#e29b75"),
      hover: "rgba(242, 239, 233, 0.45)",
      label: get("--media-ink", "#f2efe9"),
      labelBg: "rgba(19, 21, 24, 0.85)",
    };
  }
  return {
    played: accent,
    unplayed: get("--wave-unplayed", muted),
    baseline: get("--surface-soft", "#e6e3db"),
    playhead: warm,
    hover: muted,
    label: get("--ink", "#1d1d1b"),
    labelBg: get("--surface-elev", "#fbfaf7"),
    unplayedAlpha: 0.28,
  };
}

function resamplePeaks(peaks, barCount) {
  if (!peaks || peaks.length === 0 || barCount <= 0) {
    return [];
  }
  if (peaks.length === barCount) {
    return peaks;
  }
  const out = new Float32Array(barCount);
  const ratio = peaks.length / barCount;
  for (let i = 0; i < barCount; i += 1) {
    const i0 = Math.floor(i * ratio);
    const i1 = Math.max(i0 + 1, Math.min(peaks.length, Math.ceil((i + 1) * ratio)));
    let maxVal = 0;
    for (let j = i0; j < i1; j += 1) {
      const v = Number(peaks[j]);
      if (Number.isFinite(v) && v > maxVal) {
        maxVal = v;
      }
    }
    out[i] = Math.min(1, maxVal);
  }
  return out;
}

function fillRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, radius);
  } else {
    ctx.rect(x, y, w, h);
  }
  ctx.fill();
}

export function createWaveformView(canvas, { variant = "compact", onSeek = null } = {}) {
  const ctx = canvas.getContext("2d");
  let peaks = [];
  let currentTime = 0;
  let duration = 0;
  let hoverFrac = null;
  let palette = readPalette(variant);
  let width = 0;
  let height = 0;
  let dpr = 1;
  let destroyed = false;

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
    draw();
  };

  const draw = () => {
    if (destroyed || !ctx || width <= 0 || height <= 0) {
      return;
    }
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const midY = height / 2;
    const frac = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;

    if (!peaks || peaks.length === 0) {
      ctx.fillStyle = palette.baseline;
      ctx.fillRect(0, midY - 1, width, 2);
    } else {
      const gap = variant === "stage" ? STAGE_BAR_GAP_PX : COMPACT_BAR_GAP_PX;
      const targetBarCount = Math.max(
        16,
        Math.min(peaks.length, Math.floor(width / (STAGE_MIN_BAR_PX + gap)))
      );
      const bars = resamplePeaks(peaks, targetBarCount);
      const step = width / bars.length;
      const barW = Math.max(1.2, step - gap);
      const maxAmp = height * MAX_BAR_HEIGHT_RATIO;
      const playX = frac * width;

      for (let i = 0; i < bars.length; i += 1) {
        const amp = Math.max(MIN_BAR_HEIGHT_RATIO, bars[i]);
        const barH = Math.max(2, amp * maxAmp);
        const x = i * step + gap / 2;
        const y = midY - barH / 2;
        const isPlayed = x + barW * 0.5 <= playX;
        if (isPlayed) {
          ctx.globalAlpha = 1;
          ctx.fillStyle = palette.played;
        } else {
          ctx.globalAlpha = palette.unplayedAlpha !== undefined ? palette.unplayedAlpha : 1;
          ctx.fillStyle = palette.unplayed;
        }
        fillRoundedRect(ctx, x, y, barW, barH, MAX_BAR_RADIUS_PX);
      }
      ctx.globalAlpha = 1;
    }

    if (hoverFrac !== null && duration > 0) {
      const hx = Math.max(0, Math.min(width, hoverFrac * width));
      ctx.strokeStyle = palette.hover;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, 2);
      ctx.lineTo(hx, height - 2);
      ctx.stroke();

      const label = formatDuration(hoverFrac * duration);
      ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      const padX = 5;
      const tw = ctx.measureText(label).width + padX * 2;
      const tx = Math.max(2, Math.min(width - tw - 2, hx - tw / 2));
      const ty = 4;
      ctx.fillStyle = palette.labelBg;
      fillRoundedRect(ctx, tx, ty, tw, 16, 4);
      ctx.fillStyle = palette.label;
      ctx.textBaseline = "middle";
      ctx.fillText(label, tx + padX, ty + 8);
    }

    if (duration > 0) {
      const px = Math.max(1, Math.min(width - 1, frac * width));
      ctx.strokeStyle = palette.playhead;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }

    ctx.restore();
  };

  let dragging = false;
  const fracFromEvent = (evt) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) {
      return 0;
    }
    return Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
  };

  const handlePointerDown = (evt) => {
    if (!onSeek || duration <= 0 || evt.button !== 0) {
      return;
    }
    dragging = true;
    canvas.setPointerCapture(evt.pointerId);
    const f = fracFromEvent(evt);
    hoverFrac = f;
    onSeek(f * duration);
  };

  const handlePointerMove = (evt) => {
    if (duration <= 0) {
      hoverFrac = null;
      return;
    }
    const f = fracFromEvent(evt);
    hoverFrac = f;
    if (dragging && onSeek) {
      onSeek(f * duration);
    } else {
      draw();
    }
  };

  const handlePointerUp = (evt) => {
    if (dragging) {
      dragging = false;
      try {
        canvas.releasePointerCapture(evt.pointerId);
      } catch {
        // Ignore if capture was already released.
      }
    }
  };

  const handlePointerLeave = () => {
    if (!dragging && hoverFrac !== null) {
      hoverFrac = null;
      draw();
    }
  };

  canvas.addEventListener("pointerdown", handlePointerDown);
  canvas.addEventListener("pointermove", handlePointerMove);
  canvas.addEventListener("pointerup", handlePointerUp);
  canvas.addEventListener("pointercancel", handlePointerUp);
  canvas.addEventListener("pointerleave", handlePointerLeave);

  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (observer) {
    observer.observe(canvas);
  }
  resize();

  return {
    setPeaks(nextPeaks) {
      peaks = Array.isArray(nextPeaks) ? nextPeaks : [];
      draw();
    },
    setProgress(nextTime, nextDuration) {
      currentTime = Number.isFinite(nextTime) ? Math.max(0, nextTime) : 0;
      duration = Number.isFinite(nextDuration) ? Math.max(0, nextDuration) : 0;
      draw();
    },
    setHoverFraction(nextHover) {
      const clamped = nextHover === null ? null : Math.max(0, Math.min(1, nextHover));
      if (clamped !== hoverFrac) {
        hoverFrac = clamped;
        draw();
      }
    },
    refreshTheme() {
      palette = readPalette(variant);
      draw();
    },
    resize,
    destroy() {
      destroyed = true;
      if (observer) {
        observer.disconnect();
      }
      canvas.removeEventListener("pointerdown", handlePointerDown);
      canvas.removeEventListener("pointermove", handlePointerMove);
      canvas.removeEventListener("pointerup", handlePointerUp);
      canvas.removeEventListener("pointercancel", handlePointerUp);
      canvas.removeEventListener("pointerleave", handlePointerLeave);
    },
  };
}

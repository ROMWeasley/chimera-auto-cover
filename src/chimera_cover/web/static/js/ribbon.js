/* Horizontal 8-stage pipeline ribbon with non-color status labels. */

import { el, formatDuration, setChildren } from "./dom.js";
import { canonicalStageId, STAGE_META } from "./state.js";

function formatStageMeta(stageId, summary, fallback) {
  if (!summary || Object.keys(summary).length === 0) {
    return fallback;
  }
  if (stageId === "ingest") {
    const dur = summary.duration_sec != null ? formatDuration(summary.duration_sec) : "";
    const res = summary.has_video && summary.video_height ? `${summary.video_height}p` : "audio";
    return [res, dur].filter(Boolean).join(" · ") || fallback;
  }
  if (stageId === "analyze") {
    const ratio = summary.voiced_ratio != null ? `${Math.round(summary.voiced_ratio * 100)}% voiced` : "";
    const notes = summary.note_count != null ? `${summary.note_count} notes` : "";
    return [ratio, notes].filter(Boolean).join(" · ") || fallback;
  }
  if (stageId === "transcribe") {
    const lang = summary.detected_language ? summary.detected_language.toUpperCase() : "";
    const segs = summary.segment_count != null ? `${summary.segment_count} segs` : "";
    return [lang, segs].filter(Boolean).join(" · ") || fallback;
  }
  if (stageId === "align") {
    const words = summary.word_count != null ? `${summary.word_count} words` : "";
    const cov = summary.coverage != null ? `${Math.round(summary.coverage * 100)}% cov` : "";
    return [words, cov].filter(Boolean).join(" · ") || fallback;
  }
  if (stageId === "plan") {
    const phrases = summary.phrase_count != null ? `${summary.phrase_count} phr` : "";
    const notes = summary.note_count != null ? `${summary.note_count} notes` : "";
    return [phrases, notes].filter(Boolean).join(" · ") || fallback;
  }
  return fallback;
}

function resolveStageStatus(stageId, stageEntry, activeJob, runningStage) {
  const activeStage = runningStage || canonicalStageId(activeJob && activeJob.stage);
  if (activeJob && activeJob.status === "running" && activeStage === stageId) {
    return "running";
  }
  if (activeJob && activeJob.status === "failed" && activeStage === stageId) {
    return "failed";
  }
  return stageEntry ? stageEntry.status : "pending";
}

export function renderRibbon(navEl, state, onSelectStage) {
  const stageMap = new Map((state.workspace.stages || []).map((s) => [s.id, s]));
  const nodes = STAGE_META.map((meta) => {
    const entry = stageMap.get(meta.id);
    const status = resolveStageStatus(meta.id, entry, state.activeJob, state.runningStage);
    const selected = state.selectedStage === meta.id && state.activeDrawer === "stage";
    const metaText = formatStageMeta(meta.id, entry && entry.summary, meta.defaultMeta);

    const btn = el(
      "button",
      {
        type: "button",
        className: `stage-step${selected ? " selected" : ""}`,
        dataset: { stage: meta.id },
        "aria-current": selected ? "step" : null,
        onClick: () => onSelectStage(meta.id),
      },
      el(
        "span",
        { className: "stage-idx" },
        el("span", { className: `dot dot-${status}`, "aria-hidden": "true" }),
        el("span", { textContent: meta.idx }),
        el("span", { className: "stage-status-lbl", textContent: status })
      ),
      el("span", { className: "stage-name", textContent: meta.title }),
      el("span", { className: "stage-meta", textContent: metaText })
    );
    return btn;
  });

  setChildren(navEl, nodes);
}

/* Mix Console, Model Manager, and Licenses & Credits drawers. */

import { el, formatBytes, setChildren } from "./dom.js";
import { makeSliderField } from "./stage_inspector.js";
import { DEFAULT_MIX_CONFIG } from "./state.js";

const PRIMARY_MIX_SLIDERS = [
  { key: "vocal_gain_db", label: "Vocal Gain", min: -12, max: 12, step: 0.5, unit: "dB" },
  { key: "backing_mix", label: "Backing Vocals Blend", min: 0, max: 1, step: 0.05, unit: "" },
  { key: "reverb_mix", label: "Room Reverb Mix", min: 0, max: 0.6, step: 0.02, unit: "" },
  { key: "duck_depth_db", label: "Vocal Pocket Duck", min: -12, max: 0, step: 0.5, unit: "dB" },
  { key: "target_lufs", label: "Target Loudness", min: -24, max: -8, step: 0.5, unit: "LUFS" },
];

const ADV_MIX_SLIDERS = [
  { key: "reverb_rt60_sec", label: "Reverb RT60", min: 0.2, max: 2.5, step: 0.05, unit: "s" },
  { key: "proximity_db", label: "CloseMic Proximity", min: -6, max: 8, step: 0.5, unit: "dB" },
  { key: "presence_db", label: "Presence Boost", min: -6, max: 8, step: 0.5, unit: "dB" },
  { key: "harshness_cut_db", label: "Harshness Cut (4-8 kHz)", min: -8, max: 4, step: 0.5, unit: "dB" },
  { key: "limiter_ceiling_dbfs", label: "Limiter Ceiling", min: -6, max: -0.1, step: 0.1, unit: "dBFS" },
];

function hasArtifact(workspace, name) {
  return (workspace.stages || []).some((s) => (s.artifacts || []).some((a) => a.name === name));
}

export function renderMixConsole(container, state, actions) {
  const mix = state.config.remix.mix;
  const busy = Boolean(state.activeJob || state.upload.active);
  const canRemix =
    state.workspace.has_media &&
    hasArtifact(state.workspace, "chimera_dry.wav") &&
    hasArtifact(state.workspace, "instrumental.wav");
  const hasVideo = Boolean(state.workspace.media_info && state.workspace.media_info.has_video);

  const primaryNodes = PRIMARY_MIX_SLIDERS.map((s) =>
    makeSliderField({
      id: `mix-${s.key}`,
      label: s.label,
      min: s.min,
      max: s.max,
      step: s.step,
      value: mix[s.key],
      unit: s.unit,
      onChange: (v) => (mix[s.key] = v),
    })
  );

  const advNodes = ADV_MIX_SLIDERS.map((s) =>
    makeSliderField({
      id: `mix-${s.key}`,
      label: s.label,
      min: s.min,
      max: s.max,
      step: s.step,
      value: mix[s.key],
      unit: s.unit,
      onChange: (v) => (mix[s.key] = v),
    })
  );

  const btnRemix = el("button", {
    type: "button",
    className: "btn-primary",
    disabled: busy || !canRemix,
    textContent: "Apply Instant Remix",
    onClick: () => actions.runRemix(),
  });

  const btnRemux = hasVideo
    ? el("button", {
        type: "button",
        className: state.workspace.mp4_stale ? "btn-primary" : "ghost-pill",
        disabled: busy || !canRemix,
        textContent: "Update Video / Export MP4",
        onClick: () => actions.runRemux(),
      })
    : null;

  const btnReset = el("button", {
    type: "button",
    className: "ghost-pill",
    disabled: busy,
    textContent: "Reset Defaults",
    onClick: () => {
      Object.assign(state.config.remix.mix, DEFAULT_MIX_CONFIG);
      renderMixConsole(container, state, actions);
    },
  });

  setChildren(
    container,
    el(
      "div",
      { className: "drawer-section" },
      el("p", {
        className: "hint",
        textContent: "Re-mixes cover.wav instantly without re-running CHIMERA synthesis. Heavy MP4 remux runs only on explicit export.",
      }),
      ...primaryNodes,
      el(
        "details",
        { className: "details-box" },
        el("summary", { textContent: "EQ, Reverb RT60 & Limiter" }),
        el("div", { className: "details-content" }, ...advNodes)
      ),
      !canRemix
        ? el("p", { className: "hint", textContent: "Run synthesis first (chimera_dry.wav + instrumental.wav required)." })
        : null,
      el("div", { className: "btn-row" }, btnRemix, btnRemux, btnReset)
    )
  );
}

function modelBadgeClass(status) {
  if (status === "installed") return "badge badge-ok";
  if (status === "corrupt") return "badge badge-err";
  return "badge badge-warn";
}

export function renderModelManager(container, state, actions) {
  const models = state.models || [];
  const dlJob = state.activeModelJob;
  const nodes = [];

  if (dlJob && dlJob.status === "running") {
    const pct = dlJob.total ? Math.min(100, Math.round(((dlJob.done || 0) / dlJob.total) * 100)) : null;
    nodes.push(
      el(
        "div",
        { className: "drawer-section" },
        el("div", { className: "status-row" }, el("strong", { textContent: dlJob.message || "Downloading model…" }), el("button", { type: "button", className: "btn-danger", textContent: "Cancel", onClick: () => actions.cancelJob(dlJob.job_id) })),
        el("progress", pct !== null ? { max: 100, value: pct } : { max: 100 }),
        dlJob.total ? el("span", { className: "hint", textContent: `${formatBytes(dlJob.done || 0)} / ${formatBytes(dlJob.total)}` }) : null
      )
    );
  }

  for (const m of models) {
    const isInstalled = m.status === "installed";
    const dlBusy = Boolean(dlJob && dlJob.status === "running");
    const verifyMsg = state.verifyFeedback[m.model_id];

    const dlBtn = el("button", {
      type: "button",
      className: isInstalled ? "ghost-pill" : "btn-primary",
      disabled: dlBusy,
      textContent: isInstalled ? "Re-download" : "Download",
      onClick: () => actions.downloadModel(m.model_id, isInstalled),
    });

    const verifyBtn = isInstalled
      ? el("button", {
          type: "button",
          className: "ghost-pill",
          disabled: dlBusy,
          textContent: "Verify SHA-256",
          onClick: () => actions.verifyModel(m.model_id),
        })
      : null;

    nodes.push(
      el(
        "div",
        { className: "artifact-card" },
        el(
          "div",
          { className: "artifact-top" },
          el(
            "div",
            null,
            el("div", { className: "artifact-name", textContent: m.model_id }),
            el("div", { className: "artifact-sub", textContent: `${m.stage} · ${formatBytes(m.size_bytes)}` })
          ),
          el("span", { className: modelBadgeClass(m.status), textContent: m.status })
        ),
        el("p", { className: "hint", textContent: `${m.attribution} (${m.license_note})` }),
        m.usage_caveat ? el("p", { className: "hint", textContent: `Notice: ${m.usage_caveat}` }) : null,
        verifyMsg ? el("p", { className: "hint", textContent: verifyMsg }) : null,
        el("div", { className: "btn-row" }, dlBtn, verifyBtn)
      )
    );
  }

  setChildren(container, nodes);
}

export function renderLicensesDrawer(container, state) {
  const notices = state.notices;
  if (!notices) {
    setChildren(container, el("p", { className: "hint", textContent: "Loading local license notices…" }));
    return;
  }

  const creditCards = (notices.primary_credits || []).map((c) =>
    el(
      "div",
      { className: "artifact-card" },
      el("strong", { textContent: c.name }),
      el("span", { className: "hint", textContent: `${c.author} · ${c.license}` }),
      el("span", { className: "hint", textContent: c.role })
    )
  );

  const modelCards = (notices.models || []).map((m) =>
    el(
      "div",
      { className: "artifact-card" },
      el("div", { className: "artifact-name", textContent: `${m.model_id} (${m.stage})` }),
      el("div", { className: "hint", textContent: `${m.attribution} · ${m.license_note}` }),
      m.usage_caveat ? el("div", { className: "hint", textContent: m.usage_caveat }) : null
    )
  );

  setChildren(
    container,
    el("div", { className: "drawer-section" }, el("h3", { className: "section-label", textContent: "Core Project Credits" }), ...creditCards),
    el("div", { className: "drawer-section" }, el("h3", { className: "section-label", textContent: "Local Model Notices" }), ...modelCards),
    el(
      "details",
      { className: "details-box" },
      el("summary", { textContent: "MODELS_AND_LICENSES.md (full local text)" }),
      el("pre", { className: "json-preview", textContent: notices.models_and_licenses_text || "" })
    ),
    el(
      "details",
      { className: "details-box" },
      el("summary", { textContent: "THIRD_PARTY_NOTICES.md (full local text)" }),
      el("pre", { className: "json-preview", textContent: notices.third_party_notices_text || "" })
    )
  );
}

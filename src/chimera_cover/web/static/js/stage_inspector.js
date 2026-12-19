/* Contextual Stage Inspector for all 8 pipeline stages, lyrics editor, and artifacts. */

import { fetchArtifactText } from "./api.js";
import { el, formatBytes, formatDuration, setChildren, utf8ByteLength } from "./dom.js";
import { STAGE_META } from "./state.js";

const MAX_LYRICS_BYTES = 262_144;

const STAGE_DESCRIPTIONS = {
  ingest: "Demux local media with ffprobe/ffmpeg into 48 kHz stereo PCM.",
  separate: "Isolate lead vocals and instrumental backing offline via MDX-Net ONNX.",
  analyze: "Extract 100 Hz F0 contour, breath/pressure curves, and vocal body proportions.",
  transcribe: "Transcribe vocals offline with Silero VAD + Whisper and prepare lyrics.txt.",
  align: "Force-align lyrics word-by-word to audio via Wav2Vec2 CTC.",
  plan: "Convert aligned lyrics into calibrated IPA syllables and assemble SongIR v1.",
  render: "Synthesize dry vocals (and optional .tele vocal-tract telemetry) with Rust CHIMERA.",
  mix: "Apply CloseMic post-DSP, loudness matching, pocket ducking, and optional MP4 remux.",
};

export function makeSelectField(id, label, value, options, onChange) {
  const select = el(
    "select",
    { id, className: "field-input", onChange: (e) => onChange(e.target.value) },
    options.map(([optVal, optLabel]) =>
      el("option", { value: optVal, textContent: optLabel, selected: String(value) === String(optVal) })
    )
  );
  return el("div", { className: "field-row" }, el("label", { for: id, textContent: label }), select);
}

export function makeCheckboxField(id, label, checked, onChange) {
  return el(
    "label",
    { className: "check-row", for: id },
    el("input", { id, type: "checkbox", checked: Boolean(checked), onChange: (e) => onChange(e.target.checked) }),
    el("span", { textContent: label })
  );
}

export function makeSliderField({ id, label, min, max, step, value, unit = "", onChange }) {
  const fmt = (v) => (unit ? `${v} ${unit}` : `${v}`);
  const valSpan = el("span", { className: "slider-val", textContent: fmt(value) });
  const input = el("input", {
    id,
    type: "range",
    min,
    max,
    step,
    value,
    "aria-valuetext": fmt(value),
    onInput: (e) => {
      const next = Number(e.target.value);
      valSpan.textContent = fmt(next);
      input.setAttribute("aria-valuetext", fmt(next));
      onChange(next);
    },
  });
  return el("div", { className: "slider-row" }, el("label", { for: id, textContent: label }), valSpan, input);
}

function buildSummaryCard(stageId, workspace, entry) {
  const summary = (entry && entry.summary) || {};
  const pairs = [];
  if (stageId === "ingest" && workspace.media_info) {
    const mi = workspace.media_info;
    pairs.push(["Duration", formatDuration(mi.duration_sec)]);
    pairs.push(["Stream", mi.has_video ? `${mi.video_width || "?"}x${mi.video_height || "?"}` : "Audio-only"]);
    if (mi.sample_rate) {
      pairs.push(["Sample Rate", `${mi.sample_rate} Hz`]);
    }
  } else if (stageId === "analyze" && summary.voiced_ratio != null) {
    pairs.push(["Voiced", `${Math.round(summary.voiced_ratio * 100)}%`]);
    pairs.push(["Notes", String(summary.note_count ?? 0)]);
    if (summary.suggested_body) {
      const f = Number(summary.suggested_body.female ?? 0).toFixed(2);
      const c = Number(summary.suggested_body.child ?? 0).toFixed(2);
      pairs.push(["Suggested Tract", `light=${f}, compact=${c}`]);
    }
  } else if (stageId === "transcribe" && summary.segment_count != null) {
    pairs.push(["Detected Lang", (summary.detected_language || "?").toUpperCase()]);
    pairs.push(["Segments", String(summary.segment_count)]);
  } else if (stageId === "align" && summary.word_count != null) {
    pairs.push(["Language", (summary.language || "?").toUpperCase()]);
    pairs.push(["Words", String(summary.word_count)]);
    if (summary.coverage != null) {
      pairs.push(["Coverage", `${Math.round(summary.coverage * 100)}%`]);
    }
  } else if (stageId === "plan" && summary.phrase_count != null) {
    pairs.push(["Phrases", String(summary.phrase_count)]);
    pairs.push(["Notes", String(summary.note_count ?? 0)]);
    pairs.push(["Words", String(summary.word_count ?? 0)]);
  }
  if (pairs.length === 0) {
    return null;
  }
  return el(
    "div",
    { className: "summary-grid" },
    pairs.map(([k, v]) =>
      el("div", { className: "summary-item" }, el("span", { className: "summary-key", textContent: k }), el("span", { className: "summary-val", textContent: v }))
    )
  );
}

function buildLyricsEditor(state, actions) {
  const bytes = utf8ByteLength(state.lyrics.text);
  const dirty = state.lyrics.text !== state.lyrics.savedText;
  const countEl = el("span", { className: "hint", textContent: `${formatBytes(bytes)} / 256 KB${dirty ? " · unsaved" : ""}` });
  const textarea = el("textarea", {
    id: "lyrics-textarea",
    className: "lyrics-edit",
    value: state.lyrics.text,
    placeholder: "Paste or edit lyrics here (one phrase per line). Leave empty for automatic Whisper transcription.",
    onInput: (e) => {
      state.lyrics.text = e.target.value;
      state.lyrics.customActive = Boolean(e.target.value.trim());
      const nowBytes = utf8ByteLength(state.lyrics.text);
      const nowDirty = state.lyrics.text !== state.lyrics.savedText;
      countEl.textContent = `${formatBytes(nowBytes)} / 256 KB${nowDirty ? " · unsaved" : ""}`;
    },
  });

  const busy = Boolean(state.activeJob || !state.workspace.has_media);
  const saveBtn = el("button", {
    type: "button",
    className: "ghost-pill",
    disabled: busy || bytes > MAX_LYRICS_BYTES,
    textContent: "Save lyrics.txt",
    onClick: () => actions.saveLyrics(),
  });
  const clearBtn = el("button", {
    type: "button",
    className: "ghost-pill",
    disabled: busy || (!state.lyrics.text && !state.lyrics.customActive),
    textContent: "Use Auto ASR",
    onClick: () => {
      state.lyrics.text = "";
      state.lyrics.customActive = false;
      textarea.value = "";
      countEl.textContent = "Auto ASR active";
    },
  });

  const langHint =
    state.config.prepare.language === "auto" && !state.workspace.resolved_language
      ? el("p", {
          className: "hint",
          textContent: "Note: Custom lyrics require an explicit Language (EN or DE) instead of Auto.",
        })
      : null;

  return el(
    "div",
    { className: "drawer-section" },
    el("h3", { className: "section-label", textContent: "Editable Lyrics (lyrics.txt)" }),
    el("label", { className: "sr-only", for: "lyrics-textarea", textContent: "Lyrics text" }),
    textarea,
    langHint,
    el("div", { className: "btn-row" }, saveBtn, clearBtn, countEl)
  );
}

function buildStageParams(stageId, state, actions) {
  const prep = state.config.prepare;
  const plan = state.config.plan;
  const synth = state.config.synthesize;
  const remix = state.config.remix;

  if (stageId === "separate") {
    const adv = el(
      "details",
      { className: "details-box" },
      el("summary", { textContent: "Advanced separation options" }),
      el(
        "div",
        { className: "details-content" },
        makeSliderField({
          id: "sep-overlap",
          label: "MDX Chunk Overlap",
          min: 0,
          max: 0.75,
          step: 0.05,
          value: prep.overlap,
          onChange: (v) => (prep.overlap = v),
        }),
        makeSliderField({
          id: "sep-threads",
          label: "ORT Threads",
          min: 1,
          max: 4,
          step: 1,
          value: prep.threads,
          onChange: (v) => (prep.threads = Math.round(v)),
        })
      )
    );
    return el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: "Separation Parameters" }),
      makeSelectField(
        "sep-vocal-model",
        "Vocal Model",
        prep.vocal_model,
        [
          ["uvr-mdx-voc-ft", "uvr-mdx-voc-ft (Default)"],
          ["kim-vocal-2", "kim-vocal-2"],
        ],
        (v) => (prep.vocal_model = v)
      ),
      makeSelectField(
        "sep-dereverb",
        "De-reverb",
        prep.dereverb || "none",
        [
          ["auto", "Auto (FoxJoy MDX)"],
          ["none", "Disabled"],
        ],
        (v) => (prep.dereverb = v)
      ),
      makeCheckboxField("sep-lead-only", "Lead-only pass (karaoke model)", prep.lead_only, (v) => (prep.lead_only = v)),
      adv
    );
  }

  if (stageId === "transcribe" || stageId === "align") {
    return el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: "ASR & Alignment Parameters" }),
      makeSelectField(
        "prep-lang",
        "Language",
        prep.language,
        [
          ["auto", "Auto (Whisper detect)"],
          ["en", "English (EN)"],
          ["de", "German (DE)"],
        ],
        (v) => {
          prep.language = v;
          actions.syncTopQuickControls();
        }
      ),
      makeSelectField(
        "prep-asr-model",
        "Whisper ASR Model",
        prep.asr_model,
        [
          ["whisper-large-v3-turbo", "whisper-large-v3-turbo (Default)"],
          ["whisper-small", "whisper-small"],
          ["whisper-base", "whisper-base"],
        ],
        (v) => (prep.asr_model = v)
      )
    );
  }

  if (stageId === "plan") {
    const bodySliders = el(
      "div",
      { className: "details-content", hidden: !plan.manualBody },
      makeSliderField({
        id: "plan-female",
        label: "Lighter Tract Mix",
        min: 0,
        max: 1,
        step: 0.05,
        value: plan.female,
        onChange: (v) => {
          plan.female = v;
          actions.syncTopQuickControls();
        },
      }),
      makeSliderField({
        id: "plan-child",
        label: "Compact Tract Mix",
        min: 0,
        max: 1,
        step: 0.05,
        value: plan.child,
        onChange: (v) => {
          plan.child = v;
          actions.syncTopQuickControls();
        },
      })
    );

    const adv = el(
      "details",
      { className: "details-box" },
      el("summary", { textContent: "Advanced anatomy & phrasing" }),
      el(
        "div",
        { className: "details-content" },
        makeCheckboxField("plan-manual-body", "Manual vocal-tract override", plan.manualBody, (v) => {
          plan.manualBody = v;
          bodySliders.hidden = !v;
          actions.syncTopQuickControls();
        }),
        bodySliders,
        makeSliderField({
          id: "plan-phrase-gap",
          label: "Phrase Gap",
          min: 0.05,
          max: 1.0,
          step: 0.05,
          value: plan.phrase_gap_sec,
          unit: "s",
          onChange: (v) => (plan.phrase_gap_sec = v),
        }),
        makeSliderField({
          id: "plan-linebreak-gap",
          label: "Line-Break Gap",
          min: 0.05,
          max: 0.8,
          step: 0.02,
          value: plan.line_break_gap_sec,
          unit: "s",
          onChange: (v) => (plan.line_break_gap_sec = v),
        })
      )
    );

    return el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: "SongIR Planner Parameters" }),
      makeSelectField(
        "plan-voice-preset",
        "Voice Preset",
        plan.voice_preset,
        [
          ["auto", "Auto (analyzed body)"],
          ["low", "Low"],
          ["mid", "Mid"],
          ["high", "High"],
          ["treble", "Treble"],
        ],
        (v) => {
          plan.voice_preset = v;
          actions.syncTopQuickControls();
        }
      ),
      makeSliderField({
        id: "plan-semitones",
        label: "Pitch Shift",
        min: -24,
        max: 24,
        step: 1,
        value: plan.semitones,
        unit: "st",
        onChange: (v) => (plan.semitones = v),
      }),
      makeSliderField({
        id: "plan-epilarynx",
        label: "Epilarynx Narrowing",
        min: 0,
        max: 1,
        step: 0.05,
        value: plan.epilarynx,
        onChange: (v) => (plan.epilarynx = v),
      }),
      makeCheckboxField(
        "plan-fill-vocalizations",
        "Auto-fill wordless vocalizations",
        plan.fill_vocalizations,
        (v) => (plan.fill_vocalizations = v)
      ),
      adv
    );
  }

  if (stageId === "render") {
    return el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: "CHIMERA Synthesis Options" }),
      makeCheckboxField("render-tele", "Export .tele vocal-tract telemetry", synth.tele, (v) => (synth.tele = v)),
      makeCheckboxField("render-float", "32-bit float PCM dry WAV", synth.float_pcm, (v) => (synth.float_pcm = v))
    );
  }

  if (stageId === "mix") {
    return el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: "Remux & Output Options" }),
      makeCheckboxField("mix-remux-video", "Remux cover.mp4 during pipeline", remix.remux_video, (v) => (remix.remux_video = v)),
      makeSelectField(
        "mix-bitrate",
        "MP4 AAC Bitrate",
        remix.audio_bitrate,
        [
          ["128k", "128 kbps"],
          ["192k", "192 kbps (Default)"],
          ["256k", "256 kbps"],
          ["320k", "320 kbps"],
        ],
        (v) => (remix.audio_bitrate = v)
      ),
      el("button", {
        type: "button",
        className: "ghost-pill",
        textContent: "Open Instant Mix Console",
        onClick: () => actions.openDrawer("mix"),
      })
    );
  }

  return null;
}

function buildArtifactCard(art, state) {
  const revUrl = `${art.url}?t=${state.mediaRevision}`;
  const header = el(
    "div",
    { className: "artifact-top" },
    el(
      "div",
      null,
      el("div", { className: "artifact-name", textContent: art.name }),
      el("div", { className: "artifact-sub", textContent: `${formatBytes(art.size_bytes)} · ${art.mime_type}` })
    ),
    el("a", { className: "ghost-pill", href: art.download_url, download: art.name, textContent: "Download" })
  );

  const children = [header];
  if (art.playable && art.mime_type.startsWith("audio/")) {
    children.push(el("audio", { className: "artifact-audio", controls: true, preload: "none", src: revUrl }));
  }

  if (art.name.endsWith(".json") || art.name === "lyrics.txt") {
    const pre = el("pre", { className: "json-preview", textContent: "Expand to load preview…" });
    const cached = state.artifactPreviewCache[art.name];
    if (cached) {
      pre.textContent = cached;
    }
    const details = el(
      "details",
      {
        className: "details-box",
        onToggle: async (e) => {
          if (!e.target.open || state.artifactPreviewCache[art.name]) {
            return;
          }
          pre.textContent = "Loading preview…";
          try {
            const { text, truncated, totalBytes } = await fetchArtifactText(art.name);
            const suffix = truncated ? `\n\n… [truncated at 24 KB of ${formatBytes(totalBytes)}; use Download for full file]` : "";
            const body = text + suffix;
            state.artifactPreviewCache[art.name] = body;
            pre.textContent = body;
          } catch (err) {
            pre.textContent = `Preview failed: ${err.message}`;
          }
        },
      },
      el("summary", { textContent: art.name.endsWith(".json") ? "Preview JSON" : "Preview Text" }),
      pre
    );
    children.push(details);
  }

  return el("div", { className: "artifact-card" }, ...children);
}

export function renderStageInspector(container, state, actions) {
  const stageId = state.selectedStage || "ingest";
  const meta = STAGE_META.find((s) => s.id === stageId) || STAGE_META[0];
  const entry = (state.workspace.stages || []).find((s) => s.id === stageId);
  const busy = Boolean(state.activeJob || state.upload.active);
  const hasMedia = Boolean(state.workspace.has_media);

  const nodes = [
    el(
      "div",
      { className: "drawer-section" },
      el("p", { className: "hint", textContent: STAGE_DESCRIPTIONS[stageId] || "" }),
      buildSummaryCard(stageId, state.workspace, entry),
      el(
        "div",
        { className: "btn-row" },
        el("button", {
          type: "button",
          className: "ghost-pill",
          disabled: !hasMedia || busy,
          textContent: `Run up to ${meta.title}`,
          onClick: () => actions.runStage(stageId),
        }),
        el("button", {
          type: "button",
          className: "btn-primary",
          disabled: !hasMedia || busy,
          textContent: "Run to Final Cover",
          onClick: () => actions.runDownstream(stageId),
        })
      )
    ),
  ];

  const paramsCard = buildStageParams(stageId, state, actions);
  if (paramsCard) {
    nodes.push(paramsCard);
  }

  if (stageId === "transcribe" || stageId === "align") {
    nodes.push(buildLyricsEditor(state, actions));
  }

  const artifacts = (entry && entry.artifacts) || [];
  nodes.push(
    el(
      "div",
      { className: "drawer-section" },
      el("h3", { className: "section-label", textContent: `Stage Artifacts (${artifacts.length})` }),
      artifacts.length > 0
        ? artifacts.map((art) => buildArtifactCard(art, state))
        : el("p", { className: "hint", textContent: "No artifacts generated for this stage yet." })
    )
  );

  setChildren(container, nodes);
}

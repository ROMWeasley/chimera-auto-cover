/* Client-side state model and schema-safe config payload builders. */

export const STAGE_META = [
  { id: "ingest", idx: "01", title: "Ingest", defaultMeta: "48 kHz · probe", downstream: "cover" },
  { id: "separate", idx: "02", title: "Separate", defaultMeta: "vocals + inst", downstream: "cover" },
  { id: "analyze", idx: "03", title: "Pitch F0", defaultMeta: "SwiftF0 · body", downstream: "cover" },
  { id: "transcribe", idx: "04", title: "Transcribe", defaultMeta: "Whisper + VAD", downstream: "cover" },
  { id: "align", idx: "05", title: "Align", defaultMeta: "Wav2Vec2 CTC", downstream: "cover" },
  { id: "plan", idx: "06", title: "SongIR Plan", defaultMeta: "G2P · notes", downstream: "synthesize" },
  { id: "render", idx: "07", title: "Synthesize", defaultMeta: "Chimera + .tele", downstream: "synthesize" },
  { id: "mix", idx: "08", title: "Mix & Remux", defaultMeta: "LUFS · MP4", downstream: "synthesize" },
];

const STAGE_ALIAS_MAP = new Map([
  ...STAGE_META.map((s) => [s.id, s.id]),
  ["probe", "ingest"],
  ["dereverb", "separate"],
  ["lead_only", "separate"],
  ["lead_fallback", "separate"],
  ["karaoke", "separate"],
  ["resample_in", "separate"],
  ["resample_out", "separate"],
  ["remux", "mix"],
]);

export function canonicalStageId(rawStage) {
  if (!rawStage) {
    return null;
  }
  return STAGE_ALIAS_MAP.get(String(rawStage)) || null;
}

export const DEFAULT_MIX_CONFIG = Object.freeze({
  proximity_db: 2.0,
  presence_db: 2.5,
  harshness_cut_db: -2.0,
  comp_threshold_dbfs: -18.0,
  comp_ratio: 3.5,
  comp_attack_ms: 8.0,
  comp_release_ms: 70.0,
  comp_knee_db: 6.0,
  reverb_mix: 0.14,
  reverb_rt60_sec: 0.75,
  vocal_gain_db: 0.0,
  backing_mix: 0.0,
  duck_depth_db: -2.5,
  duck_low_hz: 300.0,
  duck_high_hz: 3500.0,
  target_lufs: -14.0,
  limiter_ceiling_dbfs: -1.0,
});

export function createInitialState() {
  return {
    session: {
      version: "0.1.0",
      max_upload_bytes: 4096 * 1024 * 1024,
      ephemeral_workspace: true,
    },
    workspace: {
      run_id: null,
      ephemeral: true,
      has_media: false,
      original_filename: null,
      media_info: null,
      resolved_language: null,
      has_lyrics: false,
      mp4_stale: false,
      stages: STAGE_META.map((s) => ({ id: s.id, status: "pending", summary: {}, artifacts: [] })),
      active_job_ids: [],
    },
    models: [],
    notices: null,
    activeDrawer: null,
    activeModal: null,
    selectedStage: "ingest",
    selectedSource: "auto",
    mediaRevision: 1,
    activeJob: null,
    runningStage: null,
    activeModelJob: null,
    upload: {
      active: false,
      loaded: 0,
      total: 0,
      filename: "",
    },
    banner: null,
    verifyFeedback: {},
    artifactPreviewCache: {},
    lyrics: {
      text: "",
      savedText: "",
      customActive: false,
      loadedForRunId: null,
    },
    config: {
      prepare: {
        language: "auto",
        vocal_model: "uvr-mdx-voc-ft",
        asr_model: "whisper-large-v3-turbo",
        lead_only: false,
        dereverb: "auto",
        overlap: 0.25,
        threads: 2,
      },
      plan: {
        voice_preset: "auto",
        manualBody: false,
        female: 0.5,
        child: 0.0,
        epilarynx: 0.7,
        semitones: 0.0,
        phrase_gap_sec: 0.25,
        line_break_gap_sec: 0.18,
        fill_vocalizations: false,
      },
      synthesize: {
        tele: true,
        float_pcm: false,
      },
      remix: {
        remux_video: true,
        audio_bitrate: "192k",
        mix: { ...DEFAULT_MIX_CONFIG },
      },
    },
  };
}

export function resolveEffectiveLanguage(state) {
  const configured = state.config.prepare.language;
  if (configured && configured !== "auto") {
    return configured;
  }
  const resolved = state.workspace && state.workspace.resolved_language;
  return resolved === "en" || resolved === "de" ? resolved : null;
}

export function buildPreparePayload(state, { allowAutoWithCustomLyrics = false } = {}) {
  const prep = state.config.prepare;
  let language = prep.language;
  const hasCustomLyrics = Boolean(state.lyrics.customActive && state.lyrics.text.trim());

  if (hasCustomLyrics && language === "auto") {
    const resolved = resolveEffectiveLanguage(state);
    if (resolved) {
      language = resolved;
    } else if (!allowAutoWithCustomLyrics) {
      const err = new Error("Select Language (EN or DE) when running with custom lyrics.");
      err.needsLanguage = true;
      throw err;
    }
  }

  const out = {
    language,
    vocal_model: prep.vocal_model,
    asr_model: prep.asr_model,
    lead_only: Boolean(prep.lead_only),
    dereverb: prep.dereverb === "none" ? null : prep.dereverb,
    overlap: Number(prep.overlap),
    threads: Number(prep.threads),
  };
  if (hasCustomLyrics) {
    out.lyrics_text = state.lyrics.text;
  }
  return out;
}

export function buildRemixPayload(state, { remuxVideo = null } = {}) {
  const r = state.config.remix;
  const mixOut = {};
  for (const [k, v] of Object.entries(r.mix)) {
    mixOut[k] = v === null ? null : Number(v);
  }
  return {
    remux_video: remuxVideo !== null ? Boolean(remuxVideo) : Boolean(r.remux_video),
    audio_bitrate: String(r.audio_bitrate || "192k"),
    mix: mixOut,
  };
}

export function buildSynthesizePayload(state) {
  const p = state.config.plan;
  const planOut = {
    language: resolveEffectiveLanguage(state),
    voice_preset: p.voice_preset,
    female: p.manualBody ? Number(p.female) : null,
    child: p.manualBody ? Number(p.child) : null,
    epilarynx: Number(p.epilarynx),
    semitones: Number(p.semitones),
    phrase_gap_sec: Number(p.phrase_gap_sec),
    line_break_gap_sec: Number(p.line_break_gap_sec),
    fill_vocalizations: Boolean(p.fill_vocalizations),
  };
  return {
    plan: planOut,
    remix: buildRemixPayload(state),
    tele: Boolean(state.config.synthesize.tele),
    float_pcm: Boolean(state.config.synthesize.float_pcm),
  };
}

//! Renderer bridging `RenderRequest` JSON to the `chimera` voice engine.

pub mod anatomy;
mod schedule;
mod telemetry;
mod wav;

use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix};
use chimera::phonetics::sing::SungNote;
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};
use schedule::{PhraseScheduler, body_default_f0, midi_to_hz, resolve_continuous_f0};
use serde::{Deserialize, Serialize};
use telemetry::TelemetryWriter;

pub use anatomy::{
    AnatomyExport, AnatomyExportOptions, MAX_EXPORT_FRAMES, export_anatomy, export_anatomy_file,
    write_anatomy_json,
};
pub use telemetry::{MAX_TELE_BYTES, TeleHeader, parse_tele_header};
pub use wav::{encode_wav, write_wav};

pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub const MIN_SAMPLE_RATE: u32 = 8_000;
pub const MAX_SAMPLE_RATE: u32 = 192_000;
pub const MAX_DURATION_SEC: f64 = 3_600.0;
pub const DEFAULT_FRAME_HOP: usize = 480;
pub const DEFAULT_F0_GLIDE_SEC: f64 = 0.015;
pub const TELE_HOP: usize = 768;
pub const TELE_SCOPE: usize = 32;
pub const TELE_VERSION: u32 = 1;

const MIN_ACTIVE_PHRASE_PRESSURE_CMH2O: f64 = 6.5;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderRequest {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    pub duration_sec: f64,
    #[serde(default)]
    pub voice: VoiceConfig,
    #[serde(default)]
    pub phrases: Vec<Phrase>,
    #[serde(default)]
    pub frames: Option<FrameTracks>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VoiceConfig {
    pub body: BodyMix,
    pub epilarynx: Option<f64>,
    pub pressure: f64,
    pub tension: f64,
    pub brightness: f64,
    pub breathiness: f64,
    pub roughness: f64,
    pub fry: f64,
    pub vibrato_rate: f64,
    pub f0_glide: f64,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            body: BodyMix::default(),
            epilarynx: None,
            pressure: 9.0,
            tension: 0.55,
            brightness: 0.25,
            breathiness: 0.15,
            roughness: 0.1,
            fry: 0.0,
            vibrato_rate: 6.0,
            f0_glide: DEFAULT_F0_GLIDE_SEC,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phrase {
    pub t0_sec: f64,
    #[serde(default)]
    pub vibrato_cents: f64,
    pub notes: Vec<SungNote>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct FrameTracks {
    #[serde(default = "default_frame_hop")]
    pub hop_samples: usize,
    pub f0_hz: Option<Vec<f64>>,
    pub pressure_cmh2o: Option<Vec<f64>>,
    pub tension: Option<Vec<f64>>,
    pub brightness: Option<Vec<f64>>,
    pub breathiness: Option<Vec<f64>>,
}

pub struct RenderOutput {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
    pub tele: Option<Vec<u8>>,
}

fn default_sample_rate() -> u32 {
    DEFAULT_SAMPLE_RATE
}

fn default_frame_hop() -> usize {
    DEFAULT_FRAME_HOP
}

fn frame_val(track: &Option<Vec<f64>>, idx: usize) -> Option<f64> {
    track
        .as_deref()
        .and_then(|v| v.get(idx).copied())
        .filter(|x| x.is_finite())
}

fn apply_frame(
    voice: &mut HumanVoice,
    frames: &FrameTracks,
    resolved_f0: Option<&[f64]>,
    in_active_phrase: bool,
    idx: usize,
    cfg: &VoiceConfig,
) {
    let f0 = resolved_f0
        .and_then(|v| v.get(idx).copied())
        .filter(|&x| x.is_finite() && x > 0.0);
    let raw_pressure = frame_val(&frames.pressure_cmh2o, idx).filter(|&x| x >= 0.0);
    // Keep lung pressure alive inside active phrases so pre-onset consonants and stop closures
    // retain airflow even when the source track's acoustic RMS dips to silence.
    let pressure = raw_pressure.map(|p| {
        if in_active_phrase {
            p.max(MIN_ACTIVE_PHRASE_PRESSURE_CMH2O.min(cfg.pressure))
        } else {
            p
        }
    });
    let tension = frame_val(&frames.tension, idx).map(|x| x.clamp(0.0, 1.0));
    let brightness = frame_val(&frames.brightness, idx).map(|x| x.clamp(0.0, 1.0));
    let breathiness = frame_val(&frames.breathiness, idx).map(|x| x.clamp(0.0, 1.0));

    if f0.is_some()
        || pressure.is_some()
        || tension.is_some()
        || brightness.is_some()
        || breathiness.is_some()
    {
        voice.set_source(&SourcePatch {
            f0,
            glide: f0.map(|_| cfg.f0_glide),
            pressure,
            tension,
            brightness,
            breathiness,
            ..Default::default()
        });
    }
}

/// Render dry vocals (and optional `CHTL` v1 telemetry) aligned to `t = 0.0`.
pub fn render(req: &RenderRequest, record_tele: bool) -> Result<RenderOutput, String> {
    render_with_progress(req, record_tele, |_, _| {})
}

/// Render dry vocals while invoking `on_progress(samples_done, total_samples)`.
pub fn render_with_progress<F>(
    req: &RenderRequest,
    record_tele: bool,
    mut on_progress: F,
) -> Result<RenderOutput, String>
where
    F: FnMut(usize, usize),
{
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&req.sample_rate) {
        return Err(format!(
            "sample_rate must be within {}..={}, got {}",
            MIN_SAMPLE_RATE, MAX_SAMPLE_RATE, req.sample_rate
        ));
    }
    if !req.duration_sec.is_finite()
        || req.duration_sec <= 0.0
        || req.duration_sec > MAX_DURATION_SEC
    {
        return Err(format!(
            "duration_sec must be in (0, {}], got {}",
            MAX_DURATION_SEC, req.duration_sec
        ));
    }
    if let Some(frames) = &req.frames
        && frames.hop_samples == 0
    {
        return Err("frames.hop_samples must be > 0".into());
    }

    chimera::init();

    let mut ordered_phrases: Vec<&Phrase> = req
        .phrases
        .iter()
        .filter(|p| !p.notes.is_empty())
        .collect();
    ordered_phrases.sort_by(|a, b| a.t0_sec.total_cmp(&b.t0_sec));

    let fs = req.sample_rate as f64;
    let total_samples = (req.duration_sec * fs).round() as usize;
    let needs_preroll = ordered_phrases.iter().any(|p| p.t0_sec < 0.4);
    let pre_roll_sec = if needs_preroll { 0.5 } else { 0.0 };
    let pre_roll_samples = (pre_roll_sec * fs).round() as usize;

    let hop = req.frames.as_ref().map_or(usize::MAX, |f| f.hop_samples);
    let hop_sec = if hop == usize::MAX {
        0.01
    } else {
        hop as f64 / fs
    };
    let first_note_hz = ordered_phrases
        .first()
        .and_then(|p| p.notes.first())
        .map(|n| midi_to_hz(n.midi));
    let fallback_hz = first_note_hz.unwrap_or_else(|| body_default_f0(req.voice.body));
    let resolved_f0: Option<Vec<f64>> = req
        .frames
        .as_ref()
        .and_then(|f| f.f0_hz.as_deref())
        .map(|raw| resolve_continuous_f0(raw, hop_sec, fallback_hz));
    let continuous_f0 = resolved_f0.is_some();
    let init_f0 = resolved_f0
        .as_deref()
        .and_then(|v| v.first().copied())
        .unwrap_or(fallback_hz);

    let mut voice = HumanVoice::new(fs, req.voice.body.body(), oversample_for(fs));
    if let Some(epilarynx) = req.voice.epilarynx {
        voice.set_articulation(
            &ArticPatch::default().with(ArticKey::Epilarynx, epilarynx),
            None,
        );
    }

    voice.set_source(&SourcePatch {
        f0: Some(init_f0),
        pressure: Some(req.voice.pressure),
        tension: Some(req.voice.tension),
        brightness: Some(req.voice.brightness),
        breathiness: Some(req.voice.breathiness),
        roughness: Some(req.voice.roughness),
        fry: Some(req.voice.fry),
        vibrato_rate: Some(req.voice.vibrato_rate),
        glide: Some(0.002),
        vibrato_depth: if continuous_f0 { Some(0.0) } else { None },
        ..Default::default()
    });
    // HumanVoice::new initializes private `f0` and `glottis.f0_now` to 110 Hz; silently settle
    // pitch with `gate = 0` before scheduling so t = 0.0 never starts with a 110 Hz swoop.
    let settle_samples = ((0.025 * fs).round() as usize).max(64);
    let mut settle_buf = vec![0.0f32; settle_samples];
    voice.render(&mut settle_buf);
    voice.clock = 0.0;
    voice.set_source(&SourcePatch {
        glide: Some(if continuous_f0 { req.voice.f0_glide } else { 0.03 }),
        ..Default::default()
    });

    let mut scheduler = PhraseScheduler::new(
        ordered_phrases,
        &req.voice,
        fs,
        pre_roll_sec,
        continuous_f0,
        resolved_f0.as_deref(),
        hop_sec,
    );
    scheduler.schedule_due(0, &mut voice)?;

    if pre_roll_samples > 0 {
        let mut discard = vec![0.0f32; pre_roll_samples];
        voice.render(&mut discard);
    }

    let mut tele =
        record_tele.then(|| TelemetryWriter::start(&mut voice, req.sample_rate, pre_roll_sec));
    let mut samples = vec![0.0f32; total_samples];

    let mut pos = 0usize;
    let mut frame_idx = 0usize;
    let mut next_frame = if req.frames.is_some() { 0 } else { usize::MAX };
    let mut next_tele = if tele.is_some() { TELE_HOP } else { usize::MAX };
    let progress_step = (total_samples / 100).max(1);
    let mut next_progress = progress_step;
    on_progress(0, total_samples);

    while pos < total_samples {
        scheduler.schedule_due(pos, &mut voice)?;
        let t_song = pos as f64 / fs;
        scheduler.prune_windows(t_song);

        if pos == next_frame
            && let Some(frames) = &req.frames
        {
            let in_active_phrase = scheduler.is_active_phrase(t_song);
            apply_frame(
                &mut voice,
                frames,
                resolved_f0.as_deref(),
                in_active_phrase,
                frame_idx,
                &req.voice,
            );
            frame_idx += 1;
            next_frame = frame_idx.saturating_mul(hop);
        }

        let end = next_frame
            .min(next_tele)
            .min(scheduler.next_schedule_sample())
            .min(total_samples);
        voice.render(&mut samples[pos..end]);
        pos = end;

        if pos >= next_progress || pos == total_samples {
            on_progress(pos, total_samples);
            next_progress = pos.saturating_add(progress_step);
        }

        if pos == next_tele
            && let Some(writer) = &mut tele
        {
            writer.capture(&mut voice)?;
            next_tele = next_tele.saturating_add(TELE_HOP);
        }
    }

    if voice.score.dropped > 0 {
        return Err(format!(
            "gesture score overflow: dropped {} gestures",
            voice.score.dropped
        ));
    }

    Ok(RenderOutput {
        sample_rate: req.sample_rate,
        samples,
        tele: tele.map(|w| w.into_bytes(req.voice.body)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chimera::phonetics::{Segment, Syllable};
    use std::f64::consts::TAU;
    use std::time::Instant;

    fn syl(
        text: &str,
        onset: &[&str],
        nucleus: &str,
        coda: &[&str],
        word_end: bool,
        phrase_end: bool,
    ) -> Syllable {
        Syllable {
            text: text.to_string(),
            onset: onset.iter().map(|s| Segment::new(s)).collect(),
            nucleus: Segment::new(nucleus),
            coda: coda.iter().map(|s| Segment::new(s)).collect(),
            word_end,
            phrase_end,
            ..Default::default()
        }
    }

    #[test]
    fn renders_english_and_german_with_continuous_f0_and_tele() {
        let duration_sec = 1.8;
        let n_frames = 180usize;
        let f0_hz: Vec<f64> = (0..n_frames)
            .map(|i| {
                let t = i as f64 * 0.01;
                let base = if t < 0.9 { 293.66 } else { 329.63 };
                base * 2.0f64.powf((18.0 * (TAU * 5.5 * t).sin()) / 1200.0)
            })
            .collect();
        let pressure_cmh2o = vec![9.5; n_frames];

        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec,
            voice: VoiceConfig {
                body: BodyMix { female: 0.6, child: 0.0 },
                epilarynx: Some(0.45),
                ..Default::default()
            },
            phrases: vec![
                Phrase {
                    t0_sec: 0.12,
                    vibrato_cents: 0.0,
                    notes: vec![
                        SungNote { midi: 62.0, beats: 0.30, syl: syl("hel-", &["h"], "ɛ", &[], false, false) },
                        SungNote { midi: 64.0, beats: 0.45, syl: syl("-lo", &["l"], "oʊ", &[], true, true) },
                    ],
                },
                Phrase {
                    t0_sec: 0.95,
                    vibrato_cents: 0.0,
                    notes: vec![
                        SungNote { midi: 64.0, beats: 0.35, syl: syl("Glück", &["g", "l"], "ø", &["k"], true, false) },
                        SungNote { midi: 64.0, beats: 0.35, syl: syl("ich", &[], "ɪ", &["ç"], true, true) },
                    ],
                },
            ],
            frames: Some(FrameTracks {
                hop_samples: 480,
                f0_hz: Some(f0_hz),
                pressure_cmh2o: Some(pressure_cmh2o),
                ..Default::default()
            }),
        };

        let t0 = Instant::now();
        let out = render(&req, true).expect("render failed");
        let elapsed = t0.elapsed().as_secs_f64();

        let expected_samples = (duration_sec * 48_000.0) as usize;
        assert_eq!(out.samples.len(), expected_samples);
        assert!(out.samples.iter().all(|x| x.is_finite()));

        let rms = (out.samples.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / out.samples.len() as f64)
            .sqrt();
        assert!(rms > 0.005, "unexpectedly quiet output rms={rms}");

        let tele = out.tele.expect("missing tele");
        assert_eq!(&tele[0..4], b"CHTL");
        let frames = u32::from_le_bytes(tele[16..20].try_into().unwrap()) as usize;
        let frame_len = u32::from_le_bytes(tele[20..24].try_into().unwrap()) as usize;
        assert_eq!(frames, 1 + expected_samples / TELE_HOP);
        assert_eq!(tele.len(), 48 + 4 * frames * frame_len);
        // Phrase 0 starts at t0_sec=0.0 (0.5 s pre-roll), so telemetry clock must still start at 0.0.
        let frame0_clock = f32::from_le_bytes(tele[48 + 10 * 4..48 + 11 * 4].try_into().unwrap());
        assert!(frame0_clock.abs() < 1e-4, "expected frame 0 clock ~0.0, got {frame0_clock}");

        let rtf = duration_sec / elapsed;
        eprintln!(
            "chimera-render smoke test: {duration_sec:.2}s in {elapsed:.3}s ({rtf:.2}x realtime), rms={rms:.4}, tele_bytes={}",
            tele.len()
        );
    }

    #[test]
    fn rejects_out_of_bounds_render_requests() {
        let mut req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: MAX_DURATION_SEC + 1.0,
            voice: VoiceConfig::default(),
            phrases: Vec::new(),
            frames: None,
        };
        assert!(render(&req, false).is_err());

        req.duration_sec = 1.0;
        req.sample_rate = MAX_SAMPLE_RATE + 1;
        assert!(render(&req, false).is_err());

        req.sample_rate = MIN_SAMPLE_RATE - 1;
        assert!(render(&req, false).is_err());
    }

    #[test]
    fn reports_monotonic_progress() {
        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: 0.25,
            voice: VoiceConfig::default(),
            phrases: vec![Phrase {
                t0_sec: 0.05,
                vibrato_cents: 0.0,
                notes: vec![SungNote {
                    midi: 60.0,
                    beats: 0.15,
                    syl: syl("la", &["l"], "ɑ", &[], true, true),
                }],
            }],
            frames: None,
        };
        let mut updates = Vec::new();
        let out = render_with_progress(&req, false, |done, total| {
            updates.push((done, total));
        })
        .expect("render_with_progress failed");

        assert!(!updates.is_empty());
        assert_eq!(updates.first().copied(), Some((0, out.samples.len())));
        assert_eq!(
            updates.last().copied(),
            Some((out.samples.len(), out.samples.len()))
        );
        assert!(updates.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 == w[1].1));
    }

    #[test]
    fn initializes_pitch_without_110hz_startup_swoop() {
        let mut f0_hz = vec![0.0; 90];
        for x in &mut f0_hz[45..] {
            *x = 440.0;
        }
        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: 0.9,
            voice: VoiceConfig {
                body: BodyMix { female: 1.0, child: 0.0 },
                ..Default::default()
            },
            phrases: vec![Phrase {
                t0_sec: 0.45,
                vibrato_cents: 0.0,
                notes: vec![SungNote {
                    midi: 69.0,
                    beats: 0.35,
                    syl: syl("la", &["l"], "ɑ", &[], true, true),
                }],
            }],
            frames: Some(FrameTracks {
                hop_samples: 480,
                f0_hz: Some(f0_hz),
                pressure_cmh2o: Some(vec![8.5; 90]),
                ..Default::default()
            }),
        };
        let out = render(&req, true).expect("render failed");
        let tele = out.tele.expect("missing tele");
        let frame_len = u32::from_le_bytes(tele[20..24].try_into().unwrap()) as usize;
        let read_tele_f0 = |frame: usize| -> f32 {
            let offset = 48 + (frame * frame_len + 3) * 4;
            f32::from_le_bytes(tele[offset..offset + 4].try_into().unwrap())
        };
        assert!(read_tele_f0(0) > 400.0, "expected initial f0 > 400 Hz, got {}", read_tele_f0(0));
        let onset_frame = (0.45 * 48_000.0) as usize / TELE_HOP;
        assert!(
            read_tele_f0(onset_frame) > 400.0,
            "expected onset f0 > 400 Hz, got {}",
            read_tele_f0(onset_frame)
        );
    }

    #[test]
    fn preserves_phrase_initial_consonant_airflow_when_pressure_drops() {
        let mut pressure = vec![0.0; 100];
        for p in &mut pressure[45..] {
            *p = 8.5;
        }
        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: 1.0,
            voice: VoiceConfig::default(),
            phrases: vec![Phrase {
                t0_sec: 0.45,
                vibrato_cents: 0.0,
                notes: vec![SungNote {
                    midi: 57.0,
                    beats: 0.45,
                    syl: syl("stɑ", &["s", "t"], "ɑ", &[], true, true),
                }],
            }],
            frames: Some(FrameTracks {
                hop_samples: 480,
                f0_hz: Some(vec![220.0; 100]),
                pressure_cmh2o: Some(pressure),
                ..Default::default()
            }),
        };
        let out = render(&req, false).expect("render failed");
        let pre_onset = &out.samples[14_400..21_120];
        let pre_rms = (pre_onset.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / pre_onset.len() as f64)
            .sqrt();
        assert!(
            pre_rms > 0.002,
            "expected audible pre-vowel consonant energy, got rms={pre_rms}"
        );
    }

    #[test]
    fn lazy_scheduling_renders_phrases_past_lookahead_window() {
        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: 3.2,
            voice: VoiceConfig::default(),
            phrases: vec![
                Phrase {
                    t0_sec: 0.2,
                    vibrato_cents: 0.0,
                    notes: vec![SungNote {
                        midi: 60.0,
                        beats: 0.4,
                        syl: syl("la", &["l"], "ɑ", &[], true, true),
                    }],
                },
                Phrase {
                    t0_sec: 2.5,
                    vibrato_cents: 0.0,
                    notes: vec![SungNote {
                        midi: 64.0,
                        beats: 0.4,
                        syl: syl("la", &["l"], "ɑ", &[], true, true),
                    }],
                },
            ],
            frames: None,
        };
        let out = render(&req, false).expect("multi-window render failed");
        for (start, end) in [(7_200usize, 26_400usize), (117_600usize, 139_200usize)] {
            let slice = &out.samples[start..end];
            let rms = (slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
                / slice.len() as f64)
                .sqrt();
            assert!(rms > 0.005, "expected audible phrase in [{start}..{end}], rms={rms}");
        }
    }
}

//! Renderer bridging `RenderRequest` JSON to the `chimera` voice engine.

use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix, N_ARTIC};
use chimera::control::score::ControlKey;
use chimera::phonetics::sing::{SongOptions, SungNote, plan_song};
use chimera::voice::human_voice::{
    HumanVoice, SCOPE_POINTS, SourcePatch, VoiceTelemetry, oversample_for,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub const MIN_SAMPLE_RATE: u32 = 8_000;
pub const MAX_SAMPLE_RATE: u32 = 192_000;
pub const MAX_DURATION_SEC: f64 = 3_600.0;
pub const DEFAULT_FRAME_HOP: usize = 480;
pub const TELE_HOP: usize = 768;
pub const TELE_SCOPE: usize = 32;
pub const TELE_VERSION: u32 = 1;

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
            f0_glide: 0.003,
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

/// Records `CHTL` v1 vocal-tract telemetry snapshots at a fixed sample hop.
struct TelemetryWriter {
    sample_rate: u32,
    snapshot: VoiceTelemetry,
    samples_f32: Vec<f32>,
    frame_count: u32,
    n_ph: usize,
    n_or: usize,
}

impl TelemetryWriter {
    fn start(voice: &mut HumanVoice, sample_rate: u32) -> Self {
        let mut writer = Self {
            sample_rate,
            snapshot: VoiceTelemetry::default(),
            samples_f32: Vec::new(),
            frame_count: 0,
            n_ph: 0,
            n_or: 0,
        };
        voice.telemetry(&mut writer.snapshot);
        writer.n_ph = writer.snapshot.ph_areas.len();
        writer.n_or = writer.snapshot.or_areas.len();
        writer.append_snapshot();
        writer
    }

    fn floats_per_frame(&self) -> usize {
        11 + N_ARTIC + 3 * (self.n_ph + self.n_or) + 2 * TELE_SCOPE
    }

    fn capture(&mut self, voice: &mut HumanVoice) -> Result<(), String> {
        voice.telemetry(&mut self.snapshot);
        if self.snapshot.ph_areas.len() != self.n_ph || self.snapshot.or_areas.len() != self.n_or {
            return Err("airway tract section count changed mid-render".into());
        }
        self.append_snapshot();
        Ok(())
    }

    fn append_snapshot(&mut self) {
        let s = &self.snapshot;
        let scalars = [
            s.ph_len,
            s.or_len,
            s.velum_port,
            s.f0,
            s.voicing,
            s.p_lung,
            s.out_rms,
            s.noise_level,
            s.noise_node as f64,
            s.gate,
            s.clock,
        ];
        self.samples_f32.extend(scalars.into_iter().map(|v| v as f32));
        for slice in [&s.artic, &s.ph_areas, &s.or_areas, &s.pressure_rms, &s.flow] {
            self.samples_f32.extend_from_slice(slice);
        }
        let stride = SCOPE_POINTS / TELE_SCOPE;
        for scope in [&s.glottal_area, &s.glottal_flow] {
            self.samples_f32
                .extend((0..TELE_SCOPE).map(|i| scope[i * stride]));
        }
        self.frame_count += 1;
        debug_assert_eq!(
            self.samples_f32.len(),
            self.frame_count as usize * self.floats_per_frame()
        );
    }

    fn into_bytes(self, body: BodyMix) -> Vec<u8> {
        const HEADER_BYTES: usize = 48;
        let mut out = Vec::with_capacity(HEADER_BYTES + self.samples_f32.len() * 4);
        out.extend_from_slice(b"CHTL");
        let header_u32 = [
            TELE_VERSION,
            self.sample_rate,
            TELE_HOP as u32,
            self.frame_count,
            self.floats_per_frame() as u32,
            N_ARTIC as u32,
            self.n_ph as u32,
            self.n_or as u32,
            TELE_SCOPE as u32,
        ];
        for word in header_u32 {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&(body.female as f32).to_le_bytes());
        out.extend_from_slice(&(body.child as f32).to_le_bytes());
        for val in self.samples_f32 {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }
}

fn frame_val(track: &Option<Vec<f64>>, idx: usize) -> Option<f64> {
    track
        .as_deref()
        .and_then(|v| v.get(idx).copied())
        .filter(|x| x.is_finite())
}

fn apply_frame(voice: &mut HumanVoice, frames: &FrameTracks, idx: usize, cfg: &VoiceConfig) {
    let f0 = frame_val(&frames.f0_hz, idx).filter(|&x| x > 0.0);
    let pressure = frame_val(&frames.pressure_cmh2o, idx).filter(|&x| x >= 0.0);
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

    let fs = req.sample_rate as f64;
    let total_samples = (req.duration_sec * fs).round() as usize;
    let needs_preroll = req.phrases.iter().any(|p| p.t0_sec < 0.4);
    let pre_roll_sec = if needs_preroll { 0.5 } else { 0.0 };
    let pre_roll_samples = (pre_roll_sec * fs).round() as usize;

    let mut voice = HumanVoice::new(fs, req.voice.body.body(), oversample_for(fs));
    if let Some(epilarynx) = req.voice.epilarynx {
        voice.set_articulation(
            &ArticPatch::default().with(ArticKey::Epilarynx, epilarynx),
            None,
        );
    }

    let continuous_f0 = req.frames.as_ref().is_some_and(|f| f.f0_hz.is_some());

    voice.set_source(&SourcePatch {
        pressure: Some(req.voice.pressure),
        tension: Some(req.voice.tension),
        brightness: Some(req.voice.brightness),
        breathiness: Some(req.voice.breathiness),
        roughness: Some(req.voice.roughness),
        fry: Some(req.voice.fry),
        vibrato_rate: Some(req.voice.vibrato_rate),
        glide: Some(if continuous_f0 { req.voice.f0_glide } else { 0.03 }),
        vibrato_depth: if continuous_f0 { Some(0.0) } else { None },
        ..Default::default()
    });

    let mut gestures = Vec::new();
    for phrase in &req.phrases {
        if phrase.notes.is_empty() {
            continue;
        }
        let plan = plan_song(
            &phrase.notes,
            &SongOptions {
                body: req.voice.body,
                bpm: 60.0,
                t0: phrase.t0_sec + pre_roll_sec,
                vibrato: if continuous_f0 { 0.0 } else { phrase.vibrato_cents },
            },
        );
        for mut g in plan.gestures {
            if continuous_f0 {
                // `ControlKey::F0` gestures force a 30 ms glide low-pass inside HumanVoice;
                // strip them so frame-rate `set_source` tracks natural vibrato/glides cleanly.
                g.targets.remove(ControlKey::F0);
                g.targets.remove(ControlKey::VIBRATO);
                if g.targets.is_empty() {
                    continue;
                }
            }
            gestures.push(g);
        }
    }
    voice.schedule(&gestures);

    if pre_roll_samples > 0 {
        let mut discard = vec![0.0f32; pre_roll_samples];
        voice.render(&mut discard);
    }

    let mut tele = record_tele.then(|| TelemetryWriter::start(&mut voice, req.sample_rate));
    let mut samples = vec![0.0f32; total_samples];

    let hop = req.frames.as_ref().map_or(usize::MAX, |f| f.hop_samples);
    let mut pos = 0usize;
    let mut frame_idx = 0usize;
    let mut next_frame = if req.frames.is_some() { 0 } else { usize::MAX };
    let mut next_tele = if tele.is_some() { TELE_HOP } else { usize::MAX };
    let progress_step = (total_samples / 100).max(1);
    let mut next_progress = progress_step;
    on_progress(0, total_samples);

    while pos < total_samples {
        if pos == next_frame
            && let Some(frames) = &req.frames
        {
            apply_frame(&mut voice, frames, frame_idx, &req.voice);
            frame_idx += 1;
            next_frame = frame_idx.saturating_mul(hop);
        }

        let end = next_frame.min(next_tele).min(total_samples);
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

    Ok(RenderOutput {
        sample_rate: req.sample_rate,
        samples,
        tele: tele.map(|w| w.into_bytes(req.voice.body)),
    })
}

/// Encode mono samples as a RIFF WAV byte buffer (16-bit PCM or 32-bit IEEE float).
pub fn encode_wav(samples: &[f32], sample_rate: u32, float_pcm: bool) -> Result<Vec<u8>, String> {
    let (format_tag, bytes_per_sample): (u16, u32) = if float_pcm { (3, 4) } else { (1, 2) };
    let sample_count =
        u32::try_from(samples.len()).map_err(|_| "WAV sample count exceeds 4 GiB RIFF limit")?;
    let data_bytes = sample_count
        .checked_mul(bytes_per_sample)
        .ok_or("WAV data size exceeds 4 GiB RIFF limit")?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or("WAV total size exceeds 4 GiB RIFF limit")?;
    let byte_rate = sample_rate
        .checked_mul(bytes_per_sample)
        .ok_or("sample rate overflows WAV byte rate")?;

    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&format_tag.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&(bytes_per_sample as u16).to_le_bytes());
    wav.extend_from_slice(&((bytes_per_sample * 8) as u16).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for &sample in samples {
        if float_pcm {
            let clean = if sample.is_finite() { sample } else { 0.0 };
            wav.extend_from_slice(&clean.to_le_bytes());
        } else {
            let clamped = if sample.is_finite() {
                (sample as f64).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let pcm = (clamped * 32767.0).round() as i16;
            wav.extend_from_slice(&pcm.to_le_bytes());
        }
    }

    Ok(wav)
}

/// Write a mono WAV file (16-bit PCM or 32-bit IEEE float).
pub fn write_wav(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    float_pcm: bool,
) -> std::io::Result<()> {
    let bytes = encode_wav(samples, sample_rate, float_pcm)
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, bytes)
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
    fn encodes_valid_wav_headers() {
        let samples = [0.0f32, 0.5, -0.5, f32::NAN];
        let pcm16 = encode_wav(&samples, 48_000, false).expect("encode_wav pcm16 failed");
        assert_eq!(&pcm16[0..4], b"RIFF");
        assert_eq!(&pcm16[8..12], b"WAVE");
        assert_eq!(pcm16.len(), 44 + samples.len() * 2);

        let f32_wav = encode_wav(&samples, 48_000, true).expect("encode_wav float failed");
        assert_eq!(&f32_wav[0..4], b"RIFF");
        assert_eq!(&f32_wav[8..12], b"WAVE");
        assert_eq!(f32_wav.len(), 44 + samples.len() * 4);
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
}

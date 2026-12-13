//! `CHTL` v1 vocal-tract telemetry snapshot writer.

use chimera::anatomy::human::{BodyMix, N_ARTIC};
use chimera::voice::human_voice::{HumanVoice, SCOPE_POINTS, VoiceTelemetry};

use crate::{TELE_HOP, TELE_SCOPE, TELE_VERSION};

/// Records `CHTL` v1 vocal-tract telemetry snapshots at a fixed sample hop.
pub(crate) struct TelemetryWriter {
    sample_rate: u32,
    clock_offset_sec: f64,
    snapshot: VoiceTelemetry,
    samples_f32: Vec<f32>,
    frame_count: u32,
    n_ph: usize,
    n_or: usize,
}

impl TelemetryWriter {
    pub(crate) fn start(voice: &mut HumanVoice, sample_rate: u32, clock_offset_sec: f64) -> Self {
        let mut writer = Self {
            sample_rate,
            clock_offset_sec,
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

    pub(crate) fn capture(&mut self, voice: &mut HumanVoice) -> Result<(), String> {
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
            (s.clock - self.clock_offset_sec).max(0.0),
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

    pub(crate) fn into_bytes(self, body: BodyMix) -> Vec<u8> {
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

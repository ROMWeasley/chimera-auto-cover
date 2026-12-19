//! `CHTL` v1 vocal-tract telemetry snapshot writer and validated reader.
//!
//! Wire format (little-endian):
//! - 48-byte header: `b"CHTL"`, version, sample_rate, tele_hop, frame_count,
//!   floats_per_frame, n_artic, n_ph, n_or, tele_scope, body_female (f32), body_child (f32).
//! - Per frame (`floats_per_frame` f32 values): 11 scalars (`ph_len`, `or_len`,
//!   `velum_port`, `f0`, `voicing`, `p_lung`, `out_rms`, `noise_level`, `noise_node`,
//!   `gate`, `clock`), `artic[n_artic]`, `ph_areas[n_ph]`, `or_areas[n_or]`,
//!   `pressure_rms[n_ph+n_or]`, `flow[n_ph+n_or]`, `glottal_area[tele_scope]`,
//!   `glottal_flow[tele_scope]`.

use chimera::anatomy::human::{BodyMix, N_ARTIC};
use chimera::voice::human_voice::{HumanVoice, SCOPE_POINTS, VoiceTelemetry};

use crate::{TELE_HOP, TELE_SCOPE, TELE_VERSION};

pub const CHTL_HEADER_BYTES: usize = 48;
pub const MAX_TELE_BYTES: usize = 64 * 1024 * 1024;
pub const TELE_SCALAR_COUNT: usize = 11;

/// Parsed and bounds-checked `CHTL` v1 file header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TeleHeader {
    pub version: u32,
    pub sample_rate: u32,
    pub tele_hop: u32,
    pub frame_count: usize,
    pub floats_per_frame: usize,
    pub n_artic: usize,
    pub n_ph: usize,
    pub n_or: usize,
    pub tele_scope: usize,
    pub body_female: f64,
    pub body_child: f64,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// Validate and parse a `CHTL` v1 telemetry header and exact payload byte length.
pub fn parse_tele_header(bytes: &[u8]) -> Result<TeleHeader, String> {
    if bytes.len() < CHTL_HEADER_BYTES {
        return Err(format!("telemetry too short: {} bytes (expected >= {CHTL_HEADER_BYTES})", bytes.len()));
    }
    if bytes.len() > MAX_TELE_BYTES {
        return Err(format!("telemetry exceeds max size of {MAX_TELE_BYTES} bytes: {}", bytes.len()));
    }
    if &bytes[0..4] != b"CHTL" {
        return Err("invalid telemetry magic header (expected CHTL)".into());
    }
    let version = read_u32_le(bytes, 4);
    if version != TELE_VERSION {
        return Err(format!("unsupported telemetry version {version} (expected {TELE_VERSION})"));
    }
    let sample_rate = read_u32_le(bytes, 8);
    let tele_hop = read_u32_le(bytes, 12);
    let frame_count = read_u32_le(bytes, 16) as usize;
    let floats_per_frame = read_u32_le(bytes, 20) as usize;
    let n_artic = read_u32_le(bytes, 24) as usize;
    let n_ph = read_u32_le(bytes, 28) as usize;
    let n_or = read_u32_le(bytes, 32) as usize;
    let tele_scope = read_u32_le(bytes, 36) as usize;
    let body_female = read_f32_le(bytes, 40) as f64;
    let body_child = read_f32_le(bytes, 44) as f64;

    if sample_rate == 0 || tele_hop == 0 {
        return Err("telemetry sample_rate and tele_hop must be > 0".into());
    }
    if n_artic != N_ARTIC {
        return Err(format!("telemetry n_artic mismatch: got {n_artic}, expected {N_ARTIC}"));
    }
    if n_ph == 0 || n_or == 0 || tele_scope == 0 {
        return Err("telemetry n_ph, n_or, and tele_scope must be > 0".into());
    }
    if !body_female.is_finite() || !body_child.is_finite() {
        return Err("telemetry body mix values must be finite".into());
    }

    // Checked arithmetic prevents integer overflow and out-of-bounds reads on corrupt files.
    let n_total = n_ph.checked_add(n_or).ok_or("telemetry tract section count overflow")?;
    let expected_floats = TELE_SCALAR_COUNT
        .checked_add(n_artic)
        .and_then(|v| v.checked_add(n_total.checked_mul(3)?))
        .and_then(|v| v.checked_add(tele_scope.checked_mul(2)?))
        .ok_or("telemetry frame layout overflow")?;
    if floats_per_frame != expected_floats {
        return Err(format!(
            "telemetry floats_per_frame mismatch: got {floats_per_frame}, expected {expected_floats}"
        ));
    }

    let expected_len = frame_count
        .checked_mul(floats_per_frame)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| CHTL_HEADER_BYTES.checked_add(v))
        .ok_or("telemetry total size overflow")?;
    if bytes.len() != expected_len {
        return Err(format!("telemetry size mismatch: got {} bytes, expected {expected_len}", bytes.len()));
    }

    Ok(TeleHeader {
        version,
        sample_rate,
        tele_hop,
        frame_count,
        floats_per_frame,
        n_artic,
        n_ph,
        n_or,
        tele_scope,
        body_female,
        body_child,
    })
}

/// Read one frame float as `f64`, sanitizing NaN/Inf to `0.0` before geometry or JSON use.
pub(crate) fn frame_float(bytes: &[u8], hdr: &TeleHeader, frame_idx: usize, float_idx: usize) -> f64 {
    let offset = CHTL_HEADER_BYTES + (frame_idx * hdr.floats_per_frame + float_idx) * 4;
    let val = read_f32_le(bytes, offset) as f64;
    if val.is_finite() { val } else { 0.0 }
}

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
        TELE_SCALAR_COUNT + N_ARTIC + 3 * (self.n_ph + self.n_or) + 2 * TELE_SCOPE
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
        let mut out = Vec::with_capacity(CHTL_HEADER_BYTES + self.samples_f32.len() * 4);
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

//! Exports frame-synced `HumanVocalTract` geometry from `CHTL` v1 telemetry.
//!
//! Coordinates use Chimera's midsagittal head frame in centimeters (`+x` forward,
//! `+y` up, neutral glottis at `(0, 0)`). All geometry is computed directly by
//! upstream `chimera::anatomy::human::HumanVocalTract::compute`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use chimera::anatomy::geom::Vec2;
use chimera::anatomy::human::{
    ArticKey, BodyMix, HumanArtic, HumanFrame, HumanVocalTract, N_ARTIC, NEUTRAL,
};
use serde::Serialize;

use crate::telemetry::{
    MAX_TELE_BYTES, TELE_SCALAR_COUNT, TeleHeader, frame_float, parse_tele_header,
};

pub const DEFAULT_EXPORT_FPS: f64 = 30.0;
pub const MIN_EXPORT_FPS: f64 = 1.0;
pub const MAX_EXPORT_FRAMES: usize = 2_400;

// 0.01 cm resolution is sub-pixel in 2D/3D head viewers while trimming JSON size.
const CM_SCALE: f64 = 100.0;
const ARTIC_SCALE: f64 = 1_000.0;
const AREA_SCALE: f64 = 1_000.0;
const ACOUSTIC_SCALE: f64 = 10_000.0;
const TIME_SCALE: f64 = 10_000.0;
const TIME_EPS_SEC: f64 = 1e-6;
// Avoid spurious rejections when callers request `62.5 Hz` or rounded integer rates.
const FPS_TOLERANCE_HZ: f64 = 0.5;

#[derive(Clone, Copy, Debug)]
pub struct AnatomyExportOptions {
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub fps: Option<f64>,
    pub max_frames: usize,
    pub meta_only: bool,
    pub include_grid: bool,
    pub include_scope: bool,
    /// Optional static override; `None` preserves animated `artic[13]` from `.tele`.
    pub epilarynx_override: Option<f64>,
}

impl Default for AnatomyExportOptions {
    fn default() -> Self {
        Self {
            start_sec: None,
            end_sec: None,
            fps: None,
            max_frames: MAX_EXPORT_FRAMES,
            meta_only: false,
            include_grid: true,
            include_scope: true,
            epilarynx_override: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AnatomyExport {
    pub version: u32,
    pub body: AnatomyBodyMeta,
    pub airway: AnatomyAirwayMeta,
    pub static_geometry: StaticGeometry,
    pub frames: Vec<AnatomyFrame>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnatomyBodyMeta {
    pub female: f64,
    pub child: f64,
    pub scale: f64,
    pub pharynx: f64,
    pub tongue_radius: f64,
    pub lip_width: f64,
    pub fold_length: f64,
    pub open_phase: f64,
    pub epilarynx_override: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnatomyAirwayMeta {
    pub sample_rate: u32,
    pub tele_hop: u32,
    pub source_fps: f64,
    pub export_fps: f64,
    pub total_source_frames: usize,
    pub duration_sec: f64,
    pub window_start_sec: f64,
    pub window_end_sec: f64,
    pub returned_frames: usize,
    pub truncated: bool,
    pub has_more: bool,
    pub n_ph: usize,
    pub n_or: usize,
    pub n_total: usize,
    pub tele_scope: usize,
    pub artic_names: [&'static str; N_ARTIC],
    pub regions: [&'static str; 4],
    pub branches: AirwayBranchesMeta,
}

#[derive(Clone, Debug, Serialize)]
pub struct AirwayBranchesMeta {
    pub pharynx: BranchRangeMeta,
    pub oral: BranchRangeMeta,
    pub nasal: NasalBranchMeta,
}

#[derive(Clone, Debug, Serialize)]
pub struct BranchRangeMeta {
    pub start: usize,
    pub count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct NasalBranchMeta {
    pub port_field: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct StaticGeometry {
    pub palate: Vec<f32>,
    pub nasal_cavity: Vec<f32>,
    pub upper_teeth: Vec<f32>,
    /// `[min_x, min_y, max_x, max_y]` in cm covering static landmarks and rendered frames.
    pub bounds_cm: [f32; 4],
}

#[derive(Clone, Debug, Serialize)]
pub struct AnatomyFrame {
    pub t: f32,
    pub f0_hz: f32,
    pub voicing: f32,
    pub p_lung_cmh2o: f32,
    pub out_rms: f32,
    pub noise_level: f32,
    pub noise_node: i32,
    pub gate: f32,
    pub ph_len_cm: f32,
    pub or_len_cm: f32,
    pub velum_port_cm2: f32,
    pub length_cm: f32,
    pub lip_area_cm2: f32,
    pub split_index: i32,
    pub glottis: [f32; 2],
    pub tongue_center: [f32; 2],
    pub tongue_radius: f32,
    pub tip: [f32; 2],
    pub artic: Vec<f32>,
    pub outer: Vec<f32>,
    pub inner: Vec<f32>,
    pub tongue: Vec<f32>,
    pub velum: Vec<f32>,
    pub upper_lip: Vec<f32>,
    pub lower_lip: Vec<f32>,
    pub lower_teeth: Vec<f32>,
    pub jaw_bone: Vec<f32>,
    pub epiglottis: Vec<f32>,
    pub ph_areas: Vec<f32>,
    pub or_areas: Vec<f32>,
    pub pressure_rms: Vec<f32>,
    pub flow: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_mid: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_d: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_area: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_s: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_region: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glottal_area: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glottal_flow: Option<Vec<f32>>,
}

struct Bounds {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    initialized: bool,
}

impl Bounds {
    fn new() -> Self {
        Self { min_x: 0.0, min_y: 0.0, max_x: 0.0, max_y: 0.0, initialized: false }
    }

    fn include_points(&mut self, pts: &[Vec2]) {
        for p in pts.iter().filter(|p| p.x.is_finite() && p.y.is_finite()) {
            if !self.initialized {
                (self.min_x, self.max_x, self.min_y, self.max_y) = (p.x, p.x, p.y, p.y);
                self.initialized = true;
            } else {
                self.min_x = self.min_x.min(p.x);
                self.max_x = self.max_x.max(p.x);
                self.min_y = self.min_y.min(p.y);
                self.max_y = self.max_y.max(p.y);
            }
        }
    }

    fn to_array(&self) -> [f32; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y].map(|v| round_f32(v, CM_SCALE))
    }
}

/// Round to a fixed decimal grid, clamping non-finite floats and `-0.0` to `0.0` for clean JSON.
fn round_f64(value: f64, scale: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let rounded = (value * scale).round() / scale;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn round_f32(value: f64, scale: f64) -> f32 {
    round_f64(value, scale) as f32
}

fn flatten_points(pts: &[Vec2]) -> Vec<f32> {
    let mut out = Vec::with_capacity(pts.len() * 2);
    for p in pts {
        out.push(round_f32(p.x, CM_SCALE));
        out.push(round_f32(p.y, CM_SCALE));
    }
    out
}

fn point_pair(p: Vec2) -> [f32; 2] {
    [round_f32(p.x, CM_SCALE), round_f32(p.y, CM_SCALE)]
}

fn read_rounded_slice(
    bytes: &[u8],
    hdr: &TeleHeader,
    frame_idx: usize,
    start_float: usize,
    count: usize,
    scale: f64,
) -> Vec<f32> {
    (0..count)
        .map(|i| round_f32(frame_float(bytes, hdr, frame_idx, start_float + i), scale))
        .collect()
}

fn validate_options(opts: &AnatomyExportOptions, source_fps: f64) -> Result<f64, String> {
    if opts.max_frames == 0 || opts.max_frames > MAX_EXPORT_FRAMES {
        return Err(format!("max_frames must be within 1..={MAX_EXPORT_FRAMES}, got {}", opts.max_frames));
    }
    for (name, val) in [("start_sec", opts.start_sec), ("end_sec", opts.end_sec)] {
        if let Some(v) = val
            && (!v.is_finite() || v < 0.0)
        {
            return Err(format!("{name} must be finite and >= 0, got {v}"));
        }
    }
    if let (Some(start), Some(end)) = (opts.start_sec, opts.end_sec)
        && end < start
    {
        return Err(format!("end_sec ({end}) must be >= start_sec ({start})"));
    }
    if let Some(epi) = opts.epilarynx_override
        && (!epi.is_finite() || !(0.0..=1.0).contains(&epi))
    {
        return Err(format!("epilarynx_override must be finite in [0, 1], got {epi}"));
    }
    let req_fps = opts.fps.unwrap_or(DEFAULT_EXPORT_FPS);
    if !req_fps.is_finite() || req_fps < MIN_EXPORT_FPS || req_fps > source_fps + FPS_TOLERANCE_HZ {
        return Err(format!("fps must be within [{MIN_EXPORT_FPS}, {:.2}], got {req_fps}", source_fps + FPS_TOLERANCE_HZ));
    }
    Ok(req_fps.min(source_fps))
}

fn build_anatomy_frame(
    bytes: &[u8],
    hdr: &TeleHeader,
    frame_idx: usize,
    tract: &mut HumanVocalTract,
    scratch: &mut HumanFrame,
    bounds: &mut Bounds,
    opts: &AnatomyExportOptions,
) -> AnatomyFrame {
    let n_total = hdr.n_ph + hdr.n_or;
    let s = |i| frame_float(bytes, hdr, frame_idx, i);

    let mut artic_f64 = [0.0f64; N_ARTIC];
    let mut artic_out = Vec::with_capacity(N_ARTIC);
    for (i, slot) in artic_f64.iter_mut().enumerate() {
        let val = s(TELE_SCALAR_COUNT + i);
        *slot = val;
        artic_out.push(round_f32(val, ARTIC_SCALE));
    }
    if let Some(epi) = opts.epilarynx_override {
        artic_f64[ArticKey::Epilarynx.index()] = epi;
        artic_out[ArticKey::Epilarynx.index()] = round_f32(epi, ARTIC_SCALE);
    }

    // Reuse `scratch` buffers so `tract.compute` avoids reallocating every frame.
    tract.compute(&HumanArtic::from_array(&artic_f64), scratch);
    for poly in [&scratch.outer, &scratch.inner, &scratch.jaw_bone, &scratch.upper_lip, &scratch.lower_lip] {
        bounds.include_points(poly);
    }

    let off_ph = TELE_SCALAR_COUNT + N_ARTIC;
    let off_or = off_ph + hdr.n_ph;
    let off_p = off_or + hdr.n_or;
    let off_f = off_p + n_total;
    let off_ga = off_f + n_total;
    let off_gf = off_ga + hdr.tele_scope;

    let (grid_mid, grid_d, grid_area, grid_s, grid_region) = if opts.include_grid {
        let n = scratch.grid.len();
        let (mut mid, mut d, mut area, mut gs, mut reg) = (
            Vec::with_capacity(n * 2),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for g in &scratch.grid {
            mid.extend([round_f32(g.mid.x, CM_SCALE), round_f32(g.mid.y, CM_SCALE)]);
            d.push(round_f32(g.d, AREA_SCALE));
            area.push(round_f32(g.area, AREA_SCALE));
            gs.push(round_f32(g.s, CM_SCALE));
            reg.push(g.region);
        }
        (Some(mid), Some(d), Some(area), Some(gs), Some(reg))
    } else {
        (None, None, None, None, None)
    };

    let (glottal_area, glottal_flow) = if opts.include_scope {
        (
            Some(read_rounded_slice(bytes, hdr, frame_idx, off_ga, hdr.tele_scope, ACOUSTIC_SCALE)),
            Some(read_rounded_slice(bytes, hdr, frame_idx, off_gf, hdr.tele_scope, ACOUSTIC_SCALE)),
        )
    } else {
        (None, None)
    };

    AnatomyFrame {
        t: round_f32(s(10), TIME_SCALE),
        f0_hz: round_f32(s(3), CM_SCALE),
        voicing: round_f32(s(4), AREA_SCALE),
        p_lung_cmh2o: round_f32(s(5), AREA_SCALE),
        out_rms: round_f32(s(6), ACOUSTIC_SCALE),
        noise_level: round_f32(s(7), ACOUSTIC_SCALE),
        noise_node: s(8).round() as i32,
        gate: round_f32(s(9), AREA_SCALE),
        ph_len_cm: round_f32(s(0), AREA_SCALE),
        or_len_cm: round_f32(s(1), AREA_SCALE),
        velum_port_cm2: round_f32(s(2), AREA_SCALE),
        length_cm: round_f32(scratch.length, AREA_SCALE),
        lip_area_cm2: round_f32(scratch.lip_area, AREA_SCALE),
        split_index: scratch.split_index,
        glottis: point_pair(scratch.glottis),
        tongue_center: point_pair(scratch.tongue_center),
        tongue_radius: round_f32(scratch.tongue_radius, AREA_SCALE),
        tip: point_pair(scratch.tip),
        artic: artic_out,
        outer: flatten_points(&scratch.outer),
        inner: flatten_points(&scratch.inner),
        tongue: flatten_points(&scratch.tongue),
        velum: flatten_points(&scratch.velum),
        upper_lip: flatten_points(&scratch.upper_lip),
        lower_lip: flatten_points(&scratch.lower_lip),
        lower_teeth: flatten_points(&scratch.lower_teeth),
        jaw_bone: flatten_points(&scratch.jaw_bone),
        epiglottis: flatten_points(&scratch.epiglottis),
        ph_areas: read_rounded_slice(bytes, hdr, frame_idx, off_ph, hdr.n_ph, AREA_SCALE),
        or_areas: read_rounded_slice(bytes, hdr, frame_idx, off_or, hdr.n_or, AREA_SCALE),
        pressure_rms: read_rounded_slice(bytes, hdr, frame_idx, off_p, n_total, ACOUSTIC_SCALE),
        flow: read_rounded_slice(bytes, hdr, frame_idx, off_f, n_total, ACOUSTIC_SCALE),
        grid_mid,
        grid_d,
        grid_area,
        grid_s,
        grid_region,
        glottal_area,
        glottal_flow,
    }
}

/// Convert `CHTL` v1 telemetry bytes into `HumanVocalTract` anatomy frames.
pub fn export_anatomy(bytes: &[u8], opts: &AnatomyExportOptions) -> Result<AnatomyExport, String> {
    let hdr = parse_tele_header(bytes)?;
    let source_fps = hdr.sample_rate as f64 / hdr.tele_hop as f64;
    let export_fps = validate_options(opts, source_fps)?;

    let body = BodyMix::new(hdr.body_female, hdr.body_child).body();
    let mut tract = HumanVocalTract::new(body);
    let mut scratch = HumanFrame::with_capacity();
    let mut neutral = NEUTRAL;
    if let Some(epi) = opts.epilarynx_override {
        neutral.epilarynx = epi;
    }
    tract.compute(&neutral, &mut scratch);

    let palate = flatten_points(tract.palate());
    let nasal_cavity = flatten_points(&scratch.nasal_cavity);
    let upper_teeth = flatten_points(&scratch.upper_teeth);
    // Include neutral dynamic polylines so `meta_only` responses still frame the full head.
    let mut bounds = Bounds::new();
    for poly in [
        tract.palate(),
        &scratch.nasal_cavity,
        &scratch.upper_teeth,
        &scratch.outer,
        &scratch.inner,
        &scratch.jaw_bone,
        &scratch.upper_lip,
        &scratch.lower_lip,
    ] {
        bounds.include_points(poly);
    }

    let duration_sec = if hdr.frame_count > 0 {
        let last_clock = frame_float(bytes, &hdr, hdr.frame_count - 1, 10);
        if last_clock > 0.0 { last_clock } else { hdr.frame_count.saturating_sub(1) as f64 / source_fps }
    } else {
        0.0
    };

    let req_start = opts.start_sec.unwrap_or(0.0);
    let req_end = opts.end_sec.unwrap_or(duration_sec);
    let (mut frames, mut truncated, mut has_more) = (Vec::new(), false, false);
    let (mut win_start, mut win_end) = (req_start, req_start);

    if opts.meta_only && hdr.frame_count > 0 {
        has_more = true;
        win_start = 0.0;
        win_end = duration_sec;
    } else if hdr.frame_count > 0 {
        // Filter by recorded frame `clock` so windows stay aligned with pre-rolled audio.
        let start_idx = (0..hdr.frame_count).find(|&i| frame_float(bytes, &hdr, i, 10) >= req_start - TIME_EPS_SEC);
        let end_idx = (0..hdr.frame_count).rev().find(|&i| frame_float(bytes, &hdr, i, 10) <= req_end + TIME_EPS_SEC);

        if let (Some(s_idx), Some(e_idx)) = (start_idx, end_idx)
            && s_idx <= e_idx
        {
            let step = (source_fps / export_fps).max(1.0);
            let mut last_idx: Option<usize> = None;
            for k in 0usize.. {
                let idx = s_idx + (k as f64 * step).round() as usize;
                if idx > e_idx {
                    break;
                }
                if last_idx == Some(idx) {
                    continue;
                }
                if frames.len() >= opts.max_frames {
                    truncated = true;
                    break;
                }
                frames.push(build_anatomy_frame(bytes, &hdr, idx, &mut tract, &mut scratch, &mut bounds, opts));
                last_idx = Some(idx);
            }
            if let Some(last) = last_idx {
                has_more = last + 1 < hdr.frame_count;
                win_start = frame_float(bytes, &hdr, s_idx, 10);
                win_end = frame_float(bytes, &hdr, last, 10);
            }
        } else if let Some(s_idx) = start_idx {
            has_more = s_idx < hdr.frame_count;
        }
    }

    Ok(AnatomyExport {
        version: hdr.version,
        body: AnatomyBodyMeta {
            female: round_f64(hdr.body_female, ARTIC_SCALE),
            child: round_f64(hdr.body_child, ARTIC_SCALE),
            scale: round_f64(body.scale, AREA_SCALE),
            pharynx: round_f64(body.pharynx, AREA_SCALE),
            tongue_radius: round_f64(body.tongue_radius, AREA_SCALE),
            lip_width: round_f64(body.lip_width, AREA_SCALE),
            fold_length: round_f64(body.fold_length, AREA_SCALE),
            open_phase: round_f64(body.open_phase, AREA_SCALE),
            epilarynx_override: opts.epilarynx_override.map(|v| round_f64(v, ARTIC_SCALE)),
        },
        airway: AnatomyAirwayMeta {
            sample_rate: hdr.sample_rate,
            tele_hop: hdr.tele_hop,
            source_fps: round_f64(source_fps, CM_SCALE),
            export_fps: round_f64(export_fps, CM_SCALE),
            total_source_frames: hdr.frame_count,
            duration_sec: round_f64(duration_sec, TIME_SCALE),
            window_start_sec: round_f64(win_start, TIME_SCALE),
            window_end_sec: round_f64(win_end, TIME_SCALE),
            returned_frames: frames.len(),
            truncated,
            has_more,
            n_ph: hdr.n_ph,
            n_or: hdr.n_or,
            n_total: hdr.n_ph + hdr.n_or,
            tele_scope: hdr.tele_scope,
            artic_names: ArticKey::NAMES,
            regions: ["epilarynx", "pharynx", "oral", "front"],
            branches: AirwayBranchesMeta {
                pharynx: BranchRangeMeta { start: 0, count: hdr.n_ph },
                oral: BranchRangeMeta { start: hdr.n_ph, count: hdr.n_or },
                nasal: NasalBranchMeta { port_field: "velum_port_cm2" },
            },
        },
        static_geometry: StaticGeometry { palate, nasal_cavity, upper_teeth, bounds_cm: bounds.to_array() },
        frames,
    })
}

/// Read a regular, size-guarded `.tele` file and export anatomy JSON data.
pub fn export_anatomy_file(tele_path: &Path, opts: &AnatomyExportOptions) -> Result<AnatomyExport, String> {
    let meta = fs::metadata(tele_path).map_err(|e| format!("failed to stat {}: {e}", tele_path.display()))?;
    if !meta.is_file() {
        return Err(format!("telemetry path is not a regular file: {}", tele_path.display()));
    }
    if meta.len() > MAX_TELE_BYTES as u64 {
        return Err(format!("telemetry exceeds max size of {MAX_TELE_BYTES} bytes: {}", meta.len()));
    }
    let bytes = fs::read(tele_path).map_err(|e| format!("failed to read {}: {e}", tele_path.display()))?;
    export_anatomy(&bytes, opts)
}

fn write_json_buffered<W: Write>(writer: W, export: &AnatomyExport, label: &str) -> Result<(), String> {
    let mut buffered = BufWriter::new(writer);
    serde_json::to_writer(&mut buffered, export).map_err(|e| format!("failed to serialize anatomy json: {e}"))?;
    buffered.flush().map_err(|e| format!("failed to flush {label}: {e}"))
}

/// Write an `AnatomyExport` as compact JSON to stdout (`None`) or a file path.
pub fn write_anatomy_json(export: &AnatomyExport, out_path: Option<&Path>) -> Result<(), String> {
    match out_path {
        None => write_json_buffered(std::io::stdout().lock(), export, "stdout"),
        Some(path) => {
            if let Some(dir) = path.parent()
                && !dir.as_os_str().is_empty()
            {
                fs::create_dir_all(dir).map_err(|e| format!("failed to create dir for {}: {e}", path.display()))?;
            }
            let file = File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
            write_json_buffered(file, export, &path.display().to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameTracks, Phrase, RenderRequest, VoiceConfig, render};
    use chimera::phonetics::sing::SungNote;
    use chimera::phonetics::{Segment, Syllable};

    fn sample_tele() -> Vec<u8> {
        let req = RenderRequest {
            sample_rate: 48_000,
            duration_sec: 0.45,
            voice: VoiceConfig { body: BodyMix::new(0.4, 0.0), epilarynx: Some(0.6), ..Default::default() },
            phrases: vec![Phrase {
                t0_sec: 0.05,
                vibrato_cents: 0.0,
                notes: vec![SungNote {
                    midi: 62.0,
                    beats: 0.3,
                    syl: Syllable {
                        text: "la".into(),
                        onset: vec![Segment::new("l")],
                        nucleus: Segment::new("ɑ"),
                        word_end: true,
                        phrase_end: true,
                        ..Default::default()
                    },
                }],
            }],
            frames: Some(FrameTracks {
                hop_samples: 480,
                f0_hz: Some(vec![293.66; 45]),
                pressure_cmh2o: Some(vec![9.0; 45]),
                ..Default::default()
            }),
        };
        render(&req, true).expect("render failed").tele.expect("missing tele")
    }

    #[test]
    fn exports_full_anatomy_bundle_from_rendered_tele() {
        let out = export_anatomy(&sample_tele(), &AnatomyExportOptions::default()).expect("export failed");
        assert_eq!(out.version, 1);
        assert_eq!(out.airway.artic_names.len(), N_ARTIC);
        assert!(!out.static_geometry.palate.is_empty());
        assert!(!out.static_geometry.nasal_cavity.is_empty());
        assert!(!out.static_geometry.upper_teeth.is_empty());
        assert!(out.static_geometry.bounds_cm.iter().all(|v| v.is_finite()));
        assert!(out.frames.len() >= 10);

        let f = &out.frames[out.frames.len() / 2];
        assert!(f.f0_hz > 250.0 && f.p_lung_cmh2o > 5.0);
        assert_eq!(f.artic.len(), N_ARTIC);
        assert!(!f.outer.is_empty() && f.outer.len() % 2 == 0);
        assert!(!f.inner.is_empty() && f.inner.len() % 2 == 0);
        assert_eq!(f.ph_areas.len(), out.airway.n_ph);
        assert_eq!(f.or_areas.len(), out.airway.n_or);
        assert_eq!(f.pressure_rms.len(), out.airway.n_total);
        assert_eq!(f.flow.len(), out.airway.n_total);
        assert!(f.grid_mid.as_ref().is_some_and(|g| !g.is_empty()));
        assert_eq!(f.glottal_area.as_ref().map(Vec::len), Some(out.airway.tele_scope));
        assert_eq!(f.glottal_flow.as_ref().map(Vec::len), Some(out.airway.tele_scope));
    }

    #[test]
    fn supports_windowing_meta_only_flags_and_truncation() {
        let tele = sample_tele();
        let meta = export_anatomy(&tele, &AnatomyExportOptions { meta_only: true, ..Default::default() })
            .expect("meta_only failed");
        assert!(meta.frames.is_empty() && meta.airway.returned_frames == 0 && meta.airway.has_more);
        // Neutral dynamic polylines extend bounds into pharynx/jaw below y=0 and behind x=0.
        assert!(meta.static_geometry.bounds_cm[0] < 0.0 && meta.static_geometry.bounds_cm[1] < 0.0);

        let win = export_anatomy(
            &tele,
            &AnatomyExportOptions {
                start_sec: Some(0.1),
                end_sec: Some(0.28),
                fps: Some(20.0),
                include_grid: false,
                include_scope: false,
                ..Default::default()
            },
        )
        .expect("windowed export failed");
        assert!(!win.frames.is_empty());
        assert!(win.frames.iter().all(|f| f.t >= 0.099 && f.t <= 0.281));
        assert!(win.frames.iter().all(|f| f.grid_mid.is_none() && f.glottal_area.is_none()));

        let capped = export_anatomy(
            &tele,
            &AnatomyExportOptions { max_frames: 3, fps: Some(60.0), ..Default::default() },
        )
        .expect("capped export failed");
        assert!(capped.frames.len() == 3 && capped.airway.truncated && capped.airway.has_more);
    }

    #[test]
    fn rejects_invalid_tele_and_options() {
        let tele = sample_tele();
        let mut bad_magic = tele.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(parse_tele_header(&bad_magic).is_err());

        let mut bad_ver = tele.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse_tele_header(&bad_ver).is_err());

        let mut bad_stride = tele.clone();
        bad_stride[20..24].copy_from_slice(&999u32.to_le_bytes());
        assert!(parse_tele_header(&bad_stride).is_err());

        let mut short = tele.clone();
        short.truncate(short.len() - 4);
        assert!(parse_tele_header(&short).is_err());

        assert!(export_anatomy(&tele, &AnatomyExportOptions { start_sec: Some(0.3), end_sec: Some(0.1), ..Default::default() }).is_err());
        assert!(export_anatomy(&tele, &AnatomyExportOptions { epilarynx_override: Some(1.5), ..Default::default() }).is_err());
    }
}

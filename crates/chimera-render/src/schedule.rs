//! Lazy per-phrase scheduling, F0 gap resolution, exhale trimming, and high-pitch vowel scaling.

use chimera::anatomy::human::{ArticKey, BodyMix};
use chimera::control::score::{ControlKey, Gesture, GestureScore};
use chimera::phonetics::sing::{SongOptions, plan_song};
use chimera::voice::human_voice::HumanVoice;

use crate::{Phrase, VoiceConfig};

const SCHEDULE_LOOKAHEAD_SEC: f64 = 1.5;
const EXHALE_LABEL: &str = "exhale";
const SHORT_UNVOICED_GAP_SEC: f64 = 0.25;
const INTER_PHRASE_HOLD_SEC: f64 = 0.15;
const HIGH_F0_JAW_START_HZ: f64 = 380.0;
const HIGH_F0_JAW_FULL_HZ: f64 = 750.0;
const HIGH_F0_JAW_MIN_FLOOR: f64 = 0.55;
const HIGH_F0_JAW_MAX_FLOOR: f64 = 1.50;
const HIGH_F0_LIP_AP_CAP: f64 = 1.80;

pub(crate) fn midi_to_hz(midi: f64) -> f64 {
    440.0 * 2.0f64.powf((midi - 69.0) / 12.0)
}

pub(crate) fn body_default_f0(body: BodyMix) -> f64 {
    let f = body.female.clamp(0.0, 1.0);
    let c = body.child.clamp(0.0, 1.0);
    let male = (1.0 - c) * (1.0 - f);
    let female = (1.0 - c) * f;
    110.0 * male + 205.0 * female + 260.0 * c
}

pub(crate) fn phrase_schedule_sample(t0_sec: f64, fs: f64) -> usize {
    ((t0_sec - SCHEDULE_LOOKAHEAD_SEC).max(0.0) * fs).floor() as usize
}

/// Fill unvoiced `f0 <= 0.0` gaps so pitch neither freezes on stale notes nor swoops from 110 Hz.
pub(crate) fn resolve_continuous_f0(raw_f0: &[f64], hop_sec: f64, fallback_hz: f64) -> Vec<f64> {
    let n = raw_f0.len();
    if n == 0 {
        return Vec::new();
    }
    let voiced_indices: Vec<usize> = raw_f0
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| (x.is_finite() && x > 0.0).then_some(i))
        .collect();
    if voiced_indices.is_empty() {
        return vec![fallback_hz; n];
    }

    let mut out = raw_f0.to_vec();
    let first = voiced_indices[0];
    let first_hz = raw_f0[first];
    for slot in &mut out[..first] {
        *slot = first_hz;
    }

    let last = *voiced_indices.last().unwrap();
    let last_hz = raw_f0[last];
    for slot in &mut out[(last + 1)..] {
        *slot = last_hz;
    }

    for pair in voiced_indices.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b <= a + 1 {
            continue;
        }
        let gap_sec = (b - a) as f64 * hop_sec;
        let f_prev = raw_f0[a];
        let f_next = raw_f0[b];
        if gap_sec <= SHORT_UNVOICED_GAP_SEC {
            // Short consonant gaps interpolate in log-frequency so transitions sound natural.
            let span = (b - a) as f64;
            for (offset, slot) in out[(a + 1)..b].iter_mut().enumerate() {
                let u = (offset + 1) as f64 / span;
                *slot = (f_prev.ln() * (1.0 - u) + f_next.ln() * u).exp();
            }
        } else {
            // Longer rests hold the release pitch, then pre-set the next phrase pitch before onset.
            let hold_frames = ((INTER_PHRASE_HOLD_SEC.min(gap_sec * 0.35)) / hop_sec).round() as usize;
            let hold_end = (a + hold_frames).min(b - 1);
            let lead_frames = ((INTER_PHRASE_HOLD_SEC.min(gap_sec * 0.35)) / hop_sec).round() as usize;
            let ramp_end = b.saturating_sub(lead_frames).max(hold_end);

            for slot in &mut out[(a + 1)..=hold_end] {
                *slot = f_prev;
            }
            if ramp_end > hold_end + 1 {
                let span = (ramp_end - hold_end) as f64;
                for (offset, slot) in out[(hold_end + 1)..ramp_end].iter_mut().enumerate() {
                    let u = (offset + 1) as f64 / span;
                    *slot = (f_prev.ln() * (1.0 - u) + f_next.ln() * u).exp();
                }
            }
            let tail_start = ramp_end.max(hold_end + 1);
            for slot in &mut out[tail_start..b] {
                *slot = f_next;
            }
        }
    }
    out
}

fn span_median_f0(track: &[f64], hop_sec: f64, start_sec: f64, end_sec: f64) -> Option<f64> {
    if track.is_empty() || hop_sec <= 0.0 {
        return None;
    }
    let lo = (start_sec / hop_sec).floor().max(0.0) as usize;
    let lo = lo.min(track.len().saturating_sub(1));
    let hi = ((end_sec / hop_sec).ceil().max(0.0) as usize)
        .max(lo + 1)
        .min(track.len());
    let mut vals: Vec<f64> = track[lo..hi]
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    Some(if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    })
}

/// Gently open jaw and lips on high-F0 vowels so F1 stays clear of F0 without altering consonants.
pub(crate) fn apply_high_f0_jaw_modification(g: &mut Gesture, f0_hz: f64) {
    if g.strength > 2.0
        || !g.targets.has(ArticKey::Jaw)
        || !g.targets.has(ArticKey::TbX)
        || !g.targets.has(ArticKey::TbY)
    {
        return;
    }
    if !f0_hz.is_finite() || f0_hz <= HIGH_F0_JAW_START_HZ {
        return;
    }
    let t = ((f0_hz - HIGH_F0_JAW_START_HZ) / (HIGH_F0_JAW_FULL_HZ - HIGH_F0_JAW_START_HZ))
        .clamp(0.0, 1.0);
    let jaw_floor = HIGH_F0_JAW_MIN_FLOOR + (HIGH_F0_JAW_MAX_FLOOR - HIGH_F0_JAW_MIN_FLOOR) * t;
    if let Some(jaw) = g.targets.get(ArticKey::Jaw)
        && jaw < jaw_floor
    {
        let delta = jaw_floor - jaw;
        g.targets.set(ArticKey::Jaw, jaw_floor);
        if let Some(lip_ap) = g.targets.get(ArticKey::LipAp) {
            g.targets
                .set(ArticKey::LipAp, (lip_ap + 0.45 * delta).min(HIGH_F0_LIP_AP_CAP).max(lip_ap));
        }
    }
}

/// Trim trailing phrase `exhale` abduction before the next phrase's earliest consonant onset.
pub(crate) fn trim_exhale_before(gestures: &mut Vec<Gesture>, next_onset: f64) {
    gestures.retain_mut(|g| {
        if g.label_str() != EXHALE_LABEL || g.end() <= next_onset {
            return true;
        }
        if g.t0 >= next_onset {
            return false;
        }
        let close = g.ramp_out.min(next_onset - g.t0).max(0.0);
        if close <= 1e-6 || g.ramp_out <= 1e-6 {
            return false;
        }
        g.strength *= close / g.ramp_out;
        g.t1 = next_onset - close;
        g.ramp_out = close;
        true
    });
}

pub(crate) struct PlannedPhrase {
    pub(crate) gestures: Vec<Gesture>,
    pub(crate) breath_window: Option<(f64, f64)>,
    pub(crate) earliest_breath_t0: Option<f64>,
}

pub(crate) fn plan_phrase(
    phrase: &Phrase,
    voice_cfg: &VoiceConfig,
    pre_roll_sec: f64,
    continuous_f0: bool,
    resolved_f0: Option<&[f64]>,
    hop_sec: f64,
) -> PlannedPhrase {
    let plan = plan_song(
        &phrase.notes,
        &SongOptions {
            body: voice_cfg.body,
            bpm: 60.0,
            t0: phrase.t0_sec + pre_roll_sec,
            vibrato: if continuous_f0 { 0.0 } else { phrase.vibrato_cents },
        },
    );

    let mut earliest_breath_t0: Option<f64> = None;
    let mut breath_start: Option<f64> = None;
    let mut breath_end: Option<f64> = None;
    let fallback_note_hz = phrase.notes.first().map(|n| midi_to_hz(n.midi));
    let mut gestures = Vec::with_capacity(plan.gestures.len());

    for mut g in plan.gestures {
        if g.targets.has(ControlKey::BREATH) {
            let t0 = g.t0;
            let start = g.t0 - g.ramp_in;
            let end = g.end();
            earliest_breath_t0 = Some(earliest_breath_t0.map_or(t0, |cur| cur.min(t0)));
            breath_start = Some(breath_start.map_or(start, |cur| cur.min(start)));
            breath_end = Some(breath_end.map_or(end, |cur| cur.max(end)));
        }

        let vowel_f0 = if let Some(f0_track) = resolved_f0 {
            span_median_f0(
                f0_track,
                hop_sec,
                (g.t0 - pre_roll_sec).max(0.0),
                (g.t1 - pre_roll_sec).max(0.0),
            )
            .or_else(|| g.targets.get(ControlKey::F0))
            .or(fallback_note_hz)
        } else {
            g.targets.get(ControlKey::F0).or(fallback_note_hz)
        };
        if let Some(hz) = vowel_f0 {
            apply_high_f0_jaw_modification(&mut g, hz);
        }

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

    let breath_window = match (breath_start, breath_end) {
        (Some(start), Some(end)) => Some((
            (start - pre_roll_sec - 0.02).max(0.0),
            (end - pre_roll_sec + 0.02).max(0.0),
        )),
        _ => None,
    };

    PlannedPhrase {
        gestures,
        breath_window,
        earliest_breath_t0,
    }
}

/// Streams phrases lazily into `GestureScore` so full-length songs never hit `CAPACITY`.
pub(crate) struct PhraseScheduler<'a> {
    phrases: Vec<&'a Phrase>,
    voice_cfg: &'a VoiceConfig,
    fs: f64,
    pre_roll_sec: f64,
    continuous_f0: bool,
    resolved_f0: Option<&'a [f64]>,
    hop_sec: f64,
    next_idx: usize,
    peeked: Option<PlannedPhrase>,
    active_breath_windows: Vec<(f64, f64)>,
}

impl<'a> PhraseScheduler<'a> {
    pub(crate) fn new(
        phrases: Vec<&'a Phrase>,
        voice_cfg: &'a VoiceConfig,
        fs: f64,
        pre_roll_sec: f64,
        continuous_f0: bool,
        resolved_f0: Option<&'a [f64]>,
        hop_sec: f64,
    ) -> Self {
        Self {
            phrases,
            voice_cfg,
            fs,
            pre_roll_sec,
            continuous_f0,
            resolved_f0,
            hop_sec,
            next_idx: 0,
            peeked: None,
            active_breath_windows: Vec::new(),
        }
    }

    pub(crate) fn schedule_due(
        &mut self,
        due_sample: usize,
        voice: &mut HumanVoice,
    ) -> Result<(), String> {
        while self.next_idx < self.phrases.len()
            && phrase_schedule_sample(self.phrases[self.next_idx].t0_sec, self.fs) <= due_sample
        {
            let mut current = self.peeked.take().unwrap_or_else(|| {
                plan_phrase(
                    self.phrases[self.next_idx],
                    self.voice_cfg,
                    self.pre_roll_sec,
                    self.continuous_f0,
                    self.resolved_f0,
                    self.hop_sec,
                )
            });
            if self.next_idx + 1 < self.phrases.len() {
                let next_planned = plan_phrase(
                    self.phrases[self.next_idx + 1],
                    self.voice_cfg,
                    self.pre_roll_sec,
                    self.continuous_f0,
                    self.resolved_f0,
                    self.hop_sec,
                );
                if let Some(next_onset) = next_planned.earliest_breath_t0 {
                    trim_exhale_before(&mut current.gestures, next_onset);
                }
                self.peeked = Some(next_planned);
            }
            if let Some(win) = current.breath_window {
                self.active_breath_windows.push(win);
            }
            if voice.score.size() + current.gestures.len() >= GestureScore::CAPACITY {
                voice.score.prune((voice.clock - 0.2).max(0.0));
            }
            voice.schedule(&current.gestures);
            if voice.score.dropped > 0 {
                return Err(format!(
                    "gesture score overflow: dropped {} gestures near {:.3}s",
                    voice.score.dropped, self.phrases[self.next_idx].t0_sec
                ));
            }
            self.next_idx += 1;
        }
        Ok(())
    }

    pub(crate) fn prune_windows(&mut self, t_song: f64) {
        self.active_breath_windows
            .retain(|&(_, end)| end >= t_song - 1.0);
    }

    pub(crate) fn is_active_phrase(&self, t_song: f64) -> bool {
        self.active_breath_windows
            .iter()
            .any(|&(start, end)| t_song >= start && t_song <= end)
    }

    pub(crate) fn next_schedule_sample(&self) -> usize {
        self.phrases
            .get(self.next_idx)
            .map_or(usize::MAX, |p| phrase_schedule_sample(p.t0_sec, self.fs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chimera::control::score::Targets;
    use chimera::phonetics::{Segment, Syllable};
    use chimera::phonetics::sing::SungNote;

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
    fn resolve_continuous_f0_fills_all_gap_types() {
        let mut raw = vec![0.0; 80];
        for x in &mut raw[5..10] {
            *x = 440.0;
        }
        for x in &mut raw[20..25] {
            *x = 440.0;
        }
        for x in &mut raw[70..75] {
            *x = 659.25;
        }
        let resolved = resolve_continuous_f0(&raw, 0.01, 220.0);
        assert_eq!(resolved.len(), raw.len());
        assert!(resolved.iter().all(|&hz| hz.is_finite() && hz > 0.0));
        assert!((resolved[0] - 440.0).abs() < 1e-6);
        assert!((resolved[15] - 440.0).abs() < 1e-6);
        assert!((resolved[26] - 440.0).abs() < 1e-6);
        assert!((resolved[65] - 659.25).abs() < 1e-6);
        assert!((resolved[79] - 659.25).abs() < 1e-6);

        let all_zero = resolve_continuous_f0(&[0.0; 10], 0.01, 220.0);
        assert!(all_zero.iter().all(|&hz| (hz - 220.0).abs() < 1e-6));
    }

    #[test]
    fn trims_exhale_before_tight_next_phrase() {
        let cfg = VoiceConfig::default();
        let p1 = Phrase {
            t0_sec: 0.50,
            vibrato_cents: 0.0,
            notes: vec![SungNote {
                midi: 60.0,
                beats: 0.30,
                syl: syl("la", &["l"], "ɑ", &[], true, true),
            }],
        };
        let p2 = Phrase {
            t0_sec: 0.90,
            vibrato_cents: 0.0,
            notes: vec![SungNote {
                midi: 62.0,
                beats: 0.30,
                syl: syl("la", &["l"], "ɑ", &[], true, true),
            }],
        };
        let mut planned_1 = plan_phrase(&p1, &cfg, 0.0, true, None, 0.01);
        let planned_2 = plan_phrase(&p2, &cfg, 0.0, true, None, 0.01);
        let next_onset = planned_2.earliest_breath_t0.expect("missing breath onset");
        let had_overlapping_exhale = planned_1
            .gestures
            .iter()
            .any(|g| g.label_str() == EXHALE_LABEL && g.end() > next_onset);
        assert!(had_overlapping_exhale);

        trim_exhale_before(&mut planned_1.gestures, next_onset);
        assert!(
            planned_1
                .gestures
                .iter()
                .filter(|g| g.label_str() == EXHALE_LABEL)
                .all(|g| g.end() <= next_onset + 1e-9)
        );
    }

    #[test]
    fn opens_jaw_smoothly_on_high_f0_close_vowels_only() {
        let close_targets = Targets::default()
            .with(ArticKey::Jaw, 0.42)
            .with(ArticKey::TbX, 3.68)
            .with(ArticKey::TbY, 7.74)
            .with(ArticKey::LipAp, 1.05);
        let mut low_vowel = Gesture::new(0.0, 0.5, 0.04, 0.04, 1.0, close_targets);
        apply_high_f0_jaw_modification(&mut low_vowel, 220.0);
        assert_eq!(low_vowel.targets.get(ArticKey::Jaw), Some(0.42));

        let mut high_vowel = Gesture::new(0.0, 0.5, 0.04, 0.04, 1.0, close_targets);
        apply_high_f0_jaw_modification(&mut high_vowel, 620.0);
        assert!(high_vowel.targets.get(ArticKey::Jaw).unwrap() > 1.0);
        assert!(high_vowel.targets.get(ArticKey::LipAp).unwrap() > 1.05);

        let open_targets = Targets::default()
            .with(ArticKey::Jaw, 1.85)
            .with(ArticKey::TbX, 2.20)
            .with(ArticKey::TbY, 5.50)
            .with(ArticKey::LipAp, 1.50);
        let mut open_vowel = Gesture::new(0.0, 0.5, 0.04, 0.04, 1.0, open_targets);
        apply_high_f0_jaw_modification(&mut open_vowel, 620.0);
        assert_eq!(open_vowel.targets.get(ArticKey::Jaw), Some(1.85));

        let mut consonant = Gesture::new(0.0, 0.05, 0.02, 0.02, 40.0, close_targets);
        apply_high_f0_jaw_modification(&mut consonant, 620.0);
        assert_eq!(consonant.targets.get(ArticKey::Jaw), Some(0.42));
    }

    #[test]
    fn lazy_pruning_avoids_gesture_score_overflow() {
        let mut score = GestureScore::new();
        let mut total_added = 0usize;
        for batch in 0..50usize {
            let t = batch as f64 * 0.5;
            if score.size() + 500 >= GestureScore::CAPACITY {
                score.prune((t - 0.2).max(0.0));
            }
            for k in 0..500usize {
                let g_t0 = t + (k as f64) * 0.0005;
                score.add(Gesture::new(
                    g_t0,
                    g_t0 + 0.05,
                    0.01,
                    0.01,
                    1.0,
                    Targets::default().with(ArticKey::Jaw, 0.8),
                ));
                total_added += 1;
            }
        }
        assert!(total_added > GestureScore::CAPACITY);
        assert_eq!(score.dropped, 0);
    }
}

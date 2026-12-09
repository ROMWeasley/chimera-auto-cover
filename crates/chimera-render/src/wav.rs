//! Minimal RIFF WAV encoder and writer for mono render output.

use std::path::Path;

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
}

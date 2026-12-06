use chimera_render::{RenderRequest, render_with_progress, write_wav};
use std::path::Path;
use std::process::ExitCode;

fn usage() -> &'static str {
    "usage: chimera-render <request.json> <out.wav> [--tele <out.tele>] [--float] [--progress]"
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(usage().into());
    }

    let req_path = &args[0];
    let wav_path = &args[1];
    let mut tele_path: Option<&str> = None;
    let mut float_pcm = false;
    let mut report_progress = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--tele" => {
                i += 1;
                let path = args.get(i).ok_or("--tele requires a path")?;
                tele_path = Some(path.as_str());
            }
            "--float" => float_pcm = true,
            "--progress" => report_progress = true,
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
        i += 1;
    }

    let json = std::fs::read_to_string(req_path)
        .map_err(|e| format!("failed to read {req_path}: {e}"))?;
    let req: RenderRequest =
        serde_json::from_str(&json).map_err(|e| format!("invalid request json: {e}"))?;

    let out = render_with_progress(&req, tele_path.is_some(), |done, total| {
        if report_progress {
            eprintln!("progress {done} {total}");
        }
    })?;
    write_wav(Path::new(wav_path), &out.samples, out.sample_rate, float_pcm)
        .map_err(|e| format!("failed to write {wav_path}: {e}"))?;

    if let (Some(path), Some(bytes)) = (tele_path, out.tele) {
        if let Some(dir) = Path::new(path).parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("failed to create dir for {path}: {e}"))?;
        }
        std::fs::write(path, bytes).map_err(|e| format!("failed to write {path}: {e}"))?;
    }

    eprintln!(
        "rendered {} samples at {} Hz ({:.2}s)",
        out.samples.len(),
        out.sample_rate,
        out.samples.len() as f64 / out.sample_rate as f64
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

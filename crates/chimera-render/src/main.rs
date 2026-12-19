use chimera_render::{
    AnatomyExportOptions, RenderRequest, export_anatomy_file, render_with_progress,
    write_anatomy_json, write_wav,
};
use std::path::Path;
use std::process::ExitCode;

fn usage() -> &'static str {
    "usage:\n  chimera-render <request.json> <out.wav> [--tele <out.tele>] [--float] [--progress]\n  chimera-render anatomy <in.tele> [out.json|-] [--fps <f>] [--start <sec>] [--end <sec>] [--max-frames <n>] [--epilarynx <0..1>] [--meta-only] [--no-grid] [--no-scope]"
}

fn parse_flag_f64(args: &[String], idx: &mut usize, flag: &str) -> Result<f64, String> {
    *idx += 1;
    let raw = args.get(*idx).ok_or_else(|| format!("{flag} requires a value"))?;
    raw.parse::<f64>()
        .map_err(|_| format!("{flag} expects a number, got {raw}"))
}

fn run_anatomy(args: &[String]) -> Result<(), String> {
    let tele_path = args.first().ok_or_else(usage)?;
    let mut out_path: Option<&Path> = None;
    let mut opts = AnatomyExportOptions::default();

    let mut i = 1;
    if let Some(next) = args.get(1)
        && (next == "-" || !next.starts_with('-'))
    {
        if next != "-" {
            out_path = Some(Path::new(next.as_str()));
        }
        i = 2;
    }

    while i < args.len() {
        match args[i].as_str() {
            "--fps" => opts.fps = Some(parse_flag_f64(args, &mut i, "--fps")?),
            "--start" => opts.start_sec = Some(parse_flag_f64(args, &mut i, "--start")?),
            "--end" => opts.end_sec = Some(parse_flag_f64(args, &mut i, "--end")?),
            "--epilarynx" => {
                opts.epilarynx_override = Some(parse_flag_f64(args, &mut i, "--epilarynx")?);
            }
            "--max-frames" => {
                i += 1;
                let raw = args.get(i).ok_or("--max-frames requires a value")?;
                opts.max_frames = raw
                    .parse::<usize>()
                    .map_err(|_| format!("--max-frames expects an integer, got {raw}"))?;
            }
            "--meta-only" => opts.meta_only = true,
            "--no-grid" => opts.include_grid = false,
            "--no-scope" => opts.include_scope = false,
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
        i += 1;
    }

    let export = export_anatomy_file(Path::new(tele_path), &opts)?;
    write_anatomy_json(&export, out_path)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(usage().into());
    }
    // Dispatch `anatomy` explicitly while preserving positional `<request.json> <out.wav>` rendering.
    if args[0] == "anatomy" {
        return run_anatomy(&args[1..]);
    }
    if args.len() < 2 {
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

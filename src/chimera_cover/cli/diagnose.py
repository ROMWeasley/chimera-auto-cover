"""CLI subcommand for the offline 8-stage diagnostic scorecard (`chimera-cover diagnose`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chimera_cover.diagnose import (
    STAGE_ORDER,
    DiagnoseReport,
    StageScore,
    diagnose_work_dir,
    save_diagnosis,
)
from chimera_cover.ui import TerminalUI, format_duration, sanitize_text


def register_diagnose_subparser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    common: argparse.ArgumentParser,
) -> None:
    """Register the `diagnose` CLI subcommand."""
    diag_p = sub.add_parser(
        "diagnose",
        parents=[common],
        help="Run anonymized 8-stage diagnostic scorecard on a pipeline work directory",
    )
    diag_p.add_argument("work_dir", type=Path, help="Pipeline work directory containing stage artifacts")
    diag_p.add_argument("-o", "--out", dest="out_json", type=Path, default=None, help="Save JSON scorecard to PATH")
    diag_p.add_argument("--json", dest="print_json", action="store_true", help="Print full JSON report to stdout")
    diag_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    diag_p.add_argument("--threads", type=int, default=2, help="CPU threads for F0/CTC scoring (1..4)")
    diag_p.add_argument("--skip-ctc", action="store_true", help="Skip Wav2Vec2 greedy/round-trip CTC scoring")
    diag_p.add_argument("--skip-f0", action="store_true", help="Skip SwiftF0 synthesis F0 RMSE tracking")
    diag_p.add_argument("--language", choices=("en", "de"), default=None, help="Override language (en|de)")


def _status_badge(ui: TerminalUI, status: str) -> str:
    tag = "skip" if status == "skipped" else status
    raw = f"[{tag}]"
    colors = {"ok": "32", "warn": "33", "fail": "31", "skip": "2"}
    code = colors.get(tag)
    return ui._style_out(raw, code) if code else raw


def _fmt_opt(val: Any, fmt: str, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{format(val, fmt)}{suffix}"


def _format_stage_summary(stage: StageScore) -> str:
    if stage.status == "skipped":
        return stage.skip_reason or "skipped"
    m = stage.metrics
    name = stage.name
    if name == "separation":
        return (
            f"snr={_fmt_opt(m.get('vocal_instrumental_snr_db'), '.1f', 'dB')}  "
            f"side/mid={_fmt_opt(m.get('side_mid_reverb_ratio'), '.3f')}  "
            f"bass<200={_fmt_opt(m.get('bass_bleed_ratio'), '.3f')}  "
            f"active={_fmt_opt(m.get('vocal_active_ratio'), '.2f')}"
        )
    if name == "f0_body":
        return (
            f"voiced={_fmt_opt(m.get('voiced_ratio'), '.2f')}  "
            f"subharm={_fmt_opt(m.get('subharmonic_ratio_median'), '.3f')}  "
            f"oct_jumps={m.get('octave_jump_count', 0)}  "
            f"body_diff={_fmt_opt(m.get('body_agreement_diff'), '.2f')}"
        )
    if name == "asr":
        return (
            f"ctc_ratio={_fmt_opt(m.get('greedy_ctc_vs_transcript_letter_ratio'), '.2f')}  "
            f"max_span={_fmt_opt(m.get('max_segment_span_sec'), '.1f', 's')}  "
            f">12s={_fmt_opt(m.get('long_segment_count_gt_12s'), 'd')}  "
            f"islands={_fmt_opt(m.get('unaligned_voiced_island_count'), 'd')} "
            f"({_fmt_opt(m.get('unaligned_voiced_total_sec'), '.1f', 's')})"
        )
    if name == "alignment":
        return (
            f"words={m.get('word_count', 0)}  "
            f"cov={_fmt_opt(m.get('voiced_frame_coverage'), '.2f')}  "
            f"conf(p10/50/90)={_fmt_opt(m.get('confidence_p10'), '.2f')}/"
            f"{_fmt_opt(m.get('confidence_p50'), '.2f')}/"
            f"{_fmt_opt(m.get('confidence_p90'), '.2f')}  "
            f"<=2ch<60ms={m.get('collapsed_2char_lt_60ms_count', 0)}/{m.get('short_2char_count', 0)}"
        )
    if name == "g2p":
        return (
            f"oov={_fmt_opt(m.get('oov_rate'), '.3f')}  "
            f"stretch_expl={m.get('stretched_syllable_explosion_count', 0)}  "
            f"blocked_mel={_fmt_opt(m.get('blocked_long_note_melisma_count'), 'd')}"
        )
    if name == "planner":
        return (
            f"notes={m.get('note_count', 0)}  "
            f"v<50ms={m.get('post_fit_vowel_lt_50ms_count', 0)}  "
            f"overlaps={m.get('consonant_overlap_count', 0)}  "
            f"trunc_tails={_fmt_opt(m.get('truncated_sustained_tail_count'), 'd')}"
        )
    if name == "synthesis":
        return (
            f"dry/voc={_fmt_opt(m.get('dry_to_voc_conf_ratio'), '.2f')}  "
            f"swallowed={_fmt_opt(m.get('swallowed_word_count'), 'd')}  "
            f"sealed={_fmt_opt(m.get('airway_sealed_vowel_pct'), '.1f', '%')}  "
            f"r0={_fmt_opt(m.get('envelope_r0'), '.3f')}  "
            f"f0_rmse={_fmt_opt(m.get('f0_rmse_cents'), '.1f', 'c')}"
        )
    if name == "mix":
        return (
            f"cover={_fmt_opt(m.get('cover_lufs'), '.2f', ' LUFS')}  "
            f"orig_v-i={_fmt_opt(m.get('orig_vocal_to_inst_lufs_delta'), '+.2f', ' LU')}  "
            f"cov_v-i={_fmt_opt(m.get('cover_vocal_to_inst_lufs_delta'), '+.2f', ' LU')}  "
            f"err={_fmt_opt(m.get('vocal_to_inst_delta_error_lu'), '+.2f', ' LU')}"
        )
    return ""


def print_diagnose_scorecard(ui: TerminalUI, report: DiagnoseReport) -> None:
    """Print the anonymized 8-stage diagnostic scorecard to stdout."""
    if ui.quiet:
        return
    ui.section("Diagnostic Scorecard (Anonymized)")
    ui.kv_block(
        [
            ("Work Dir", Path(report.work_dir).name or report.work_dir),
            ("Language", report.language or "unknown"),
            ("Overall", f"{_status_badge(ui, report.overall_status)} ({format_duration(report.elapsed_sec)})"),
        ]
    )
    rows: list[tuple[str, str]] = []
    all_flags: list[tuple[int, str, str]] = []
    for name in STAGE_ORDER:
        stage = report.stages.get(name)
        if stage is None:
            continue
        label = f"{stage.index}. {stage.name}"
        rows.append((label, f"{_status_badge(ui, stage.status)}  {_format_stage_summary(stage)}"))
        for fl in stage.flags:
            all_flags.append((stage.index, stage.name, fl))
    ui.kv_block(rows)

    if all_flags:
        ui.section("Findings")
        for idx, name, fl in all_flags:
            ui.kv(f"{idx}. {name}", fl)


def handle_diagnose(args: argparse.Namespace, ui: TerminalUI) -> int:
    """Execute the `chimera-cover diagnose` CLI command."""
    report = diagnose_work_dir(
        args.work_dir,
        language=args.language,
        models_dir=args.models_dir,
        num_threads=args.threads,
        skip_ctc=bool(args.skip_ctc),
        skip_f0=bool(args.skip_f0),
    )

    if args.out_json is not None:
        out_path = save_diagnosis(report, args.out_json)
        if not args.print_json and ui.quiet:
            print(f"diagnosis -> {sanitize_text(out_path)} ({report.overall_status})")

    if args.print_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print_diagnose_scorecard(ui, report)
    return 0

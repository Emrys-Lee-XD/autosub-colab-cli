#!/usr/bin/env python3
"""Autosub Colab CLI: local audio extraction + Google Colab GPU Whisper/Hy-MT3 + optional Cloud API Turbo."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

import common
from batch_lock import batch_locks
from colab_runner import ColabRunner
from config import (
    AUDIO_FORMAT_CHOICES,
    DEFAULTS as CONFIG_DEFAULTS,
    DRIVE_BACKEND_CHOICES,
    GPU_CHOICES,
    SETTINGS_PATH,
    TRANSPORT_CHOICES,
    load_settings,
)
from job import ColabJob
from language_config import language_tag
from model_config import DEFAULT_HYMT_MODEL, DEFAULT_LOCATION, DEFAULT_MODEL
from scheduler import BatchColabScheduler, CloudTurboColabScheduler
from srt_utils import SRT_ENCODINGS
from task_state import StateStore
from translation_config import (
    CUSTOM_KEY_ENV,
    HYMT_QUANTIZATIONS,
    PROVIDERS,
    RESPONSE_FORMATS,
    TranslationConfig,
    configure_stdio,
    credential_environment,
    redact,
)
from transport import detect_local_drive_root
from version import __version__


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def unit_interval_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")
    return parsed


def discover_inputs(inp: Path) -> list[Path]:
    if inp.is_dir():
        videos = sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in common.VIDEO_EXTS)
        common.Log.info(f"[Auto-Discovery] Found {len(videos)} videos in '{inp.name}' and its subfolders.")
        return videos
    return [inp]


def run_doctor(args) -> int:
    common.Log.step("Autosub Colab CLI Doctor")
    issues = 0
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path:
            common.Log.success(f"{tool}: {path}")
        else:
            common.Log.error(f"{tool}: NOT FOUND in PATH")
            issues += 1

    runner = ColabRunner(
        colab_cmd=getattr(args, "colab_cmd", ""),
        wsl_distro=getattr(args, "wsl_distro", ""),
    )
    try:
        prefix, uses_wsl = runner.resolve_prefix()
        common.Log.success(f"colab CLI: {' '.join(prefix)} (wsl={uses_wsl})")
        common.Log.info(f"colab version: {runner.version()}")
        whoami = runner.whoami()
        for line in whoami.splitlines()[:4]:
            common.Log.info(f"  {line}")
        usage = runner.usage()
        for line in usage.splitlines():
            common.Log.info(f"  {line}")
        sessions = runner.sessions()
        common.Log.info(f"  {sessions}")
    except Exception as exc:
        common.Log.error(f"colab CLI check failed: {redact(exc)}")
        issues += 1

    if getattr(args, "transport", "drive") == "drive":
        try:
            drive_root = detect_local_drive_root(getattr(args, "drive_local_root", ""))
            if drive_root:
                common.Log.success(f"Google Drive local mount: {drive_root}")
            else:
                common.Log.warn("未检测到本地 Google Drive 挂载盘；如使用 --transport drive，请安装 Drive for Desktop 或使用 --drive_backend api。")
        except Exception as exc:
            common.Log.error(f"Drive root check failed: {exc}")
            issues += 1
    else:
        common.Log.info("Transport: direct (colab upload/download)")

    return 1 if issues else 0


def run_cleanup_sessions(args) -> int:
    runner = ColabRunner(
        colab_cmd=getattr(args, "colab_cmd", ""),
        wsl_distro=getattr(args, "wsl_distro", ""),
    )
    common.Log.step("Stopping all active Colab sessions")
    out = runner.stop_all()
    if out:
        common.Log.info(out)
    common.Log.success("Done.")
    return 0


def run_dry_run(videos: list[Path], args, script_dir: Path, state_path: Path, log_path: Path | None, checkpoint_dir: Path) -> int:
    store = StateStore(None, None)
    common.Log.step(
        f"Dry Run Summary (provider={args.translation_provider}, model={args.model}, "
        f"gpu={args.gpu}, transport={args.transport}, turbo={args.turbo})"
    )
    for video in videos:
        try:
            job = ColabJob(video, args, script_dir, store, checkpoint_dir)
            common.Log.info(
                f"Input: {video.name} | phase={job.phase} | source={job.original.name} | output={job.output.name}"
            )
        except Exception as exc:
            common.Log.warn(f"Input: {video.name} | preflight note: {redact(exc)}")
    if args.translation_provider == "colab_hymt":
        common.Log.info("Plan: [1] Local FFmpeg extract -> [2] Upload audio -> [3] Colab Batch Whisper STT -> [4] Colab Batch Hy-MT3 -> [5] Download & cleanup")
    elif args.turbo:
        common.Log.info("Plan: Turbo pipeline (Local extract+upload prefetch -> Colab Resident Whisper -> Parallel local Cloud API translate -> cleanup)")
    else:
        common.Log.info("Plan: Sequential Colab Resident Whisper + Local Cloud API translate -> cleanup")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="autosub-colab",
        description="Autosub Colab CLI: local audio extraction + Colab GPU Whisper/Hy-MT3 + optional Cloud API Turbo.",
    )
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("input", nargs="?", help="Video file, SRT file, or directory")
    ap.add_argument("--config", type=Path, default=SETTINGS_PATH, help="JSON configuration file")
    ap.add_argument("--no_config", action="store_true", help="ignore config.json and use defaults + CLI flags")
    ap.add_argument("--doctor", action="store_true", help="check ffmpeg, colab CLI auth/usage, and Google Drive mount")
    ap.add_argument("--cleanup_sessions", action="store_true", help="stop all active Colab sessions and exit")

    # Language & output
    ap.add_argument("--source_language", default="auto")
    ap.add_argument("--target_language", default="zh-CN")
    ap.add_argument("--output_mode", choices=("bilingual", "translated"), default="bilingual")
    ap.add_argument("--srt_encoding", choices=SRT_ENCODINGS, default="auto")

    # Colab & transport
    ap.add_argument("--gpu", choices=GPU_CHOICES, default="L4", help="Colab accelerator (default: L4 for 24GB VRAM)")
    ap.add_argument("--gpu_fallback", default="", help="comma-separated backup GPUs on 503 (e.g. A100,G4; T4 only if explicitly listed)")
    ap.add_argument("--gpu_provision_retries", type=positive_int, default=2, help="allocation rounds over gpu + gpu_fallback chain")
    ap.add_argument("--high_mem", action="store_true", help="request Colab high-RAM runtime")
    ap.add_argument("--keep_session", action="store_true", help="do not stop Colab session on exit (debug)")
    ap.add_argument("--session_name", default="", help="explicit Colab session name")
    ap.add_argument("--colab_cmd", default="", help="explicit colab CLI executable path")
    ap.add_argument("--wsl_distro", default="", help="WSL distro name on Windows if multiple exist")
    ap.add_argument("--hf_cache_dir", default="", help="optional Colab/Drive HF_HOME path for model weights")
    ap.add_argument("--colab_stt_timeout_seconds", type=non_negative_int, default=0)
    ap.add_argument("--colab_translate_timeout_seconds", type=non_negative_int, default=0)
    ap.add_argument("--stt_idle_timeout_seconds", type=non_negative_int, default=480,
                    help="kill hung STT exec if no output for N seconds (0 disables)")
    ap.add_argument("--translate_idle_timeout_seconds", type=non_negative_int, default=900,
                    help="kill hung Hy-MT3 exec if no output for N seconds (0 disables)")
    ap.add_argument("--max_vm_restarts", type=non_negative_int, default=2,
                    help="max fresh Colab VM restarts after idle-timeout hang")
    ap.add_argument("--wave_size", type=non_negative_int, default=20,
                    help="rolling wave size within a single Colab session (0 = single wave)")
    ap.add_argument("--extract_workers", type=positive_int, choices=range(1, 9), default=3,
                    help="parallel local FFmpeg audio extraction workers (1-8)")

    ap.add_argument("--transport", choices=TRANSPORT_CHOICES, default="drive", help="audio/subtitle transfer channel")
    ap.add_argument("--drive_backend", choices=DRIVE_BACKEND_CHOICES, default="auto")
    ap.add_argument("--drive_local_root", default="", help="local Google Drive root (e.g. Z:\\我的云端硬盘)")
    ap.add_argument("--drive_folder", default="autosub_colab_jobs")
    ap.add_argument("--drive_mount_path", default="/content/drive")
    ap.add_argument("--drive_sync_timeout", type=positive_float, default=300.0)
    ap.add_argument("--drive_credentials", default="")
    ap.add_argument("--drive_token_path", default="")

    # Audio & Whisper
    ap.add_argument("--audio_format", choices=AUDIO_FORMAT_CHOICES, default="flac")
    ap.add_argument("--downmix", choices=("auto", "center", "standard"), default="auto",
                    help="5.1/7.1 cinema center-channel weighted downmix (auto/center/standard)")
    ap.add_argument("--whisper_model", default="large-v3")
    ap.add_argument("--compute_type", default="float16")
    ap.add_argument("--hallucination_filter", choices=("off", "conservative", "aggressive"), default="off")
    ap.add_argument("--dedupe_window_seconds", type=non_negative_float, default=0.1)
    ap.add_argument("--vad_threshold", type=unit_interval_float, default=0.25)
    ap.add_argument("--vad_max_speech_seconds", type=positive_float, default=15.0)
    ap.add_argument("--vad_speech_pad_ms", type=non_negative_int, default=250)
    ap.add_argument("--initial_prompt", default="")

    # Translation
    ap.add_argument("--translation_provider", choices=PROVIDERS, default="colab_hymt")
    ap.add_argument("--model", default=DEFAULT_HYMT_MODEL)
    ap.add_argument("--hymt_backend", choices=("transformers", "vllm"), default="transformers")
    ap.add_argument("--hymt_quantization", choices=HYMT_QUANTIZATIONS, default="auto")
    ap.add_argument("--hymt_batch", type=positive_int, default=24)
    ap.add_argument("--hymt_context_window", type=non_negative_int, default=2)
    ap.add_argument("--hymt_glossary", default="", help="comma-separated 'src=dst' pairs or path to glossary file")
    ap.add_argument("--hymt_max_new_tokens", type=positive_int, default=4096)
    ap.add_argument("--hymt_temperature", type=non_negative_float, default=0.3)

    # Cloud API options (for gemini / openai_compatible)
    ap.add_argument("--gemini_backend", choices=("developer", "vertex"), default="developer")
    ap.add_argument("--project", default="")
    ap.add_argument("--location", default=DEFAULT_LOCATION)
    ap.add_argument("--api_base_url", default="")
    ap.add_argument("--custom_api_key_env", default=CUSTOM_KEY_ENV)
    ap.add_argument("--response_format", choices=RESPONSE_FORMATS, default="text")
    ap.add_argument("--request_timeout_seconds", type=positive_float, default=60.0)
    ap.add_argument("--batch", type=positive_int, default=20)
    ap.add_argument("--sleep", type=non_negative_float, default=1.0)
    ap.add_argument("--translate_timeout_minutes", type=positive_int, default=10)

    turbo_group = ap.add_mutually_exclusive_group()
    turbo_group.add_argument("--turbo", dest="turbo", action="store_true", help="enable Turbo pipeline for Cloud API mode")
    turbo_group.add_argument("--no_turbo", dest="turbo", action="store_false", help="disable Turbo pipeline")
    ap.add_argument("--audio_prefetch", type=positive_int, choices=range(1, 5), default=2)
    ap.add_argument("--stop_file", type=Path, help="stop gracefully before next task when this file exists")

    # Execution & recovery flags
    ap.add_argument("--dry_run", action="store_true")
    retry_group = ap.add_mutually_exclusive_group()
    retry_group.add_argument("--force", action="store_true", help="back up existing subtitles and rebuild")
    retry_group.add_argument("--retry_no_text", action="store_true", help="retry a matching no-text result")
    cleanup_group = ap.add_mutually_exclusive_group()
    cleanup_group.add_argument("--always_cleanup", action="store_true")
    cleanup_group.add_argument("--keep_workspace", action="store_true")
    ap.add_argument("--keep_remote", action="store_true", help="keep intermediate files in Drive/Colab (debug)")
    ap.add_argument("--no_progress_log", action="store_true")
    ap.add_argument("--retries", type=positive_int, default=3)
    return ap


def main(argv=None):
    configure_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    config_arg = argparse.ArgumentParser(add_help=False)
    config_arg.add_argument("--config", type=Path, default=SETTINGS_PATH)
    config_arg.add_argument("--no_config", action="store_true")
    preliminary, _ = config_arg.parse_known_args(raw_argv)

    if not preliminary.no_config and preliminary.config != SETTINGS_PATH and not preliminary.config.is_file():
        config_arg.error(f"config does not exist: {preliminary.config}")
    try:
        config = CONFIG_DEFAULTS.copy() if preliminary.no_config else load_settings(preliminary.config)
    except (OSError, ValueError) as exc:
        config_arg.error(str(exc))

    ap = build_parser()
    config_values = {
        key: value for key, value in config.items()
        if key not in {"api_key", "custom_api_key", "credentials", "existing", "keep_workspace"}
        and key in CONFIG_DEFAULTS
    }
    # Coerce stringified numbers from DEFAULTS to parser target types
    for num_key in (
        "retries", "colab_stt_timeout_seconds", "colab_translate_timeout_seconds",
        "gpu_provision_retries", "stt_idle_timeout_seconds", "translate_idle_timeout_seconds",
        "max_vm_restarts", "wave_size", "extract_workers",
        "vad_speech_pad_ms", "hymt_batch", "hymt_context_window", "hymt_max_new_tokens",
        "batch", "translate_timeout_minutes", "audio_prefetch",
    ):
        if num_key in config_values:
            config_values[num_key] = int(config_values[num_key])
    for float_key in (
        "drive_sync_timeout", "dedupe_window_seconds", "vad_threshold", "vad_max_speech_seconds",
        "hymt_temperature", "request_timeout_seconds", "sleep",
    ):
        if float_key in config_values:
            config_values[float_key] = float(config_values[float_key])

    ap.set_defaults(**config_values)
    args = ap.parse_args(raw_argv)

    if args.doctor:
        sys.exit(run_doctor(args))
    if args.cleanup_sessions:
        sys.exit(run_cleanup_sessions(args))

    # Adjust default model automatically if provider was switched on CLI without explicit --model
    explicit_model = any(item == "--model" or item.startswith("--model=") for item in raw_argv)
    if args.translation_provider != config["translation_provider"] and not explicit_model:
        if args.translation_provider == "colab_hymt":
            args.model = DEFAULT_HYMT_MODEL
        elif args.translation_provider == "gemini":
            args.model = DEFAULT_MODEL
        else:
            args.model = ""

    try:
        translation = TranslationConfig.from_values(args)
        args.model = translation.model
        args.api_base_url = translation.api_base_url
    except ValueError as exc:
        ap.error(str(exc))

    if not args.input:
        ap.error("请指定输入视频、SRT 文件或目录（或在 config.json 中设置 input）。")

    if not args.force and not args.retry_no_text:
        args.force = config["existing"] == "force"
        args.retry_no_text = config["existing"] == "retry_no_text"
    if config["keep_workspace"] and not args.always_cleanup:
        args.keep_workspace = True
    if config.get("credentials", "").strip() and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = config["credentials"].strip()
    os.environ.update(credential_environment(translation, config))

    try:
        args.source_language = language_tag(args.source_language, allow_auto=True)
        args.target_language = language_tag(args.target_language)
    except ValueError as exc:
        ap.error(str(exc))

    if translation.vertex and (not args.project or not args.location):
        ap.error("Vertex translation requires --project and --location")

    script_dir = Path(__file__).resolve().parent
    inp = Path(args.input).expanduser().resolve()
    if not inp.exists():
        ap.error(f"input does not exist: {inp}")
    if inp.is_file() and inp.suffix.lower() not in (common.VIDEO_EXTS | {".srt"}):
        ap.error(f"unsupported input extension: {inp.suffix or '(none)'}")

    videos = discover_inputs(inp)
    if not videos:
        ap.error(f"no supported video files found under: {inp}")

    from language_config import output_path, source_path
    output_targets = {}
    for video in videos:
        targets = (
            (output_path(video, args.target_language, args.output_mode),)
            if video.suffix.lower() == ".srt"
            else (
                output_path(video, args.target_language, args.output_mode),
                source_path(video, args.source_language),
            )
        )
        for target in targets:
            key = str(target.resolve()).casefold()
            if key in output_targets:
                ap.error(f"multiple inputs would write the same output: {output_targets[key]} and {video}")
            output_targets[key] = video

    progress_root = inp if inp.is_dir() else inp.parent
    state_path = progress_root / ".autosub_state.json"
    log_path = None if args.no_progress_log else (progress_root / ".autosub_progress.jsonl")
    checkpoint_dir = progress_root / ".autosub_checkpoints"

    if args.dry_run:
        sys.exit(run_dry_run(videos, args, script_dir, state_path, log_path, checkpoint_dir))

    lock_dirs = [progress_root] + [video.parent for video in videos]
    try:
        with batch_locks(lock_dirs):
            if args.translation_provider == "colab_hymt":
                scheduler = BatchColabScheduler(videos, args, script_dir, state_path, log_path, checkpoint_dir)
            else:
                scheduler = CloudTurboColabScheduler(videos, args, script_dir, state_path, log_path, checkpoint_dir)
            code = scheduler.run()
    except (OSError, RuntimeError) as exc:
        common.Log.error(redact(exc))
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()

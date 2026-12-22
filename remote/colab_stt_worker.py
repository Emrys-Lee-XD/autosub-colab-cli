#!/usr/bin/env python3
"""Self-contained Colab Whisper STT worker (batch & resident single-job modes)."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import site
import subprocess
import sys
import time
import uuid
from pathlib import Path

CONSERVATIVE_HALLUCINATION_PHRASES = {
    "Subtitles by",
    "Thank you for watching",
    "Amara.org",
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "字幕制作",
    "字幕提供",
    "字幕翻译提供",
    "字幕制作提供",
    "谢谢观看",
    "感谢观看",
    "请点赞",
    "请订阅",
}

AGGRESSIVE_HALLUCINATION_PHRASES = [
    "Subtitles by", "字幕制作", "未经作者授权", "点赞", "订阅", "Subscribe",
    "Thank you for watching", "观看更多视频", "Amara.org", "MBC", "TBS",
    "ご視聴ありがとうございました", "チャンネル登録", "高評価", "字幕提供",
    "字幕协力", "字幕翻译", "字幕制作协力", "字幕制作提供", "谢谢观看",
    "请点赞", "请订阅", "感谢观看", "更多视频", "字幕由", "字幕翻译提供",
    "下期见", "敬请期待",
]


def _normalized_phrase(text: str) -> str:
    return text.strip().strip("。.!！?？…・-—~～").casefold()


CONSERVATIVE_NORMALIZED_PHRASES = frozenset(
    _normalized_phrase(item) for item in CONSERVATIVE_HALLUCINATION_PHRASES
)


def is_hallucination(text: str, mode: str = "off") -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if mode == "off":
        return False
    if _normalized_phrase(stripped) in CONSERVATIVE_NORMALIZED_PHRASES:
        return True
    if mode != "aggressive":
        return False
    lowered = stripped.casefold()
    if any(word.casefold() in lowered for word in AGGRESSIVE_HALLUCINATION_PHRASES):
        return True
    if (stripped.startswith("(") and stripped.endswith(")")) or (
        stripped.startswith("（") and stripped.endswith("）")
    ) or (stripped.startswith("[") and stripped.endswith("]")):
        return True
    return False


def is_near_duplicate(previous: dict, text: str, start: float, window_seconds: float) -> bool:
    if not previous or previous.get("text", "").strip() != text.strip():
        return False
    return start <= float(previous.get("end", 0.0)) + window_seconds


def format_timestamp(seconds: float) -> str:
    total_millis = max(0, int(round(seconds * 1000)))
    whole_seconds, millis = divmod(total_millis, 1000)
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    secs = whole_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_srt(segments: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            idx = 1
            for seg in segments:
                text = seg["text"].strip()
                if not text:
                    continue
                fh.write(f"{idx}\n{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n{text}\n\n")
                idx += 1
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def wait_for_file(path: Path, *, expected_sha256: str = "", expected_size: int = 0, timeout: float = 300) -> Path:
    deadline = time.monotonic() + max(1.0, float(timeout))
    last_size = -1
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                size = path.stat().st_size
                if expected_sha256:
                    if file_sha256(path) == expected_sha256:
                        return path
                elif expected_size > 0:
                    if size == expected_size:
                        return path
                elif size > 0 and size == last_size:
                    return path
                last_size = size
            except OSError:
                pass
        time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for synced file: {path}")


def patch_pyav_metadata_errors() -> None:
    """PyAV 19+ removed `metadata_errors` from `av.open`, which faster-whisper still passes."""
    try:
        import av
    except ImportError:
        return
    orig_open = getattr(av, "open", None)
    if orig_open is None or getattr(orig_open, "_autosub_patched", False):
        return
    try:
        params = inspect.signature(orig_open).parameters
        if "metadata_errors" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return
    except (TypeError, ValueError):
        return

    def _compat_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return orig_open(*args, **kwargs)

    _compat_open._autosub_patched = True
    av.open = _compat_open
    print("[colab-stt] Applied PyAV metadata_errors compatibility shim.", flush=True)


def ensure_faster_whisper(include_cuda12: bool = False):
    pkgs: list[str] = []
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        pkgs.append("faster-whisper")
    if include_cuda12:
        need_cu12 = False
        try:
            import ctranslate2
            need_cu12 = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            need_cu12 = False
        if need_cu12:
            cu12_dirs = _find_cu12_lib_dirs()
            if not (_has_lib(cu12_dirs, "libcublas.so.12") and _has_lib(cu12_dirs, "libcudnn.so.9")):
                pkgs.extend(["nvidia-cublas-cu12", "nvidia-cudnn-cu12"])
    if not pkgs:
        return
    print(f"[colab-stt] Installing {', '.join(pkgs)}...", flush=True)
    installer = shutil.which("uv")
    if installer:
        cmd = [installer, "pip", "install", "--system", *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", *pkgs]
    subprocess.run(cmd, check=True)


def detect_device_and_compute(requested_compute: str) -> tuple[str, str]:
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    device = "cuda" if has_cuda else "cpu"
    compute_type = requested_compute or "default"
    if device == "cpu" and compute_type in ("default", "float16"):
        compute_type = "int8"
    elif device == "cuda" and compute_type == "default":
        compute_type = "float16"
    return device, compute_type


def _find_cu12_lib_dirs() -> list[str]:
    dirs: list[str] = []
    for sp in site.getsitepackages():
        for sub in ("nvidia/cublas/lib", "nvidia/cudnn/lib", "nvidia/cuda_runtime/lib"):
            cand = Path(sp) / sub
            if cand.is_dir() and str(cand) not in dirs:
                dirs.append(str(cand))
    return dirs


def _has_lib(dirs: list[str], filename: str) -> bool:
    return any((Path(d) / filename).exists() for d in dirs)


def ensure_cuda12_runtime() -> None:
    """Register CUDA 12 cuBLAS/cuDNN libraries required by ctranslate2 on Colab CUDA 13."""
    import ctranslate2

    if ctranslate2.get_cuda_device_count() <= 0:
        return
    cu12_dirs = _find_cu12_lib_dirs()
    if not (_has_lib(cu12_dirs, "libcublas.so.12") and _has_lib(cu12_dirs, "libcudnn.so.9")):
        print("[colab-stt] Installing CUDA 12 runtime libs (nvidia-cublas-cu12, nvidia-cudnn-cu12)...", flush=True)
        installer = shutil.which("uv")
        if installer:
            cmd = [installer, "pip", "install", "--system", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
        subprocess.run(cmd, check=True)
        cu12_dirs = _find_cu12_lib_dirs()
    if cu12_dirs:
        try:
            Path("/etc/ld.so.conf.d/colab-cu12.conf").write_text("\n".join(cu12_dirs) + "\n", encoding="utf-8")
            subprocess.run(["ldconfig"], check=False)
        except OSError:
            pass
        cur_ld = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
        os.environ["LD_LIBRARY_PATH"] = ":".join(cu12_dirs + [p for p in cur_ld if p not in cu12_dirs])
    try:
        ctypes.CDLL("libcublas.so.12")
        ctypes.CDLL("libcudnn.so.9")
        print("[colab-stt] CUDA 12 runtime libs OK: libcublas.so.12, libcudnn.so.9", flush=True)
    except OSError as exc:
        print(f"[colab-stt] Warning: CUDA 12 preload note: {exc}", flush=True)


def get_or_load_whisper(model_size: str, compute_type: str):
    hf_home = os.environ.get("AUTOSUB_HF_HOME", "").strip()
    if hf_home:
        Path(hf_home).mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = hf_home
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    state = globals().get("_AUTOSUB_WHISPER_STATE")
    device, resolved_compute = detect_device_and_compute(compute_type)
    key = (model_size, device, resolved_compute)
    if isinstance(state, dict) and state.get("key") == key and state.get("model") is not None:
        print(f"[colab-stt] Reusing resident Whisper model {model_size} ({device}/{resolved_compute})", flush=True)
        return state["model"]

    unload_whisper()
    ensure_faster_whisper(include_cuda12=(device == "cuda"))
    patch_pyav_metadata_errors()
    if device == "cuda":
        ensure_cuda12_runtime()
    from faster_whisper import WhisperModel

    print(f"[colab-stt] Loading Whisper model {model_size} on {device} ({resolved_compute})...", flush=True)
    t0 = time.monotonic()
    model = WhisperModel(model_size, device=device, compute_type=resolved_compute)
    globals()["_AUTOSUB_WHISPER_STATE"] = {"key": key, "model": model}
    print(f"[colab-stt] Whisper loaded in {time.monotonic() - t0:.1f}s", flush=True)
    return model


def unload_whisper():
    state = globals().pop("_AUTOSUB_WHISPER_STATE", None)
    if state is not None:
        state.clear()
        del state
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    print("[colab-stt] Whisper unloaded and CUDA cache cleared.", flush=True)


def transcribe_job(model, batch_dir: Path, job: dict, config: dict, sync_timeout: float) -> dict:
    job_id = job["job_id"]
    audio_path = batch_dir / job["audio_rel"]
    out_srt = batch_dir / job["source_rel"]
    status_path = batch_dir / job["stt_status_rel"]

    try:
        wait_for_file(
            audio_path,
            expected_sha256=job.get("audio_sha256", ""),
            expected_size=int(job.get("audio_size", 0) or 0),
            timeout=sync_timeout,
        )
        max_speech_sec = float(config.get("vad_max_speech_seconds", 15.0))
        speech_pad_ms = int(config.get("vad_speech_pad_ms", 250))
        vad_threshold = float(config.get("vad_threshold", 0.25))
        options = dict(
            vad_filter=True,
            vad_parameters=dict(
                threshold=vad_threshold,
                min_speech_duration_ms=200,
                min_silence_duration_ms=350,
                speech_pad_ms=speech_pad_ms,
                max_speech_duration_s=max_speech_sec,
            ),
            beam_size=5,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        source_language = config.get("source_language", "auto")
        if source_language != "auto":
            options["language"] = source_language.split("-", 1)[0]
        if config.get("initial_prompt"):
            options["initial_prompt"] = config["initial_prompt"]

        print(f"[colab-stt] Transcribing {job.get('name', job_id)}...", flush=True)
        t0 = time.monotonic()
        segments, info = model.transcribe(str(audio_path), **options)
        results = []
        hallucinations = duplicates = long_segments = 0
        last_report = 0.0
        h_filter = config.get("hallucination_filter", "off")
        dedupe_win = float(config.get("dedupe_window_seconds", 0.1))

        for index, seg in enumerate(segments):
            text = seg.text.strip()
            if is_hallucination(text, h_filter):
                hallucinations += 1
                continue
            start = float(seg.start)
            end = float(seg.end)
            if end <= start:
                end = start + 0.5
            if (end - start) > max_speech_sec + 5.0:
                long_segments += 1
                end = start + max_speech_sec
            if results and is_near_duplicate(results[-1], text, start, dedupe_win):
                duplicates += 1
                continue
            results.append({"start": start, "end": end, "text": text})
            now = time.monotonic()
            if now - last_report >= 5.0 and getattr(info, "duration", 0):
                pct = min(100, int(end * 100 / info.duration))
                print(f"[colab-stt]   {job.get('name', job_id)}: {end:.1f}s / {info.duration:.1f}s ({pct}%)", flush=True)
                last_report = now
            if index % 50 == 0:
                gc.collect()

        write_srt(results, out_srt)
        srt_sha = file_sha256(out_srt)
        status = "ok" if results else "no_text"
        payload = {
            "status": status,
            "job_id": job_id,
            "source_rel": job["source_rel"],
            "sha256": srt_sha,
            "size": out_srt.stat().st_size,
            "segments": len(results),
            "language": getattr(info, "language", source_language),
            "duration": getattr(info, "duration", 0.0),
            "hallucinations": hallucinations,
            "duplicates": duplicates,
            "long_segments_capped": long_segments,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        atomic_write_json(status_path, payload)
        print(
            f"[colab-stt] Done {job.get('name', job_id)}: status={status}, segments={len(results)}, "
            f"lang={payload['language']}, capped={long_segments}, elapsed={payload['elapsed_seconds']}s",
            flush=True,
        )
        return payload
    except Exception as exc:
        err_payload = {"status": "error", "job_id": job_id, "error": str(exc)}
        atomic_write_json(status_path, err_payload)
        print(f"[colab-stt] Failed {job.get('name', job_id)}: {exc}", flush=True)
        return err_payload


def main():
    mode = os.environ.get("AUTOSUB_STT_MODE", "batch").strip()
    if mode == "unload":
        unload_whisper()
        return

    batch_dir = Path(os.environ["AUTOSUB_BATCH_DIR"])
    sync_timeout = float(os.environ.get("AUTOSUB_DRIVE_SYNC_TIMEOUT", "300"))

    if mode == "single":
        payload = json.loads(os.environ["AUTOSUB_JOB_JSON"])
        config = payload["config"]
        job = payload["job"]
        model = get_or_load_whisper(config["whisper_model"], config.get("compute_type", "float16"))
        result = transcribe_job(model, batch_dir, job, config, sync_timeout)
        if result["status"] == "error":
            sys.exit(1)
        return

    manifest_path = Path(os.environ.get("AUTOSUB_MANIFEST", str(batch_dir / "manifest.json")))
    wait_for_file(manifest_path, timeout=sync_timeout)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["stt_config"]
    jobs = manifest.get("stt_jobs", [])
    if not jobs:
        print("[colab-stt] No STT jobs in manifest.", flush=True)
        return

    model = get_or_load_whisper(config["whisper_model"], config.get("compute_type", "float16"))
    failures = 0
    total = len(jobs)
    try:
        for idx, job in enumerate(jobs, 1):
            print(f"[colab-stt] === Job {idx}/{total}: {job.get('name', job['job_id'])} ===", flush=True)
            res = transcribe_job(model, batch_dir, job, config, sync_timeout)
            if res["status"] == "error":
                failures += 1
    finally:
        if os.environ.get("AUTOSUB_KEEP_WHISPER", "0") != "1":
            unload_whisper()

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Batch-phased (Hy-MT3-7B) and Turbo (Cloud API) Colab schedulers."""
from __future__ import annotations

import json
import os
import queue
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import audio_extract
import common
from colab_runner import ColabIdleTimeoutError, ColabRunner, colab_session
from job import ColabJob
from language_config import hymt_language_name, language_label
from process_utils import StageError, run_captured
from task_state import StateStore
from translation_config import redact
from transport import create_transport

TERMINAL_PHASES = {"complete", "no_text", "failed"}


def parse_glossary(raw: str) -> list[list[str]]:
    """Parse 'A=B,C=D' string or JSON/text glossary file into [[src, dst], ...]."""
    raw = str(raw or "").strip()
    if not raw:
        return []
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        text = candidate.read_text(encoding="utf-8-sig").strip()
        if candidate.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, dict):
                return [[str(k).strip(), str(v).strip()] for k, v in data.items() if str(k).strip() and str(v).strip()]
            raise ValueError("Glossary JSON must be an object mapping source -> target")
        pairs = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            src, dst = line.split("=", 1)
            if src.strip() and dst.strip():
                pairs.append([src.strip(), dst.strip()])
        return pairs
    pairs = []
    for item in raw.replace(";", ",").split(","):
        if "=" in item:
            src, dst = item.split("=", 1)
            if src.strip() and dst.strip():
                pairs.append([src.strip(), dst.strip()])
    return pairs


def _build_stt_config(args) -> dict:
    return {
        "whisper_model": args.whisper_model,
        "compute_type": args.compute_type,
        "source_language": args.source_language,
        "hallucination_filter": args.hallucination_filter,
        "dedupe_window_seconds": float(args.dedupe_window_seconds),
        "vad_threshold": float(getattr(args, "vad_threshold", 0.25)),
        "vad_max_speech_seconds": float(getattr(args, "vad_max_speech_seconds", 15.0)),
        "vad_speech_pad_ms": int(getattr(args, "vad_speech_pad_ms", 250)),
        "initial_prompt": args.initial_prompt,
    }


def _build_jobs(videos, args, script_dir, store, checkpoint_dir):
    jobs = []
    initial_failures = 0
    for video in videos:
        try:
            jobs.append(ColabJob(video, args, script_dir, store, checkpoint_dir))
        except Exception as exc:
            initial_failures += 1
            msg = str(redact(exc))
            store.update(video, status="failed", stage="preflight", error=msg)
            common.Log.error(f"Preflight failed for {video}: {msg}")
    return jobs, initial_failures


class BatchColabScheduler:
    """
    Phased execution for Colab local LLM translation (e.g. Hy-MT3-7B):
      Phase 1: Local FFmpeg extract all pending videos
      Phase 2: Upload all pending audio + existing source SRTs + manifest
      Phase 3: Colab STT batch (Whisper resident) -> download & commit all source SRTs -> unload Whisper
      Phase 4: Colab Hy-MT3 batch (load Hy-MT3 once) -> translate all source_ready jobs -> unload LLM
      Phase 5: Download translated SRTs -> validate & place beside local videos -> cleanup Drive & local temp
    """

    def __init__(
        self,
        videos,
        args,
        script_dir,
        state_path,
        log_path,
        checkpoint_dir,
        *,
        runner: ColabRunner | None = None,
        transport_factory=create_transport,
    ):
        self.args = args
        self.script_dir = Path(script_dir)
        self.store = StateStore(state_path, log_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.runner = runner or ColabRunner(
            colab_cmd=getattr(args, "colab_cmd", ""),
            wsl_distro=getattr(args, "wsl_distro", ""),
        )
        self.batch_id = f"autosub_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.transport_factory = transport_factory
        self.jobs, self.initial_failures = _build_jobs(videos, args, self.script_dir, self.store, self.checkpoint_dir)

    def _session_name(self):
        explicit = str(getattr(self.args, "session_name", "") or "").strip()
        return explicit or f"autosub-{self.batch_id[-6:]}"

    def _stt_config(self):
        return _build_stt_config(self.args)

    def _hymt_config(self):
        return {
            "model": self.args.model,
            "hymt_backend": getattr(self.args, "hymt_backend", "transformers"),
            "hymt_quantization": getattr(self.args, "hymt_quantization", "auto"),
            "hymt_batch": int(getattr(self.args, "hymt_batch", 24)),
            "hymt_context_window": int(getattr(self.args, "hymt_context_window", 2)),
            "hymt_glossary": parse_glossary(getattr(self.args, "hymt_glossary", "")),
            "hymt_max_new_tokens": int(getattr(self.args, "hymt_max_new_tokens", 4096)),
            "hymt_temperature": float(getattr(self.args, "hymt_temperature", 0.3)),
            "source_language": self.args.source_language,
            "target_language": self.args.target_language,
            "source_language_name": "auto" if self.args.source_language == "auto" else hymt_language_name(self.args.source_language),
            "target_language_name": hymt_language_name(self.args.target_language),
            "output_mode": self.args.output_mode,
        }

    def _hf_token(self) -> str:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token and self.jobs:
            try:
                token = str(self.jobs[0].translation.api_key() or "").strip()
            except Exception:
                token = ""
        return token

    @staticmethod
    def _chunk(items: list, size: int) -> list[list]:
        if size <= 0 or len(items) <= size:
            return [items] if items else []
        return [items[i:i + size] for i in range(0, len(items), size)]

    def _scratch_root(self) -> Path:
        root = getattr(self.runner, "scratch_dir", None)
        path = Path(root) if root else Path(tempfile.gettempdir()) / "autosub-colab-scripts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _begin_extract_wave(self, wave_jobs: list[ColabJob]) -> tuple[list[ColabJob], list[ColabJob]]:
        already_ready: list[ColabJob] = []
        to_run: list[ColabJob] = []
        for job in wave_jobs:
            try:
                job.start()
                if job.phase == "audio_ready":
                    already_ready.append(job)
                    continue
                if job.phase != "pending":
                    continue
                assert job.work_dir and job.audio_file and job.audio_proof
                job.audio_proof.unlink(missing_ok=True)
                job.phase = "extracting"
                job.save(status="running", stage="extracting", audio_attempt=job.audio_identity())
                to_run.append(job)
            except Exception as exc:
                job.fail(exc)
                common.Log.error(f"Audio extraction prep failed ({job.inp.name}): {redact(exc)}")
        return already_ready, to_run

    @staticmethod
    def _extract_worker(job: ColabJob) -> Path:
        assert job.work_dir and job.audio_file and job.audio_proof
        extracted = audio_extract.extract_audio(
            job.inp,
            job.work_dir,
            audio_format=job.audio_format,
            target_name=job.audio_file.name,
            downmix=getattr(job.args, "downmix", "auto"),
        )
        common.atomic_write_json(
            job.audio_proof,
            dict(identity=job.audio_identity(), size=extracted.stat().st_size),
        )
        return extracted

    @staticmethod
    def _finish_extract_futures(futures: list[tuple[ColabJob, object]]) -> list[ColabJob]:
        ready: list[ColabJob] = []
        for job, fut in futures:
            try:
                fut.result()
                job.commit_audio()
                ready.append(job)
            except Exception as exc:
                job.fail(exc)
                common.Log.error(f"Audio extraction failed ({job.inp.name}): {redact(exc)}")
        return ready

    def _save_metrics(self, metrics: dict) -> None:
        if getattr(self.args, "no_progress_log", False) or not self.store.path:
            return
        try:
            metrics_path = Path(self.store.path).parent / ".autosub_metrics.json"
            common.atomic_write_json(metrics_path, metrics)
        except OSError as exc:
            common.Log.warn(f"Could not write metrics summary: {exc}")

    def run(self) -> int:
        run_t0 = time.monotonic()
        active_jobs = [job for job in self.jobs if job.phase not in TERMINAL_PHASES]
        if not active_jobs:
            common.Log.info("All inputs already complete or verified no-text; skipping Colab.")
            return 1 if self.initial_failures else 0

        # Resolve locally cached translations before spinning up Colab if possible
        for job in list(active_jobs):
            if job.phase == "source_ready" and job.cached is not None:
                try:
                    job.prepare_translation()
                    assert job.output_tmp is not None
                    common.render_translations(
                        job.output_tmp,
                        job.original,
                        job.cached,
                        self.args.source_language,
                        self.args.target_language,
                        self.args.output_mode,
                        source_encoding=job.srt_encoding,
                    )
                    job.commit_output_from(job.output_tmp)
                except Exception as exc:
                    job.fail(exc)

        active_jobs = [job for job in self.jobs if job.phase not in TERMINAL_PHASES]
        if not active_jobs:
            failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
            return 1 if failed else 0

        wave_size = int(getattr(self.args, "wave_size", 20))
        extract_workers = max(1, min(8, int(getattr(self.args, "extract_workers", 3))))
        stt_idle_timeout = float(getattr(self.args, "stt_idle_timeout_seconds", 480)) or None
        hymt_idle_timeout = float(getattr(self.args, "translate_idle_timeout_seconds", 900)) or None
        max_vm_restarts = max(0, int(getattr(self.args, "max_vm_restarts", 2)))
        gpu_fallback = str(getattr(self.args, "gpu_fallback", "") or "")
        provision_retries = int(getattr(self.args, "gpu_provision_retries", 2))
        sync_timeout = str(getattr(self.args, "drive_sync_timeout", 300))
        hf_cache_dir = str(getattr(self.args, "hf_cache_dir", "") or "").strip()
        hf_token = self._hf_token()
        stt_script = self.script_dir / "remote" / "colab_stt_worker.py"
        hymt_script = self.script_dir / "remote" / "colab_hymt_worker.py"

        pending_jobs = [job for job in active_jobs if job.phase == "pending"]
        already_audio = [job for job in active_jobs if job.phase == "audio_ready"]
        pre_source_jobs = [job for job in active_jobs if job.phase == "source_ready"]
        pending_waves = self._chunk(pending_jobs, wave_size)

        metrics = {
            "batch_id": self.batch_id,
            "gpu_requested": self.args.gpu,
            "gpu_fallback": gpu_fallback,
            "gpu_allocated": "",
            "wave_size": wave_size,
            "extract_workers": extract_workers,
            "total_jobs": len(self.jobs),
            "extract_seconds": 0.0,
            "transfer_seconds": 0.0,
            "stt_seconds": 0.0,
            "hymt_seconds": 0.0,
            "wall_seconds": 0.0,
            "stt_waves": 0,
            "hymt_waves": 0,
            "vm_restarts": 0,
        }

        def _extract_wave_submit(pool: ThreadPoolExecutor, wave_jobs: list[ColabJob]):
            reused_ready, started_jobs = self._begin_extract_wave(wave_jobs)
            if reused_ready:
                common.Log.info(f"Reusing {len(reused_ready)} cached local audio file(s).")
            futs: list[tuple[ColabJob, object]] = []
            for idx, job in enumerate(started_jobs, 1):
                common.Log.info(f"[{idx}/{len(started_jobs)}] Extracting audio: {job.inp.name}")
                futs.append((job, pool.submit(self._extract_worker, job)))
            return reused_ready, futs

        # Phase 1: Extract Wave 1 (plus any already_audio jobs) before spinning up Colab
        t_ext0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=extract_workers) as extract_pool:
            first_ready: list[ColabJob] = list(already_audio)
            next_wave_idx = 0
            if pending_waves:
                first_wave = pending_waves[0]
                next_wave_idx = 1
                common.Log.step(
                    f"Phase 1/5: Local Audio Extraction "
                    f"({len(first_wave)} videos, wave 1/{len(pending_waves)}, workers={extract_workers})"
                )
                reused, futs = _extract_wave_submit(extract_pool, first_wave)
                first_ready.extend(reused)
                first_ready.extend(self._finish_extract_futures(futs))
            metrics["extract_seconds"] += time.monotonic() - t_ext0

            if not first_ready and not pre_source_jobs and next_wave_idx >= len(pending_waves):
                return 1

            # Build initial queue of STT waves; remaining pending_waves prefetch in background during STT
            ready_stt_waves: list[list[ColabJob]] = self._chunk(first_ready, wave_size)
            bg_reused: list[ColabJob] = []
            bg_futures: list[tuple[ColabJob, object]] = []
            bg_pending_wave_idx = next_wave_idx
            uploaded_source_jobs: set[str] = set()

            def _kick_prefetch():
                nonlocal bg_pending_wave_idx, bg_reused, bg_futures
                if not bg_futures and not bg_reused and bg_pending_wave_idx < len(pending_waves):
                    w = pending_waves[bg_pending_wave_idx]
                    bg_pending_wave_idx += 1
                    common.Log.info(
                        f"Prefetching next audio wave in background ({len(w)} videos, "
                        f"wave {bg_pending_wave_idx}/{len(pending_waves)})..."
                    )
                    bg_reused, bg_futures = _extract_wave_submit(extract_pool, w)

            transport = self.transport_factory(self.args, self.runner, self.batch_id)
            try:
                common.Log.step(
                    f"Phase 2/5: Staging files via {transport.name} "
                    f"(audio={sum(len(w) for w in ready_stt_waves)}, source_srt={len(pre_source_jobs)})"
                )
                # Pre-stage Wave 1 audio & any pre-existing SRTs before session creation
                t_tr0 = time.monotonic()
                initial_files: list[tuple[Path, str]] = []
                first_wave_jobs = ready_stt_waves[0] if ready_stt_waves else []
                stt_manifest_entries = []
                for job in first_wave_jobs:
                    assert job.audio_file is not None
                    rel = f"audio/{job.job_id}.stt.{job.audio_format}"
                    initial_files.append((job.audio_file, rel))
                for job in pre_source_jobs:
                    rel = f"source/{job.job_id}.source.srt"
                    initial_files.append((job.original, rel))
                    uploaded_source_jobs.add(job.job_id)

                staged_meta = transport.upload_bundle(initial_files) if initial_files else {}
                for job in first_wave_jobs:
                    rel = f"audio/{job.job_id}.stt.{job.audio_format}"
                    meta = staged_meta[rel]
                    job.audio_upload_meta = meta
                    stt_manifest_entries.append({
                        "job_id": job.job_id,
                        "name": job.inp.name,
                        "audio_rel": rel,
                        "audio_sha256": meta["sha256"],
                        "audio_size": meta["size"],
                        "source_rel": f"source/{job.job_id}.source.srt",
                        "stt_status_rel": f"status/{job.job_id}.stt.json",
                    })
                for job in pre_source_jobs:
                    rel = f"source/{job.job_id}.source.srt"
                    job.source_upload_meta = staged_meta[rel]

                manifest = {
                    "batch_id": self.batch_id,
                    "stt_config": self._stt_config(),
                    "hymt_config": self._hymt_config(),
                    "stt_jobs": stt_manifest_entries,
                    "translate_jobs": [],
                }
                transport.upload_json(manifest, "manifest.json")
                metrics["transfer_seconds"] += time.monotonic() - t_tr0
                wave1_staged = True

                # Outer auto-recovery loop for hung/bad Colab VMs (ColabIdleTimeoutError)
                for vm_attempt in range(1 + max_vm_restarts):
                    if vm_attempt > 0:
                        metrics["vm_restarts"] += 1
                        uploaded_source_jobs.clear()
                        bg_reused.clear()
                        wave1_staged = False
                        common.Log.warn(
                            f"检测到 Colab 节点异常卡死，自动重开新实例恢复 ({vm_attempt}/{max_vm_restarts})..."
                        )
                        # Re-gather remaining unfinished audio_ready / source_ready jobs
                        rem_audio = [j for j in self.jobs if j.phase == "audio_ready"]
                        ready_stt_waves = self._chunk(rem_audio, wave_size)

                    session_name = self._session_name() if vm_attempt == 0 else f"{self._session_name()}-r{vm_attempt}"
                    try:
                        with colab_session(
                            self.runner,
                            session_name,
                            gpu=self.args.gpu,
                            gpu_fallback=gpu_fallback,
                            provision_retries=provision_retries,
                            high_mem=bool(getattr(self.args, "high_mem", False)),
                            keep_session=bool(getattr(self.args, "keep_session", False)),
                        ) as session:
                            metrics["gpu_allocated"] = getattr(self.runner, "last_allocated_gpu", "") or self.args.gpu
                            transport.prepare_remote(self.runner, session)

                            # Stage 1: Rolling STT waves (Whisper stays resident across waves)
                            wave_num = 0
                            while ready_stt_waves or bg_reused or bg_futures or bg_pending_wave_idx < len(pending_waves):
                                if not ready_stt_waves:
                                    if bg_reused or bg_futures:
                                        t_ew = time.monotonic()
                                        more_ready = list(bg_reused)
                                        bg_reused = []
                                        if bg_futures:
                                            more_ready.extend(self._finish_extract_futures(bg_futures))
                                            bg_futures = []
                                        metrics["extract_seconds"] += time.monotonic() - t_ew
                                        if more_ready:
                                            ready_stt_waves.extend(self._chunk(more_ready, wave_size))
                                    if not ready_stt_waves and bg_pending_wave_idx < len(pending_waves):
                                        w = pending_waves[bg_pending_wave_idx]
                                        bg_pending_wave_idx += 1
                                        t_ew = time.monotonic()
                                        reused, futs = _extract_wave_submit(extract_pool, w)
                                        more_ready = list(reused)
                                        more_ready.extend(self._finish_extract_futures(futs))
                                        metrics["extract_seconds"] += time.monotonic() - t_ew
                                        if more_ready:
                                            ready_stt_waves.extend(self._chunk(more_ready, wave_size))
                                    if not ready_stt_waves:
                                        break

                                current_wave = ready_stt_waves.pop(0)
                                wave_num += 1
                                _kick_prefetch()

                                has_more_stt = bool(ready_stt_waves or bg_reused or bg_futures or bg_pending_wave_idx < len(pending_waves))
                                # Upload audio & manifest for waves after the initially staged wave
                                if wave_num == 1 and wave1_staged:
                                    pass
                                else:
                                    t_tr = time.monotonic()
                                    up_files = [
                                        (j.audio_file, f"audio/{j.job_id}.stt.{j.audio_format}")
                                        for j in current_wave
                                        if j.audio_file is not None
                                    ]
                                    metas = transport.upload_bundle(up_files) if up_files else {}
                                    entries = []
                                    for j in current_wave:
                                        rel = f"audio/{j.job_id}.stt.{j.audio_format}"
                                        m = metas[rel]
                                        j.audio_upload_meta = m
                                        entries.append({
                                            "job_id": j.job_id,
                                            "name": j.inp.name,
                                            "audio_rel": rel,
                                            "audio_sha256": m["sha256"],
                                            "audio_size": m["size"],
                                            "source_rel": f"source/{j.job_id}.source.srt",
                                            "stt_status_rel": f"status/{j.job_id}.stt.json",
                                        })
                                    manifest["stt_jobs"] = entries
                                    manifest["translate_jobs"] = []
                                    transport.upload_bundle([], json_items=[(manifest, "manifest.json")])
                                    metrics["transfer_seconds"] += time.monotonic() - t_tr

                                total_stt_waves_label = f" (wave {wave_num})" if (wave_num > 1 or has_more_stt) else ""
                                common.Log.step(
                                    f"Phase 3/5: Colab Batch Speech-to-Text ({len(current_wave)} files){total_stt_waves_label}"
                                )
                                stt_env = {
                                    "AUTOSUB_STT_MODE": "batch",
                                    "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                                    "AUTOSUB_MANIFEST": transport.remote_path("manifest.json"),
                                    "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
                                    "AUTOSUB_KEEP_WHISPER": "1" if has_more_stt else "0",
                                }
                                if hf_cache_dir:
                                    stt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
                                if hf_token:
                                    stt_env["HF_TOKEN"] = hf_token

                                t_stt = time.monotonic()
                                try:
                                    self.runner.exec_script(
                                        session,
                                        stt_script,
                                        env=stt_env,
                                        exec_timeout=float(getattr(self.args, "colab_stt_timeout_seconds", 0)),
                                        idle_timeout=stt_idle_timeout,
                                    )
                                except ColabIdleTimeoutError:
                                    metrics["stt_seconds"] += time.monotonic() - t_stt
                                    raise
                                except Exception as exc:
                                    common.Log.warn(
                                        f"Colab STT batch reported error (checking per-job statuses): {redact(exc)}"
                                    )
                                metrics["stt_seconds"] += time.monotonic() - t_stt
                                metrics["stt_waves"] += 1

                                # Pull all STT statuses + source SRTs in one bundle and delete remote audio
                                t_dl = time.monotonic()
                                dl_rels = []
                                del_rels = []
                                for j in current_wave:
                                    dl_rels.append(f"status/{j.job_id}.stt.json")
                                    dl_rels.append(f"source/{j.job_id}.source.srt")
                                    if not getattr(self.args, "keep_remote", False):
                                        del_rels.append(f"audio/{j.job_id}.stt.{j.audio_format}")
                                dl_dir = self._scratch_root() / f"stt_dl_{uuid.uuid4().hex}"
                                try:
                                    fetched = transport.download_bundle(dl_rels, dl_dir, delete_remote=del_rels, timeout=300)
                                    metrics["transfer_seconds"] += time.monotonic() - t_dl
                                    for j in current_wave:
                                        st_path = fetched.get(f"status/{j.job_id}.stt.json")
                                        st = json.loads(st_path.read_text(encoding="utf-8")) if st_path and st_path.is_file() else None
                                        if not isinstance(st, dict) or st.get("status") == "error":
                                            err = (st or {}).get("error", "Colab STT did not produce a status file")
                                            j.fail(err)
                                            continue
                                        src_local = fetched.get(st.get("source_rel", f"source/{j.job_id}.source.srt"))
                                        if src_local is None or not src_local.is_file():
                                            j.fail(f"Downloaded source SRT missing: {st.get('source_rel')}")
                                            continue
                                        if st.get("sha256") and common.file_sha256(src_local) != st["sha256"]:
                                            j.fail(f"SHA-256 mismatch on source SRT: {st.get('source_rel')}")
                                            continue
                                        try:
                                            j.start()
                                            assert j.work_dir is not None
                                            dl_tmp = j.work_dir / f"{j.job_id}.remote.source.srt"
                                            shutil.copy2(src_local, dl_tmp)
                                            has_text = j.commit_source_from(dl_tmp)
                                            if has_text:
                                                j.source_upload_meta = {
                                                    "rel_path": st["source_rel"],
                                                    "sha256": st["sha256"],
                                                    "size": st["size"],
                                                }
                                                uploaded_source_jobs.add(j.job_id)
                                        except Exception as exc:
                                            j.fail(exc)
                                finally:
                                    shutil.rmtree(dl_dir, ignore_errors=True)

                            # Stage 2: Rolling Hy-MT3 waves (model stays resident across waves)
                            translate_jobs = [job for job in self.jobs if job.phase == "source_ready"]
                            if translate_jobs:
                                hymt_waves = self._chunk(translate_jobs, wave_size)
                                for w_idx, current_wave in enumerate(hymt_waves):
                                    has_more_hymt = w_idx < len(hymt_waves) - 1
                                    wave_label = f" (wave {w_idx + 1}/{len(hymt_waves)})" if len(hymt_waves) > 1 else ""
                                    common.Log.step(
                                        f"Phase 4/5: Colab Batch Translation ({self.args.model}, {len(current_wave)} subtitles){wave_label}"
                                    )
                                    t_tr = time.monotonic()
                                    reupload_files: list[tuple[Path, str]] = []
                                    translate_entries = []
                                    for job in current_wave:
                                        job.prepare_translation()
                                        if job.job_id not in uploaded_source_jobs:
                                            reupload_files.append((job.original, f"source/{job.job_id}.source.srt"))
                                    re_metas = transport.upload_bundle(reupload_files) if reupload_files else {}
                                    for job in current_wave:
                                        src_rel = f"source/{job.job_id}.source.srt"
                                        if src_rel in re_metas:
                                            job.source_upload_meta = re_metas[src_rel]
                                            uploaded_source_jobs.add(job.job_id)
                                        meta = job.source_upload_meta or {}
                                        translate_entries.append({
                                            "job_id": job.job_id,
                                            "name": job.inp.name,
                                            "source_rel": meta.get("rel_path", src_rel),
                                            "source_sha256": meta.get("sha256", job.source_hash),
                                            "source_size": meta.get("size", job.original.stat().st_size),
                                            "out_rel": f"out/{job.job_id}.translated.srt",
                                            "translate_status_rel": f"status/{job.job_id}.translate.json",
                                        })
                                    manifest["stt_jobs"] = []
                                    manifest["translate_jobs"] = translate_entries
                                    transport.upload_bundle([], json_items=[(manifest, "manifest.json")])
                                    metrics["transfer_seconds"] += time.monotonic() - t_tr

                                    hymt_env = {
                                        "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                                        "AUTOSUB_MANIFEST": transport.remote_path("manifest.json"),
                                        "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
                                        "AUTOSUB_KEEP_HYMT": "1" if has_more_hymt else "0",
                                    }
                                    if hf_cache_dir:
                                        hymt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
                                    if hf_token:
                                        hymt_env["HF_TOKEN"] = hf_token

                                    t_hm = time.monotonic()
                                    try:
                                        self.runner.exec_script(
                                            session,
                                            hymt_script,
                                            env=hymt_env,
                                            exec_timeout=float(getattr(self.args, "colab_translate_timeout_seconds", 0)),
                                            idle_timeout=hymt_idle_timeout,
                                        )
                                    except ColabIdleTimeoutError:
                                        metrics["hymt_seconds"] += time.monotonic() - t_hm
                                        raise
                                    except Exception as exc:
                                        common.Log.warn(
                                            f"Colab Hy-MT3 batch reported error (checking per-job statuses): {redact(exc)}"
                                        )
                                    metrics["hymt_seconds"] += time.monotonic() - t_hm
                                    metrics["hymt_waves"] += 1

                                    common.Log.step(f"Phase 5/5: Downloading & matching translated subtitles locally{wave_label}")
                                    t_dl = time.monotonic()
                                    dl_rels = []
                                    for j in current_wave:
                                        dl_rels.append(f"status/{j.job_id}.translate.json")
                                        dl_rels.append(f"out/{j.job_id}.translated.srt")
                                    dl_dir = self._scratch_root() / f"hymt_dl_{uuid.uuid4().hex}"
                                    try:
                                        fetched = transport.download_bundle(dl_rels, dl_dir, timeout=300)
                                        metrics["transfer_seconds"] += time.monotonic() - t_dl
                                        for j in current_wave:
                                            st_path = fetched.get(f"status/{j.job_id}.translate.json")
                                            st = json.loads(st_path.read_text(encoding="utf-8")) if st_path and st_path.is_file() else None
                                            if not isinstance(st, dict) or st.get("status") != "ok":
                                                err = (st or {}).get("error", "Colab Hy-MT3 did not produce a valid status")
                                                j.fail(err)
                                                continue
                                            out_local = fetched.get(st.get("out_rel", f"out/{j.job_id}.translated.srt"))
                                            if out_local is None or not out_local.is_file():
                                                j.fail(f"Downloaded translated SRT missing: {st.get('out_rel')}")
                                                continue
                                            if st.get("sha256") and common.file_sha256(out_local) != st["sha256"]:
                                                j.fail(f"SHA-256 mismatch on translated SRT: {st.get('out_rel')}")
                                                continue
                                            try:
                                                j.start()
                                                assert j.work_dir is not None
                                                dl_tmp = j.work_dir / f"{j.job_id}.remote.translated.srt"
                                                shutil.copy2(out_local, dl_tmp)
                                                j.commit_output_from(dl_tmp)
                                            except Exception as exc:
                                                j.fail(exc)
                                    finally:
                                        shutil.rmtree(dl_dir, ignore_errors=True)

                            if not getattr(self.args, "keep_remote", False):
                                common.Log.info("Cleaning up intermediate files on Drive/Colab...")
                                transport.cleanup_batch()
                        break  # Finished cleanly without VM hang
                    except ColabIdleTimeoutError as exc:
                        if vm_attempt >= max_vm_restarts:
                            common.Log.error(f"Colab 空闲超时且已达到最大自动重启次数 ({max_vm_restarts}): {exc}")
                            for j in self.jobs:
                                if j.phase not in TERMINAL_PHASES:
                                    j.fail(exc)
                            break
                        common.Log.warn(f"坏节点已被停止 ({exc})，准备重新分配 VM...")
            finally:
                # Drain any leftover background extraction futures cleanly before exiting pool
                if bg_futures:
                    self._finish_extract_futures(bg_futures)
                if not getattr(self.args, "keep_remote", False):
                    try:
                        transport.cleanup_batch()
                    except Exception:
                        pass

        metrics["wall_seconds"] = round(time.monotonic() - run_t0, 2)
        for key in ("extract_seconds", "transfer_seconds", "stt_seconds", "hymt_seconds"):
            metrics[key] = round(metrics[key], 2)
        failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
        completed = self.initial_failures + sum(job.phase in TERMINAL_PHASES for job in self.jobs)
        no_text = sum(job.phase == "no_text" for job in self.jobs)
        metrics.update(completed=completed, failed=failed, no_text=no_text)
        self._save_metrics(metrics)
        common.Log.info(
            f"Batch complete: total={len(self.jobs)}, completed={completed}, no_text={no_text}, failed={failed}, "
            f"gpu={metrics['gpu_allocated'] or self.args.gpu}, waves=stt:{metrics['stt_waves']}/hymt:{metrics['hymt_waves']}, "
            f"restarts={metrics['vm_restarts']}, wall={metrics['wall_seconds']}s"
        )
        return 1 if failed or completed < len(self.jobs) else 0


class CloudTurboColabScheduler:
    """
    Colab STT + Local Cloud API Translation (Gemini / OpenAI-compatible).
    In Turbo mode (--turbo, default ON):
      - Extract/Upload pool (bounded by --audio_prefetch) prepares upcoming audio files
      - Colab Resident Whisper worker transcribes consecutive files without model reload
      - Local Cloud API translation runs in parallel as soon as each source SRT arrives
    If no jobs require STT (e.g., all .srt inputs), translates locally without Colab.
    """

    def __init__(
        self,
        videos,
        args,
        script_dir,
        state_path,
        log_path,
        checkpoint_dir,
        *,
        runner: ColabRunner | None = None,
        transport_factory=create_transport,
        local_runner=run_captured,
    ):
        self.args = args
        self.script_dir = Path(script_dir)
        self.store = StateStore(state_path, log_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.runner = runner or ColabRunner(
            colab_cmd=getattr(args, "colab_cmd", ""),
            wsl_distro=getattr(args, "wsl_distro", ""),
        )
        self.batch_id = f"autosub_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.transport_factory = transport_factory
        self.local_runner = local_runner
        self.jobs, self.initial_failures = _build_jobs(videos, args, self.script_dir, self.store, self.checkpoint_dir)

    def _session_name(self):
        explicit = str(getattr(self.args, "session_name", "") or "").strip()
        return explicit or f"autosub-{self.batch_id[-6:]}"

    def _stt_config(self):
        return _build_stt_config(self.args)

    def _translate_one_local(self, job: ColabJob):
        def _log(line):
            common.Log.info(f"[translate · {job.inp.name}] {line}")

        def _runner(cmd, cwd=None, timeout_seconds=None):
            return self.local_runner(cmd, cwd=cwd, timeout_seconds=timeout_seconds, log=_log)

        job.translate_local_cloud(runner=_runner)
        job.commit_output_from()

    def _run_local_only(self) -> int:
        translate_jobs = [job for job in self.jobs if job.phase == "source_ready"]
        if not translate_jobs:
            return 1 if self.initial_failures else 0
        common.Log.step(f"Translating {len(translate_jobs)} subtitles locally via {translate_jobs[0].translation.label} (no Colab needed)")
        for idx, job in enumerate(translate_jobs, 1):
            common.Log.info(f"[{idx}/{len(translate_jobs)}] {job.inp.name}")
            try:
                self._translate_one_local(job)
            except Exception as exc:
                job.fail(exc)
                common.Log.error(f"Translation failed ({job.inp.name}): {redact(exc)}")
        failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
        return 1 if failed else 0

    def run(self) -> int:
        active = [job for job in self.jobs if job.phase not in TERMINAL_PHASES]
        if not active:
            common.Log.info("All inputs already complete or verified no-text; skipping.")
            return 1 if self.initial_failures else 0

        need_stt = [job for job in active if not job.is_srt and job.phase in ("pending", "audio_ready")]
        if not need_stt:
            return self._run_local_only()

        if not getattr(self.args, "turbo", True):
            return self._run_sequential_with_colab()

        return self._run_turbo_with_colab()

    def _run_sequential_with_colab(self) -> int:
        transport = self.transport_factory(self.args, self.runner, self.batch_id)
        stt_script = self.script_dir / "remote" / "colab_stt_worker.py"
        sync_timeout = str(getattr(self.args, "drive_sync_timeout", 300))

        try:
            with colab_session(
                self.runner,
                self._session_name(),
                gpu=self.args.gpu,
                high_mem=bool(getattr(self.args, "high_mem", False)),
                keep_session=bool(getattr(self.args, "keep_session", False)),
            ) as session:
                transport.prepare_remote(self.runner, session)
                for idx, job in enumerate(self.jobs, 1):
                    if job.phase in TERMINAL_PHASES:
                        continue
                    common.Log.step(f"[{idx}/{len(self.jobs)}] Sequential Colab+Cloud: {job.inp.name}")
                    try:
                        if job.phase in ("pending", "audio_ready"):
                            audio_path = job.extract_local_audio()
                            rel = f"audio/{job.job_id}.stt.{job.audio_format}"
                            meta = transport.upload_file(audio_path, rel)
                            payload = {
                                "config": self._stt_config(),
                                "job": {
                                    "job_id": job.job_id,
                                    "name": job.inp.name,
                                    "audio_rel": rel,
                                    "audio_sha256": meta["sha256"],
                                    "audio_size": meta["size"],
                                    "source_rel": f"source/{job.job_id}.source.srt",
                                    "stt_status_rel": f"status/{job.job_id}.stt.json",
                                },
                            }
                            stt_env = {
                                "AUTOSUB_STT_MODE": "single",
                                "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                                "AUTOSUB_JOB_JSON": json.dumps(payload, ensure_ascii=False),
                                "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
                            }
                            hf_cache_dir = str(getattr(self.args, "hf_cache_dir", "") or "").strip()
                            if hf_cache_dir:
                                stt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
                            self.runner.exec_script(
                                session,
                                stt_script,
                                env=stt_env,
                                exec_timeout=float(getattr(self.args, "colab_stt_timeout_seconds", 0)),
                            )
                            st = transport.read_remote_json(f"status/{job.job_id}.stt.json", timeout=30)
                            if not st or st.get("status") == "error":
                                raise RuntimeError((st or {}).get("error", "Colab STT failed"))
                            assert job.work_dir is not None
                            dl_tmp = job.work_dir / f"{job.job_id}.remote.source.srt"
                            transport.wait_and_download_file(st["source_rel"], dl_tmp, expected_sha256=st.get("sha256"))
                            has_text = job.commit_source_from(dl_tmp)
                            transport.delete_remote_file(rel)
                            if not has_text:
                                continue
                        if job.phase == "source_ready":
                            self._translate_one_local(job)
                    except Exception as exc:
                        job.fail(exc)
                        common.Log.error(f"Job failed ({job.inp.name}): {redact(exc)}")

                if not getattr(self.args, "keep_remote", False):
                    transport.cleanup_batch()
        finally:
            if not getattr(self.args, "keep_remote", False):
                try:
                    transport.cleanup_batch()
                except Exception:
                    pass

        failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
        return 1 if failed else 0

    def _run_turbo_with_colab(self) -> int:
        transport = self.transport_factory(self.args, self.runner, self.batch_id)
        stt_script = self.script_dir / "remote" / "colab_stt_worker.py"
        sync_timeout = str(getattr(self.args, "drive_sync_timeout", 300))
        prefetch = max(1, int(getattr(self.args, "audio_prefetch", 2)))

        events: queue.Queue = queue.Queue()
        extracting: ColabJob | None = None
        recognizing: ColabJob | None = None
        translating: ColabJob | None = None
        uploaded_ready: set[str] = set()
        stopping = False
        translate_blocked: str | None = None
        state_lock = threading.Lock()

        def _extract_and_upload(job: ColabJob, need_extract: bool):
            assert job.work_dir is not None and job.audio_file is not None and job.audio_proof is not None
            if need_extract:
                import audio_extract
                extracted = audio_extract.extract_audio(
                    job.inp,
                    job.work_dir,
                    audio_format=job.audio_format,
                    target_name=job.audio_file.name,
                )
                common.atomic_write_json(
                    job.audio_proof,
                    dict(identity=job.audio_identity(), size=extracted.stat().st_size),
                )
            rel = f"audio/{job.job_id}.stt.{job.audio_format}"
            meta = transport.upload_file(job.audio_file, rel)
            return meta

        def _colab_stt(session: str, job: ColabJob):
            meta = job.audio_upload_meta or {}
            rel = f"audio/{job.job_id}.stt.{job.audio_format}"
            payload = {
                "config": self._stt_config(),
                "job": {
                    "job_id": job.job_id,
                    "name": job.inp.name,
                    "audio_rel": rel,
                    "audio_sha256": meta.get("sha256", ""),
                    "audio_size": meta.get("size", 0),
                    "source_rel": f"source/{job.job_id}.source.srt",
                    "stt_status_rel": f"status/{job.job_id}.stt.json",
                },
            }
            stt_env = {
                "AUTOSUB_STT_MODE": "single",
                "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                "AUTOSUB_JOB_JSON": json.dumps(payload, ensure_ascii=False),
                "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
            }
            hf_cache_dir = str(getattr(self.args, "hf_cache_dir", "") or "").strip()
            if hf_cache_dir:
                stt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
            self.runner.exec_script(
                session,
                stt_script,
                env=stt_env,
                exec_timeout=float(getattr(self.args, "colab_stt_timeout_seconds", 0)),
            )
            st = transport.read_remote_json(f"status/{job.job_id}.stt.json", timeout=30)
            if not st or st.get("status") == "error":
                raise RuntimeError((st or {}).get("error", "Colab STT did not produce status"))
            assert job.work_dir is not None
            dl_tmp = job.work_dir / f"{job.job_id}.remote.source.srt"
            transport.wait_and_download_file(st["source_rel"], dl_tmp, expected_sha256=st.get("sha256"))
            return dl_tmp, rel

        def _submit(pool, stage: str, job: ColabJob, fn):
            fut = pool.submit(fn)

            def _done(f):
                try:
                    res = f.result()
                    events.put(("ok", stage, job, res))
                except Exception as exc:
                    events.put(("err", stage, job, exc))

            fut.add_done_callback(_done)

        try:
            with colab_session(
                self.runner,
                self._session_name(),
                gpu=self.args.gpu,
                high_mem=bool(getattr(self.args, "high_mem", False)),
                keep_session=bool(getattr(self.args, "keep_session", False)),
            ) as session:
                transport.prepare_remote(self.runner, session)

                # Mark jobs that already had local audio_ready to upload if needed
                for job in self.jobs:
                    if job.phase == "audio_ready":
                        # Keep phase as pending only in scheduler sense? No, upload directly via _extract_and_upload
                        # because extract_local_audio() returns immediately if audio_ready!
                        pass

                with (
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="extract-upload") as extract_pool,
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="colab-stt") as stt_pool,
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-translate") as translate_pool,
                ):
                    common.Log.step(f"Turbo Pipeline Running (Colab Resident Whisper + Local {self.args.translation_provider})")
                    while True:
                        try:
                            if getattr(self.args, "stop_file", None) and self.args.stop_file.exists():
                                stopping = True

                            while True:
                                try:
                                    kind, stage, job, data = events.get_nowait()
                                except queue.Empty:
                                    break

                                if stage == "extract":
                                    extracting = None
                                    if kind == "ok":
                                        try:
                                            if job.phase == "pending":
                                                job.commit_audio()
                                            job.audio_upload_meta = data
                                            uploaded_ready.add(job.job_id)
                                            common.Log.info(f"[Turbo] Audio staged for Colab: {job.inp.name}")
                                        except Exception as exc:
                                            job.fail(exc)
                                    else:
                                        job.fail(data)
                                        common.Log.error(f"[Turbo] Extract/upload failed ({job.inp.name}): {redact(data)}")
                                elif stage == "stt":
                                    recognizing = None
                                    if kind == "ok":
                                        dl_tmp, audio_rel = data
                                        try:
                                            has_text = job.commit_source_from(dl_tmp)
                                            transport.delete_remote_file(audio_rel)
                                            common.Log.success(
                                                f"[Turbo] STT done ({job.inp.name}): "
                                                f"{'ready for translate' if has_text else 'no_text'}"
                                            )
                                        except Exception as exc:
                                            job.fail(exc)
                                    else:
                                        job.fail(data)
                                        common.Log.error(f"[Turbo] Colab STT failed ({job.inp.name}): {redact(data)}")
                                elif stage == "translate":
                                    translating = None
                                    if kind == "ok":
                                        try:
                                            job.commit_output_from()
                                        except Exception as exc:
                                            job.fail(exc)
                                    else:
                                        job.fail(data)
                                        code = getattr(data, "code", None)
                                        if code in (400, 401, 403, 404, 429):
                                            translate_blocked = str(redact(data))
                                        common.Log.error(f"[Turbo] Translate failed ({job.inp.name}): {redact(data)}")

                            if not stopping:
                                # 1. Dispatch Colab STT if idle and audio is uploaded
                                if recognizing is None:
                                    nxt = next(
                                        (j for j in self.jobs if j.phase == "audio_ready" and j.job_id in uploaded_ready),
                                        None,
                                    )
                                    if nxt is not None:
                                        recognizing = nxt
                                        _submit(stt_pool, "stt", nxt, lambda j=nxt: _colab_stt(session, j))

                                # 2. Dispatch local extract+upload if bounded prefetch allows
                                ahead = len(uploaded_ready) + (1 if extracting else 0) - sum(
                                    1 for j in self.jobs if j.job_id in uploaded_ready and j.phase not in ("pending", "audio_ready")
                                )
                                if extracting is None and ahead < prefetch:
                                    nxt = next(
                                        (j for j in self.jobs if j.phase in ("pending", "audio_ready") and j.job_id not in uploaded_ready),
                                        None,
                                    )
                                    if nxt is not None:
                                        try:
                                            nxt.start()
                                            need_extract = nxt.phase == "pending"
                                            if need_extract:
                                                assert nxt.audio_proof is not None
                                                nxt.audio_proof.unlink(missing_ok=True)
                                                nxt.save(status="running", stage="extracting", audio_attempt=nxt.audio_identity())
                                            extracting = nxt
                                            _submit(extract_pool, "extract", nxt, lambda j=nxt, ne=need_extract: _extract_and_upload(j, ne))
                                        except Exception as exc:
                                            nxt.fail(exc)
                                            common.Log.error(f"[Turbo] Extract setup failed ({nxt.inp.name}): {redact(exc)}")

                                # 3. Dispatch local cloud translation in parallel
                                if translating is None and not translate_blocked:
                                    nxt = next((j for j in self.jobs if j.phase == "source_ready"), None)
                                    if nxt is not None:
                                        try:
                                            nxt.prepare_translation()
                                            translating = nxt
                                            _submit(
                                                translate_pool,
                                                "translate",
                                                nxt,
                                                lambda j=nxt: self._translate_one_local_job(j),
                                            )
                                        except Exception as exc:
                                            nxt.fail(exc)
                                            common.Log.error(f"[Turbo] Translate setup failed ({nxt.inp.name}): {redact(exc)}")

                            active_workers = extracting or recognizing or translating
                            more_work = (not stopping) and (
                                any(j.phase in ("pending", "audio_ready") for j in self.jobs)
                                or (not translate_blocked and any(j.phase == "source_ready" for j in self.jobs))
                            )
                            if not active_workers and not more_work:
                                break

                            try:
                                first = events.get(timeout=0.1)
                                events.put(first)
                            except queue.Empty:
                                pass
                        except KeyboardInterrupt:
                            stopping = True
                            common.Log.warn("Interrupt received; waiting for in-flight stages to settle...")

                if not getattr(self.args, "keep_remote", False):
                    transport.cleanup_batch()
        finally:
            if not getattr(self.args, "keep_remote", False):
                try:
                    transport.cleanup_batch()
                except Exception:
                    pass

        failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
        completed = self.initial_failures + sum(job.phase in TERMINAL_PHASES for job in self.jobs)
        unfinished = len(self.jobs) - completed
        common.Log.info(f"Turbo finished: completed={completed}/{len(self.jobs)}, failed={failed}, pending={unfinished}")
        return 130 if stopping else (1 if failed or unfinished else 0)

    def _translate_one_local_job(self, job: ColabJob):
        def _log(line):
            common.Log.info(f"[translate · {job.inp.name}] {line}")

        def _runner(cmd, cwd=None, timeout_seconds=None):
            return self.local_runner(cmd, cwd=cwd, timeout_seconds=timeout_seconds, log=_log)

        job.translate_local_cloud(runner=_runner, prepared=True)

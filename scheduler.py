"""Batch-phased (Hy-MT3-7B) and Turbo (Cloud API) Colab schedulers."""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common
from colab_runner import ColabRunner, colab_session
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

    def run(self) -> int:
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

        # Phase 1: Local Audio Extraction for pending jobs
        need_extract = [job for job in active_jobs if job.phase == "pending"]
        if need_extract:
            common.Log.step(f"Phase 1/5: Local Audio Extraction ({len(need_extract)} videos)")
            for idx, job in enumerate(need_extract, 1):
                try:
                    common.Log.info(f"[{idx}/{len(need_extract)}] Extracting audio: {job.inp.name}")
                    job.extract_local_audio()
                except Exception as exc:
                    job.fail(exc)
                    common.Log.error(f"Audio extraction failed ({job.inp.name}): {redact(exc)}")

        stt_jobs_list = [job for job in self.jobs if job.phase == "audio_ready"]
        pre_source_jobs = [job for job in self.jobs if job.phase == "source_ready"]
        if not stt_jobs_list and not pre_source_jobs:
            return 1

        transport = self.transport_factory(self.args, self.runner, self.batch_id)
        try:
            # Phase 2: Upload audio and pre-existing source SRTs
            common.Log.step(
                f"Phase 2/5: Staging files via {transport.name} "
                f"(audio={len(stt_jobs_list)}, source_srt={len(pre_source_jobs)})"
            )
            stt_manifest_entries = []
            for job in stt_jobs_list:
                assert job.audio_file is not None
                rel = f"audio/{job.job_id}.stt.{job.audio_format}"
                meta = transport.upload_file(job.audio_file, rel)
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
                meta = transport.upload_file(job.original, rel)
                job.source_upload_meta = meta

            manifest = {
                "batch_id": self.batch_id,
                "stt_config": self._stt_config(),
                "hymt_config": self._hymt_config(),
                "stt_jobs": stt_manifest_entries,
                "translate_jobs": [],
            }
            transport.upload_json(manifest, "manifest.json")

            session_name = self._session_name()
            stt_script = self.script_dir / "remote" / "colab_stt_worker.py"
            hymt_script = self.script_dir / "remote" / "colab_hymt_worker.py"
            sync_timeout = str(getattr(self.args, "drive_sync_timeout", 300))

            with colab_session(
                self.runner,
                session_name,
                gpu=self.args.gpu,
                high_mem=bool(getattr(self.args, "high_mem", False)),
                keep_session=bool(getattr(self.args, "keep_session", False)),
            ) as session:
                transport.prepare_remote(self.runner, session)

                # Phase 3: Batch Whisper STT on Colab (if any audio jobs)
                if stt_jobs_list:
                    common.Log.step(f"Phase 3/5: Colab Batch Speech-to-Text ({len(stt_jobs_list)} files)")
                    stt_env = {
                        "AUTOSUB_STT_MODE": "batch",
                        "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                        "AUTOSUB_MANIFEST": transport.remote_path("manifest.json"),
                        "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
                    }
                    hf_cache_dir = str(getattr(self.args, "hf_cache_dir", "") or "").strip()
                    if hf_cache_dir:
                        stt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
                    try:
                        self.runner.exec_script(
                            session,
                            stt_script,
                            env=stt_env,
                            exec_timeout=float(getattr(self.args, "colab_stt_timeout_seconds", 0)),
                        )
                    except Exception as exc:
                        common.Log.warn(f"Colab STT batch reported error (checking per-job statuses): {redact(exc)}")

                    # Pull & commit all generated source SRTs immediately
                    for job in stt_jobs_list:
                        status_rel = f"status/{job.job_id}.stt.json"
                        st = transport.read_remote_json(status_rel, timeout=30)
                        if not st or st.get("status") == "error":
                            err = (st or {}).get("error", "Colab STT did not produce a status file")
                            job.fail(err)
                            continue
                        try:
                            job.start()
                            assert job.work_dir is not None
                            dl_tmp = job.work_dir / f"{job.job_id}.remote.source.srt"
                            transport.wait_and_download_file(
                                st["source_rel"],
                                dl_tmp,
                                expected_sha256=st.get("sha256"),
                            )
                            has_text = job.commit_source_from(dl_tmp)
                            if has_text:
                                job.source_upload_meta = {
                                    "rel_path": st["source_rel"],
                                    "sha256": st["sha256"],
                                    "size": st["size"],
                                }
                            if not getattr(self.args, "keep_remote", False):
                                transport.delete_remote_file(f"audio/{job.job_id}.stt.{job.audio_format}")
                        except Exception as exc:
                            job.fail(exc)

                # Phase 4: Batch Hy-MT3 Translation on Colab
                translate_jobs = [job for job in self.jobs if job.phase == "source_ready"]
                if translate_jobs:
                    common.Log.step(
                        f"Phase 4/5: Colab Batch Translation ({self.args.model}, {len(translate_jobs)} subtitles)"
                    )
                    translate_entries = []
                    for job in translate_jobs:
                        job.prepare_translation()
                        meta = job.source_upload_meta or {}
                        translate_entries.append({
                            "job_id": job.job_id,
                            "name": job.inp.name,
                            "source_rel": meta.get("rel_path", f"source/{job.job_id}.source.srt"),
                            "source_sha256": meta.get("sha256", job.source_hash),
                            "source_size": meta.get("size", job.original.stat().st_size),
                            "out_rel": f"out/{job.job_id}.translated.srt",
                            "translate_status_rel": f"status/{job.job_id}.translate.json",
                        })

                    manifest["translate_jobs"] = translate_entries
                    transport.upload_json(manifest, "manifest.json")

                    hymt_env = {
                        "AUTOSUB_BATCH_DIR": transport.remote_batch_dir,
                        "AUTOSUB_MANIFEST": transport.remote_path("manifest.json"),
                        "AUTOSUB_DRIVE_SYNC_TIMEOUT": sync_timeout,
                    }
                    hf_cache_dir = str(getattr(self.args, "hf_cache_dir", "") or "").strip()
                    if hf_cache_dir:
                        hymt_env["AUTOSUB_HF_HOME"] = hf_cache_dir
                    hf_token = self.jobs[0].translation.api_key() if self.jobs else ""
                    if hf_token:
                        hymt_env["HF_TOKEN"] = hf_token

                    try:
                        self.runner.exec_script(
                            session,
                            hymt_script,
                            env=hymt_env,
                            exec_timeout=float(getattr(self.args, "colab_translate_timeout_seconds", 0)),
                        )
                    except Exception as exc:
                        common.Log.warn(f"Colab Hy-MT3 batch reported error (checking per-job statuses): {redact(exc)}")

                    # Phase 5: Pull translated SRTs back and match to local videos
                    common.Log.step("Phase 5/5: Downloading & matching translated subtitles locally")
                    for job in translate_jobs:
                        status_rel = f"status/{job.job_id}.translate.json"
                        st = transport.read_remote_json(status_rel, timeout=30)
                        if not st or st.get("status") != "ok":
                            err = (st or {}).get("error", "Colab Hy-MT3 did not produce a valid status")
                            job.fail(err)
                            continue
                        try:
                            job.start()
                            assert job.work_dir is not None
                            dl_tmp = job.work_dir / f"{job.job_id}.remote.translated.srt"
                            transport.wait_and_download_file(
                                st["out_rel"],
                                dl_tmp,
                                expected_sha256=st.get("sha256"),
                            )
                            job.commit_output_from(dl_tmp)
                        except Exception as exc:
                            job.fail(exc)

                if not getattr(self.args, "keep_remote", False):
                    common.Log.info("Cleaning up intermediate files on Drive/Colab...")
                    transport.cleanup_batch()
        finally:
            if not getattr(self.args, "keep_remote", False):
                # Ensure local staging cleanup runs even if Colab session setup failed
                try:
                    transport.cleanup_batch()
                except Exception:
                    pass

        failed = self.initial_failures + sum(job.phase == "failed" for job in self.jobs)
        completed = self.initial_failures + sum(job.phase in TERMINAL_PHASES for job in self.jobs)
        common.Log.info(f"Batch complete: total={len(self.jobs)}, completed={completed}, failed={failed}")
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

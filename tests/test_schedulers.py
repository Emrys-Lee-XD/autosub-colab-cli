"""End-to-end scheduler tests for Batch (Hy-MT3-7B) and Turbo (Cloud API) modes."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import common
from config import DEFAULTS
from language_config import output_path, source_path
from scheduler import BatchColabScheduler, CloudTurboColabScheduler
from srt_utils import read_srt
from transport import DriveMountTransport


def _make_args(inp: Path, **overrides):
    data = dict(DEFAULTS)
    for k in ("retries", "colab_stt_timeout_seconds", "colab_translate_timeout_seconds",
              "hymt_batch", "hymt_max_new_tokens", "batch", "translate_timeout_minutes", "audio_prefetch"):
        data[k] = int(data[k])
    for k in ("drive_sync_timeout", "dedupe_window_seconds", "hymt_temperature",
              "request_timeout_seconds", "sleep"):
        data[k] = float(data[k])
    data["force"] = False
    data["retry_no_text"] = False
    data["always_cleanup"] = False
    data["dry_run"] = False
    data["stop_file"] = None
    data["input"] = str(inp)
    data.update(overrides)
    return SimpleNamespace(**data)


class SchedulerTests(TestCase):
    def test_batch_hymt_phased_execution_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            (video_dir / "sub1").mkdir(parents=True)
            (video_dir / "sub2").mkdir(parents=True)
            v1 = video_dir / "sub1" / "a.mp4"
            v2 = video_dir / "sub2" / "b.mp4"
            v3 = video_dir / "c.mp4"
            for v in (v1, v2, v3):
                v.write_bytes(b"fake-video-" + v.name.encode())

            drive_root = root / "drive"
            drive_root.mkdir()

            args = _make_args(
                video_dir,
                translation_provider="colab_hymt",
                model="tencent/Hy-MT3-7B",
                source_language="ja",
                target_language="zh-CN",
                output_mode="bilingual",
                drive_local_root=str(drive_root),
            )

            events_order = []

            def fake_extract(video, out_dir, *, audio_format="flac", target_name="", **kw):
                events_order.append(("extract", Path(video).name))
                out = Path(out_dir) / (target_name or f"{Path(video).stem}.stt.{audio_format}")
                out.write_bytes(b"fLaC-fake")
                return out

            class FakeRunner:
                def __init__(self):
                    self.stopped = []
                    self.mounted = []

                def new_session(self, session, **kw):
                    events_order.append(("new_session", session))

                def stop_session(self, session):
                    events_order.append(("stop_session", session))
                    self.stopped.append(session)

                def drivemount(self, session, mount_path="/content/drive"):
                    self.mounted.append(session)

                def exec_code(self, session, code, **kw):
                    if "MyDrive" in code:
                        return ""
                    return ""

                def exec_script(self, session, script_path, *, env=None, **kw):
                    script_name = Path(script_path).name
                    manifest = json.loads((drive_root / "autosub_colab_jobs" / scheduler.batch_id / "manifest.json").read_text(encoding="utf-8"))
                    batch_local = drive_root / "autosub_colab_jobs" / scheduler.batch_id
                    if script_name == "colab_stt_worker.py":
                        events_order.append(("colab_stt", len(manifest["stt_jobs"])))
                        for entry in manifest["stt_jobs"]:
                            src_srt = batch_local / entry["source_rel"]
                            src_srt.parent.mkdir(parents=True, exist_ok=True)
                            src_srt.write_text(f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n\n", encoding="utf-8")
                            st = {
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "source_rel": entry["source_rel"],
                                "sha256": common.file_sha256(src_srt),
                                "size": src_srt.stat().st_size,
                            }
                            st_path = batch_local / entry["stt_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps(st), encoding="utf-8")
                    elif script_name == "colab_hymt_worker.py":
                        events_order.append(("colab_hymt", len(manifest["translate_jobs"])))
                        for entry in manifest["translate_jobs"]:
                            out_srt = batch_local / entry["out_rel"]
                            out_srt.parent.mkdir(parents=True, exist_ok=True)
                            out_srt.write_text(
                                f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n{entry['name']}译文\n\n",
                                encoding="utf-8",
                            )
                            st = {
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "out_rel": entry["out_rel"],
                                "sha256": common.file_sha256(out_srt),
                                "size": out_srt.stat().st_size,
                            }
                            st_path = batch_local / entry["translate_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps(st), encoding="utf-8")

            runner = FakeRunner()
            scheduler = BatchColabScheduler(
                [v1, v2, v3],
                args,
                Path(__file__).resolve().parent.parent,
                video_dir / ".autosub_state.json",
                video_dir / ".autosub_progress.jsonl",
                video_dir / ".autosub_checkpoints",
                runner=runner,
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )

            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                code = scheduler.run()

            self.assertEqual(code, 0)
            # Verify strict phased order: 3 extracts -> 1 session -> batch STT (3) -> batch Hy-MT (3) -> stop
            kind_seq = [e[0] for e in events_order]
            self.assertEqual(
                kind_seq,
                ["extract", "extract", "extract", "new_session", "colab_stt", "colab_hymt", "stop_session"],
            )
            self.assertEqual(events_order[4], ("colab_stt", 3))
            self.assertEqual(events_order[5], ("colab_hymt", 3))

            # Verify local source & bilingual SRTs matched to every nested video
            for v in (v1, v2, v3):
                src = source_path(v, "ja")
                out = output_path(v, "zh-CN", "bilingual")
                self.assertTrue(src.is_file())
                self.assertTrue(out.is_file())
                blocks = read_srt(out)
                self.assertEqual(blocks[0][3], f"{v.name}台词\n{v.name}译文")
                self.assertFalse((v.parent / ".autosub_work").exists())

            # Verify Drive intermediate folder was cleaned up completely
            self.assertFalse((drive_root / "autosub_colab_jobs").exists())

            # Re-run: everything is already complete -> zero Colab sessions started!
            events_order.clear()
            scheduler2 = BatchColabScheduler(
                [v1, v2, v3],
                args,
                Path(__file__).resolve().parent.parent,
                video_dir / ".autosub_state.json",
                video_dir / ".autosub_progress.jsonl",
                video_dir / ".autosub_checkpoints",
                runner=runner,
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )
            self.assertEqual(scheduler2.run(), 0)
            self.assertEqual(events_order, [])

    def test_batch_rolling_waves_single_session_and_idle_restart(self):
        from colab_runner import ColabIdleTimeoutError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            video_dir.mkdir()
            videos = []
            for idx in range(5):
                vp = video_dir / f"v{idx}.mp4"
                vp.write_bytes(f"vid-{idx}".encode())
                videos.append(vp)

            drive_root = root / "drive"
            drive_root.mkdir()
            args = _make_args(
                video_dir,
                translation_provider="colab_hymt",
                model="tencent/Hy-MT3-7B",
                source_language="ja",
                target_language="zh-CN",
                output_mode="bilingual",
                drive_local_root=str(drive_root),
                wave_size=2,
                extract_workers=2,
                max_vm_restarts=1,
            )

            stt_keep_flags = []
            hymt_keep_flags = []
            sessions_started = []
            sessions_stopped = []
            hung_once = {"done": False}

            def fake_extract(video, out_dir, *, audio_format="flac", target_name="", **kw):
                out = Path(out_dir) / (target_name or f"{Path(video).stem}.stt.{audio_format}")
                out.write_bytes(b"opus-fake")
                return out

            class FakeRunner:
                def __init__(self):
                    self.last_allocated_gpu = "L4"

                def new_session(self, session, **kw):
                    sessions_started.append(session)

                def stop_session(self, session):
                    sessions_stopped.append(session)

                def drivemount(self, session, mount_path="/content/drive"):
                    pass

                def exec_code(self, session, code, **kw):
                    return ""

                def exec_script(self, session, script_path, *, env=None, **kw):
                    script_name = Path(script_path).name
                    batch_local = drive_root / "autosub_colab_jobs" / scheduler.batch_id
                    manifest = json.loads((batch_local / "manifest.json").read_text(encoding="utf-8"))
                    if script_name == "colab_stt_worker.py":
                        stt_keep_flags.append(env["AUTOSUB_KEEP_WHISPER"])
                        if not hung_once["done"] and len(stt_keep_flags) == 2:
                            hung_once["done"] = True
                            raise ColabIdleTimeoutError("simulated CUDA12 hang")
                        for entry in manifest["stt_jobs"]:
                            src_srt = batch_local / entry["source_rel"]
                            src_srt.parent.mkdir(parents=True, exist_ok=True)
                            src_srt.write_text(f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n\n", encoding="utf-8")
                            st = {
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "source_rel": entry["source_rel"],
                                "sha256": common.file_sha256(src_srt),
                                "size": src_srt.stat().st_size,
                            }
                            st_path = batch_local / entry["stt_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps(st), encoding="utf-8")
                    elif script_name == "colab_hymt_worker.py":
                        hymt_keep_flags.append(env["AUTOSUB_KEEP_HYMT"])
                        for entry in manifest["translate_jobs"]:
                            out_srt = batch_local / entry["out_rel"]
                            out_srt.parent.mkdir(parents=True, exist_ok=True)
                            out_srt.write_text(
                                f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n{entry['name']}译文\n\n",
                                encoding="utf-8",
                            )
                            st = {
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "out_rel": entry["out_rel"],
                                "sha256": common.file_sha256(out_srt),
                                "size": out_srt.stat().st_size,
                            }
                            st_path = batch_local / entry["translate_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps(st), encoding="utf-8")

            runner = FakeRunner()
            scheduler = BatchColabScheduler(
                videos,
                args,
                Path(__file__).resolve().parent.parent,
                video_dir / ".autosub_state.json",
                video_dir / ".autosub_progress.jsonl",
                video_dir / ".autosub_checkpoints",
                runner=runner,
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )
            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                code = scheduler.run()

            self.assertEqual(code, 0)
            # 1 hang triggered 1 automatic VM restart -> 2 sessions total, both stopped
            self.assertEqual(len(sessions_started), 2)
            self.assertEqual(len(sessions_stopped), 2)
            # All 5 videos produced final bilingual subtitles
            for vp in videos:
                self.assertTrue(output_path(vp, "zh-CN", "bilingual").is_file())
            # Hy-MT3 ran in 3 waves (2, 2, 1) keeping model resident until final wave
            self.assertEqual(hymt_keep_flags, ["1", "1", "0"])
            # Metrics persisted cleanly
            metrics = json.loads((video_dir / ".autosub_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["vm_restarts"], 1)
            self.assertEqual(metrics["hymt_waves"], 3)
            self.assertEqual(metrics["completed"], 5)

    def test_cloud_turbo_pipeline_and_srt_skip_colab(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1 = root / "ep1.mp4"
            v2 = root / "ep2.mp4"
            v1.write_bytes(b"v1")
            v2.write_bytes(b"v2")
            drive_root = root / "drive"
            drive_root.mkdir()

            args = _make_args(
                root,
                translation_provider="gemini",
                model="gemini-3.8-flash",
                source_language="ja",
                target_language="zh-CN",
                output_mode="bilingual",
                turbo=True,
                drive_local_root=str(drive_root),
            )

            stt_calls = []
            translate_calls = []

            class FakeRunner:
                def new_session(self, session, **kw): pass
                def stop_session(self, session): stt_calls.append(("stop", session))
                def drivemount(self, session, mount_path="/content/drive"): pass
                def exec_code(self, session, code, **kw): return ""

                def exec_script(self, session, script_path, *, env=None, **kw):
                    payload = json.loads(env["AUTOSUB_JOB_JSON"])
                    job = payload["job"]
                    stt_calls.append(("stt", job["name"]))
                    batch_local = drive_root / "autosub_colab_jobs" / scheduler.batch_id
                    src_srt = batch_local / job["source_rel"]
                    src_srt.parent.mkdir(parents=True, exist_ok=True)
                    src_srt.write_text(f"1\n00:00:00,000 --> 00:00:01,000\n{job['name']}原文\n\n", encoding="utf-8")
                    st_path = batch_local / job["stt_status_rel"]
                    st_path.parent.mkdir(parents=True, exist_ok=True)
                    st_path.write_text(json.dumps({
                        "status": "ok",
                        "job_id": job["job_id"],
                        "source_rel": job["source_rel"],
                        "sha256": common.file_sha256(src_srt),
                        "size": src_srt.stat().st_size,
                    }), encoding="utf-8")

            def fake_extract(video, out_dir, *, audio_format="flac", target_name="", **kw):
                out = Path(out_dir) / (target_name or f"{Path(video).stem}.stt.{audio_format}")
                out.write_bytes(b"fLaC-fake")
                return out

            def fake_local_runner(cmd, cwd=None, timeout_seconds=None, log=None):
                in_idx = cmd.index("--in") + 1
                out_idx = cmd.index("--out") + 1
                src_p = Path(cmd[in_idx])
                out_p = Path(cmd[out_idx])
                src_blocks = read_srt(src_p)
                translate_calls.append(src_p.name)
                out_p.write_text(
                    f"1\n00:00:00,000 --> 00:00:01,000\n{src_blocks[0][3]}\n译文\n\n",
                    encoding="utf-8",
                )

            runner = FakeRunner()
            with (
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}),
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                scheduler = CloudTurboColabScheduler(
                    [v1, v2],
                    args,
                    Path(__file__).resolve().parent.parent,
                    root / ".autosub_state.json",
                    root / ".autosub_progress.jsonl",
                    root / ".autosub_checkpoints",
                    runner=runner,
                    transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
                    local_runner=fake_local_runner,
                )
                code = scheduler.run()

            self.assertEqual(code, 0)
            self.assertEqual(len(translate_calls), 2)
            self.assertTrue(any(c[0] == "stop" for c in stt_calls))
            self.assertTrue(output_path(v1, "zh-CN", "bilingual").is_file())
            self.assertTrue(output_path(v2, "zh-CN", "bilingual").is_file())

            # Now test SRT-only input with Gemini -> must NOT touch ColabRunner at all!
            srt_only = root / "standalone.ja.srt"
            srt_only.write_text("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n", encoding="utf-8")
            srt_args = _make_args(srt_only, translation_provider="gemini", model="gemini-3.8-flash")
            never_runner = mock.Mock()
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}):
                srt_sched = CloudTurboColabScheduler(
                    [srt_only],
                    srt_args,
                    Path(__file__).resolve().parent.parent,
                    root / ".autosub_state_srt.json",
                    None,
                    root / ".autosub_checkpoints",
                    runner=never_runner,
                    local_runner=fake_local_runner,
                )
                self.assertEqual(srt_sched.run(), 0)
            never_runner.new_session.assert_not_called()
            self.assertTrue(output_path(srt_only, "zh-CN", "bilingual").is_file())

    def test_batch_resume_reuses_all_cached_audio_without_reextract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            video_dir.mkdir()
            videos = []
            for idx in range(3):
                vp = video_dir / f"c{idx}.mp4"
                vp.write_bytes(f"cached-{idx}".encode())
                videos.append(vp)

            drive_root = root / "drive"
            drive_root.mkdir()
            args = _make_args(
                video_dir,
                translation_provider="colab_hymt",
                model="tencent/Hy-MT3-7B",
                source_language="ja",
                target_language="zh-CN",
                output_mode="bilingual",
                drive_local_root=str(drive_root),
                gpu_provision_retries=1,
            )

            extracted_names = []
            active_sched = {"ref": None}

            def fake_extract(video, out_dir, *, audio_format="flac", target_name="", **kw):
                extracted_names.append(Path(video).name)
                out = Path(out_dir) / (target_name or f"{Path(video).stem}.stt.{audio_format}")
                out.write_bytes(b"opus-cached")
                return out

            class FakeRunner:
                def __init__(self, fail_provision: bool):
                    self.fail_provision = fail_provision
                    self.last_allocated_gpu = "L4"

                def new_session(self, session, **kw):
                    if self.fail_provision:
                        raise RuntimeError("503 Service Unavailable")

                def stop_session(self, session):
                    pass

                def drivemount(self, session, mount_path="/content/drive"):
                    pass

                def exec_code(self, session, code, **kw):
                    return ""

                def exec_script(self, session, script_path, *, env=None, **kw):
                    script_name = Path(script_path).name
                    batch_local = drive_root / "autosub_colab_jobs" / active_sched["ref"].batch_id
                    manifest = json.loads((batch_local / "manifest.json").read_text(encoding="utf-8"))
                    if script_name == "colab_stt_worker.py":
                        for entry in manifest["stt_jobs"]:
                            src_srt = batch_local / entry["source_rel"]
                            src_srt.parent.mkdir(parents=True, exist_ok=True)
                            src_srt.write_text(f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n\n", encoding="utf-8")
                            st_path = batch_local / entry["stt_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps({
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "source_rel": entry["source_rel"],
                                "sha256": common.file_sha256(src_srt),
                                "size": src_srt.stat().st_size,
                            }), encoding="utf-8")
                    elif script_name == "colab_hymt_worker.py":
                        for entry in manifest["translate_jobs"]:
                            out_srt = batch_local / entry["out_rel"]
                            out_srt.parent.mkdir(parents=True, exist_ok=True)
                            out_srt.write_text(
                                f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n{entry['name']}译文\n\n",
                                encoding="utf-8",
                            )
                            st_path = batch_local / entry["translate_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps({
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "out_rel": entry["out_rel"],
                                "sha256": common.file_sha256(out_srt),
                                "size": out_srt.stat().st_size,
                            }), encoding="utf-8")

            # Run 1: extracts all 3 videos, then fails provisioning with 503
            sched1 = BatchColabScheduler(
                videos,
                args,
                Path(__file__).resolve().parent.parent,
                video_dir / ".autosub_state.json",
                video_dir / ".autosub_progress.jsonl",
                video_dir / ".autosub_checkpoints",
                runner=FakeRunner(fail_provision=True),
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )
            active_sched["ref"] = sched1
            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                with self.assertRaisesRegex(RuntimeError, "503"):
                    sched1.run()
            self.assertEqual(sorted(extracted_names), ["c0.mp4", "c1.mp4", "c2.mp4"])

            # Run 2: fresh scheduler must reuse all 3 cached audio files without re-extracting
            extracted_names.clear()
            sched2 = BatchColabScheduler(
                videos,
                args,
                Path(__file__).resolve().parent.parent,
                video_dir / ".autosub_state.json",
                video_dir / ".autosub_progress.jsonl",
                video_dir / ".autosub_checkpoints",
                runner=FakeRunner(fail_provision=False),
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )
            active_sched["ref"] = sched2
            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                code = sched2.run()

            self.assertEqual(code, 0)
            self.assertEqual(extracted_names, [])
            for vp in videos:
                self.assertTrue(output_path(vp, "zh-CN", "bilingual").is_file())

    def test_batch_resume_mixed_cached_and_pending_across_waves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            video_dir.mkdir()
            videos = []
            for idx in range(4):
                vp = video_dir / f"m{idx}.mp4"
                vp.write_bytes(f"mixed-{idx}".encode())
                videos.append(vp)

            drive_root = root / "drive"
            drive_root.mkdir()
            args = _make_args(
                video_dir,
                translation_provider="colab_hymt",
                model="tencent/Hy-MT3-7B",
                source_language="ja",
                target_language="zh-CN",
                output_mode="bilingual",
                drive_local_root=str(drive_root),
                wave_size=2,
                extract_workers=2,
            )

            extracted_names = []

            def fake_extract(video, out_dir, *, audio_format="flac", target_name="", **kw):
                extracted_names.append(Path(video).name)
                out = Path(out_dir) / (target_name or f"{Path(video).stem}.stt.{audio_format}")
                out.write_bytes(b"opus-mixed")
                return out

            # Pre-cache v0 and v2 as audio_ready so Wave 1 = [cached, pending], Wave 2 = [cached, pending]
            from job import ColabJob
            from task_state import StateStore

            state_path = video_dir / ".autosub_state.json"
            store = StateStore(state_path, video_dir / ".autosub_progress.jsonl")
            ckpt_dir = video_dir / ".autosub_checkpoints"
            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                for pre_vp in (videos[0], videos[2]):
                    j = ColabJob(pre_vp, args, Path(__file__).resolve().parent.parent, store, ckpt_dir)
                    j.start()
                    fake_extract(pre_vp, j.work_dir, audio_format=j.audio_format, target_name=j.audio_file.name)
                    common.atomic_write_json(
                        j.audio_proof,
                        dict(identity=j.audio_identity(), size=j.audio_file.stat().st_size),
                    )
                    j.commit_audio()

            extracted_names.clear()

            class FakeRunner:
                def __init__(self):
                    self.last_allocated_gpu = "L4"

                def new_session(self, session, **kw):
                    pass

                def stop_session(self, session):
                    pass

                def drivemount(self, session, mount_path="/content/drive"):
                    pass

                def exec_code(self, session, code, **kw):
                    return ""

                def exec_script(self, session, script_path, *, env=None, **kw):
                    script_name = Path(script_path).name
                    batch_local = drive_root / "autosub_colab_jobs" / scheduler.batch_id
                    manifest = json.loads((batch_local / "manifest.json").read_text(encoding="utf-8"))
                    if script_name == "colab_stt_worker.py":
                        for entry in manifest["stt_jobs"]:
                            src_srt = batch_local / entry["source_rel"]
                            src_srt.parent.mkdir(parents=True, exist_ok=True)
                            src_srt.write_text(f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n\n", encoding="utf-8")
                            st_path = batch_local / entry["stt_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps({
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "source_rel": entry["source_rel"],
                                "sha256": common.file_sha256(src_srt),
                                "size": src_srt.stat().st_size,
                            }), encoding="utf-8")
                    elif script_name == "colab_hymt_worker.py":
                        for entry in manifest["translate_jobs"]:
                            out_srt = batch_local / entry["out_rel"]
                            out_srt.parent.mkdir(parents=True, exist_ok=True)
                            out_srt.write_text(
                                f"1\n00:00:00,000 --> 00:00:02,000\n{entry['name']}台词\n{entry['name']}译文\n\n",
                                encoding="utf-8",
                            )
                            st_path = batch_local / entry["translate_status_rel"]
                            st_path.parent.mkdir(parents=True, exist_ok=True)
                            st_path.write_text(json.dumps({
                                "status": "ok",
                                "job_id": entry["job_id"],
                                "out_rel": entry["out_rel"],
                                "sha256": common.file_sha256(out_srt),
                                "size": out_srt.stat().st_size,
                            }), encoding="utf-8")

            scheduler = BatchColabScheduler(
                videos,
                args,
                Path(__file__).resolve().parent.parent,
                state_path,
                video_dir / ".autosub_progress.jsonl",
                ckpt_dir,
                runner=FakeRunner(),
                transport_factory=lambda a, r, bid: DriveMountTransport(bid, drive_root, sync_timeout=5),
            )
            with (
                mock.patch("audio_extract.extract_audio", side_effect=fake_extract),
                mock.patch("audio_extract.valid_audio", return_value=True),
            ):
                code = scheduler.run()

            self.assertEqual(code, 0)
            self.assertEqual(sorted(extracted_names), ["m1.mp4", "m3.mp4"])
            for vp in videos:
                self.assertTrue(output_path(vp, "zh-CN", "bilingual").is_file())

"""Tests for self-contained Colab workers (STT and Hy-MT3-7B)."""
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

ROOT = Path(__file__).resolve().parent.parent


def _load_remote_module(name: str):
    path = ROOT / "remote" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class RemoteWorkersTests(TestCase):
    def test_stt_worker_batch_resident_and_unload(self):
        stt = _load_remote_module("colab_stt_worker")
        stt.unload_whisper()

        created_models = []

        class FakeWhisperModel:
            def __init__(self, model_size, device="cuda", compute_type="float16"):
                self.model_size = model_size
                created_models.append((model_size, device, compute_type))

            def transcribe(self, audio_path, **options):
                segs = [
                    SimpleNamespace(start=0.0, end=1.2, text="Subtitles by"),
                    SimpleNamespace(start=1.3, end=2.5, text="こんにちは"),
                    SimpleNamespace(start=2.52, end=3.1, text="こんにちは"),
                    SimpleNamespace(start=3.5, end=5.0, text="元気ですか"),
                ]
                return iter(segs), SimpleNamespace(language="ja", duration=5.0)

        fake_ct2 = types.ModuleType("ctranslate2")
        fake_ct2.get_cuda_device_count = lambda: 0
        fake_fw = types.ModuleType("faster_whisper")
        fake_fw.WhisperModel = FakeWhisperModel
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            empty_cache=mock.Mock(),
            ipc_collect=mock.Mock(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = Path(tmp)
            (batch_dir / "audio").mkdir()
            a1 = batch_dir / "audio" / "j1.stt.flac"
            a2 = batch_dir / "audio" / "j2.stt.flac"
            a1.write_bytes(b"a1")
            a2.write_bytes(b"a2")

            manifest = {
                "stt_config": {
                    "whisper_model": "large-v3",
                    "compute_type": "float16",
                    "source_language": "ja",
                    "hallucination_filter": "conservative",
                    "dedupe_window_seconds": 0.1,
                    "initial_prompt": "",
                },
                "stt_jobs": [
                    {
                        "job_id": "j1",
                        "name": "v1.mp4",
                        "audio_rel": "audio/j1.stt.flac",
                        "audio_sha256": stt.file_sha256(a1),
                        "audio_size": 2,
                        "source_rel": "source/j1.source.srt",
                        "stt_status_rel": "status/j1.stt.json",
                    },
                    {
                        "job_id": "j2",
                        "name": "v2.mp4",
                        "audio_rel": "audio/j2.stt.flac",
                        "audio_sha256": stt.file_sha256(a2),
                        "audio_size": 2,
                        "source_rel": "source/j2.source.srt",
                        "stt_status_rel": "status/j2.stt.json",
                    },
                ],
            }
            (batch_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            env = {
                "AUTOSUB_STT_MODE": "batch",
                "AUTOSUB_BATCH_DIR": str(batch_dir),
                "AUTOSUB_MANIFEST": str(batch_dir / "manifest.json"),
                "AUTOSUB_DRIVE_SYNC_TIMEOUT": "10",
            }
            with (
                mock.patch.dict(sys.modules, {"ctranslate2": fake_ct2, "faster_whisper": fake_fw, "torch": fake_torch}),
                mock.patch.dict(os.environ, env, clear=False),
            ):
                stt.main()

            # Whisper loaded ONCE for 2 jobs, then unloaded and CUDA cache cleared
            self.assertEqual(len(created_models), 1)
            self.assertNotIn("_AUTOSUB_WHISPER_STATE", stt.__dict__)
            fake_torch.cuda.empty_cache.assert_called()

            st1 = json.loads((batch_dir / "status" / "j1.stt.json").read_text(encoding="utf-8"))
            self.assertEqual(st1["status"], "ok")
            self.assertEqual(st1["segments"], 2)  # hallucination + near-duplicate filtered
            self.assertEqual(st1["hallucinations"], 1)
            self.assertEqual(st1["duplicates"], 1)
            srt1 = (batch_dir / "source" / "j1.source.srt").read_text(encoding="utf-8")
            self.assertIn("こんにちは", srt1)
            self.assertIn("元気ですか", srt1)
            self.assertNotIn("Subtitles by", srt1)

    def test_hymt_vram_auto_quantization(self):
        hymt = _load_remote_module("colab_hymt_worker")

        def make_torch(vram_gb: int, major: int):
            return types.SimpleNamespace(
                bfloat16="bf16",
                float16="fp16",
                float32="fp32",
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    get_device_properties=lambda idx: types.SimpleNamespace(
                        name="MockGPU",
                        total_memory=vram_gb * (1024 ** 3),
                        major=major,
                        minor=0,
                    ),
                ),
            )

        with mock.patch.dict(sys.modules, {"torch": make_torch(24, 8)}):
            q, dtype = hymt.resolve_quantization_and_dtype("tencent/Hy-MT3-7B", "auto")
            self.assertEqual((q, dtype), ("none", "bf16"))

        with mock.patch.dict(sys.modules, {"torch": make_torch(15, 7)}):
            q, dtype = hymt.resolve_quantization_and_dtype("tencent/Hy-MT3-7B", "auto")
            self.assertEqual((q, dtype), ("4bit", "fp16"))

    def test_hymt_batch_json_and_single_line_fallback(self):
        hymt = _load_remote_module("colab_hymt_worker")

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = Path(tmp)
            src = batch_dir / "source" / "j1.source.srt"
            src.parent.mkdir(parents=True)
            src.write_text(
                "1\n00:00:00,000 --> 00:00:01,500\nHello\n\n"
                "2\n00:00:02,000 --> 00:00:03,500\nWorld\n\n"
                "3\n00:00:04,000 --> 00:00:05,500\nBye\n\n",
                encoding="utf-8",
            )
            cfg = {
                "model": "tencent/Hy-MT3-7B",
                "hymt_quantization": "auto",
                "hymt_batch": 2,
                "hymt_max_new_tokens": 512,
                "hymt_temperature": 0.3,
                "source_language": "en",
                "target_language": "zh-CN",
                "source_language_name": "英语",
                "target_language_name": "简体中文",
                "output_mode": "bilingual",
            }
            job = {
                "job_id": "j1",
                "name": "demo.mp4",
                "source_rel": "source/j1.source.srt",
                "source_sha256": hymt.file_sha256(src),
                "source_size": src.stat().st_size,
                "out_rel": "out/j1.translated.srt",
                "translate_status_rel": "status/j1.translate.json",
            }

            # First batch (2 lines) intentionally fails JSON twice -> triggers single-line fallback!
            # Second batch (1 line) uses single-line prompt directly.
            replies = iter([
                "not json",
                "still bad json",
                "你好",
                "世界",
                "再见",
            ])

            with mock.patch.object(hymt, "generate_reply", side_effect=lambda *a, **kw: next(replies)):
                res = hymt.translate_one_job(None, None, batch_dir, job, cfg, sync_timeout=5)

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["lines"], 3)
            out_text = (batch_dir / "out" / "j1.translated.srt").read_text(encoding="utf-8")
            self.assertIn("Hello\n你好", out_text)
            self.assertIn("World\n世界", out_text)
            self.assertIn("Bye\n再见", out_text)
            # Checkpoint removed upon completion
            self.assertFalse((batch_dir / "checkpoints" / "j1.hymt.part.json").exists())

    def test_stt_ensure_cuda12_runtime_installs_missing_libs(self):
        stt = _load_remote_module("colab_stt_worker")
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp)
            cublas = sp / "nvidia" / "cublas" / "lib"
            cudnn = sp / "nvidia" / "cudnn" / "lib"
            fake_ct2 = types.SimpleNamespace(get_cuda_device_count=lambda: 1)

            def fake_subproc(cmd, check=False):
                cublas.mkdir(parents=True, exist_ok=True)
                cudnn.mkdir(parents=True, exist_ok=True)
                (cublas / "libcublas.so.12").write_bytes(b"so")
                (cudnn / "libcudnn.so.9").write_bytes(b"so")
                return mock.Mock(returncode=0)

            with (
                mock.patch.dict(sys.modules, {"ctranslate2": fake_ct2}),
                mock.patch("site.getsitepackages", return_value=[str(sp)]),
                mock.patch("ctypes.CDLL") as mocked_cdll,
                mock.patch.object(stt.subprocess, "run", side_effect=fake_subproc) as mocked_run,
            ):
                stt.ensure_cuda12_runtime()

            mocked_run.assert_called()
            self.assertEqual(mocked_cdll.call_count, 2)

    def test_stt_patch_pyav_metadata_errors(self):
        stt = _load_remote_module("colab_stt_worker")

        def strict_open(file, mode="r"):
            return (file, mode)

        fake_av = types.ModuleType("av")
        fake_av.open = strict_open
        with mock.patch.dict(sys.modules, {"av": fake_av}):
            stt.patch_pyav_metadata_errors()
            res = fake_av.open("clip.opus", mode="r", metadata_errors="ignore")
        self.assertEqual(res, ("clip.opus", "r"))

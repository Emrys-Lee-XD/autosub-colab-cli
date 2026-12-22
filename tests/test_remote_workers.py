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
        seen_transcribe_opts = []

        class FakeWhisperModel:
            def __init__(self, model_size, device="cuda", compute_type="float16"):
                self.model_size = model_size
                created_models.append((model_size, device, compute_type))

            def transcribe(self, audio_path, **options):
                seen_transcribe_opts.append(options)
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
            self.assertEqual(seen_transcribe_opts[0]["vad_parameters"]["max_speech_duration_s"], 15.0)
            self.assertEqual(seen_transcribe_opts[0]["vad_parameters"]["speech_pad_ms"], 250)
            self.assertEqual(seen_transcribe_opts[0]["vad_parameters"]["threshold"], 0.25)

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

    def test_hymt_parallel_gpu_batching_bucketing_context_and_checkpoint_v2(self):
        hymt = _load_remote_module("colab_hymt_worker")

        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = Path(tmp)
            src = batch_dir / "source" / "j1.source.srt"
            src.parent.mkdir(parents=True)
            src.write_text(
                "1\n00:00:00,000 --> 00:00:01,500\nThis is a much longer sentence by Mike.\n\n"
                "2\n00:00:02,000 --> 00:00:03,500\nHi\n\n"
                "3\n00:00:04,000 --> 00:00:05,500\nBye now.\n\n",
                encoding="utf-8",
            )
            cfg = {
                "model": "tencent/Hy-MT3-7B",
                "hymt_backend": "transformers",
                "hymt_quantization": "auto",
                "hymt_batch": 2,
                "hymt_context_window": 1,
                "hymt_glossary": [["Mike", "迈克"]],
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

            # Verify partial v2 checkpoint resume: line 3 (idx=2) already translated; only lines 0 & 1 run
            ckpt_path = batch_dir / "checkpoints" / "j1.hymt.part.json"
            hymt.save_checkpoint(
                ckpt_path,
                [None, None, "待会儿见。"],
                3,
                job["source_sha256"],
                "tencent/Hy-MT3-7B",
                "zh-CN",
                1,
            )

            seen_batches = []

            def fake_gen_batch(tokenizer, model, prompts, *, max_new_tokens, temperature):
                seen_batches.append(prompts)
                # Length bucketing puts line 0 ("This is a much longer...") vs line 1 ("Hi")
                out = []
                for p in prompts:
                    self.assertIn("Mike 翻译成 迈克", p)
                    self.assertIn("【背景信息】", p)
                    if "Hi" in p.split("*【待翻译文本】*")[-1]:
                        out.append("嗨")
                    else:
                        out.append("这是迈克说的一句长话。")
                return out

            with mock.patch.object(hymt, "generate_batch_transformers", side_effect=fake_gen_batch):
                res = hymt.translate_one_job(None, None, batch_dir, job, cfg, sync_timeout=5)

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["lines"], 3)
            # Only 1 GPU batch of size 2 needed for the 2 remaining lines!
            self.assertEqual(len(seen_batches), 1)
            self.assertEqual(len(seen_batches[0]), 2)
            out_text = (batch_dir / "out" / "j1.translated.srt").read_text(encoding="utf-8")
            self.assertIn("This is a much longer sentence by Mike.\n这是迈克说的一句长话。", out_text)
            self.assertIn("Hi\n嗨", out_text)
            self.assertIn("Bye now.\n待会儿见。", out_text)
            self.assertFalse(ckpt_path.exists())

    def test_hymt_generate_batch_uses_cache_and_full_eos_ids(self):
        hymt = _load_remote_module("colab_hymt_worker")

        class FakeTensor:
            def __init__(self, rows, cols=3):
                self.shape = (rows, cols)
                self._rows = rows

            def to(self, device):
                return self

            def __getitem__(self, item):
                return [[10, 11] for _ in range(self._rows)]

        class FakeTokenizer:
            padding_side = "right"
            pad_token_id = None
            eos_token_id = 127960

            def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
                return f"<chat>{messages[0]['content']}</chat>"

            def __call__(self, texts, return_tensors="pt", padding=True):
                return {"input_ids": FakeTensor(len(texts), 5)}

            def batch_decode(self, seqs, skip_special_tokens=True):
                return [f"译文{i}" for i in range(len(seqs))]

        captured_kwargs = {}

        class FakeModel:
            device = "cuda:0"
            generation_config = types.SimpleNamespace(eos_token_id=[127960, 127967], pad_token_id=127961)
            config = types.SimpleNamespace(eos_token_id=127960, pad_token_id=127961)

            def generate(self, **kwargs):
                captured_kwargs.update(kwargs)
                return FakeTensor(2, 8)

        fake_torch = types.SimpleNamespace(
            no_grad=lambda: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False),
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        tok = FakeTokenizer()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            out = hymt.generate_batch_transformers(tok, FakeModel(), ["p1", "p2"], max_new_tokens=128, temperature=0.3)

        self.assertEqual(tok.padding_side, "left")
        self.assertEqual(captured_kwargs["use_cache"], True)
        self.assertEqual(captured_kwargs["eos_token_id"], [127960, 127967])
        self.assertEqual(captured_kwargs["pad_token_id"], 127961)
        self.assertEqual(out, ["译文0", "译文1"])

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

    def test_hymt_ensure_dependencies_installs_compressed_tensors_for_fp8(self):
        hymt = _load_remote_module("colab_hymt_worker")
        calls = []

        def fake_find_spec(name):
            return None if name == "compressed_tensors" else object()

        def fake_run(cmd, check=False):
            calls.append(cmd)
            return mock.Mock(returncode=0)

        with (
            mock.patch("importlib.metadata.version", return_value="5.6.0"),
            mock.patch("importlib.util.find_spec", side_effect=fake_find_spec),
            mock.patch.object(hymt.shutil, "which", return_value=None),
            mock.patch.object(hymt.subprocess, "run", side_effect=fake_run),
        ):
            hymt.ensure_hymt_dependencies(False, backend="transformers", model_id="tencent/Hy-MT3-7B-FP8")

        self.assertEqual(len(calls), 1)
        self.assertIn("compressed-tensors", calls[0])

    def test_hymt_ensure_dependencies_pins_live_torch_without_upgrade_flag(self):
        hymt = _load_remote_module("colab_hymt_worker")
        calls = []
        captured_constraints = []
        constraint_paths = []
        versions = {
            "transformers": "5.6.0",
            "torch": "2.14.1+cu130",
            "numpy": "2.1.0",
        }

        def fake_version(name):
            if name in versions:
                return versions[name]
            raise importlib.metadata.PackageNotFoundError(name)

        def fake_find_spec(name):
            return None if name == "bitsandbytes" else object()

        def fake_run(cmd, check=False):
            calls.append(cmd)
            if "-c" in cmd:
                cpath = Path(cmd[cmd.index("-c") + 1])
                constraint_paths.append(cpath)
                captured_constraints.append(cpath.read_text(encoding="utf-8"))
            return mock.Mock(returncode=0)

        import importlib.metadata

        with (
            mock.patch("importlib.metadata.version", side_effect=fake_version),
            mock.patch("importlib.util.find_spec", side_effect=fake_find_spec),
            mock.patch.object(hymt.shutil, "which", return_value="/usr/bin/uv"),
            mock.patch.object(hymt.subprocess, "run", side_effect=fake_run),
        ):
            hymt.ensure_hymt_dependencies(True, backend="transformers", model_id="tencent/Hy-MT3-7B")

        self.assertEqual(len(calls), 1)
        cmd = calls[0]
        self.assertNotIn("-U", cmd)
        self.assertIn("-c", cmd)
        self.assertIn("bitsandbytes", cmd)
        self.assertEqual(
            captured_constraints[0].splitlines(),
            ["torch==2.14.1+cu130", "numpy==2.1.0"],
        )
        self.assertFalse(constraint_paths[0].exists())

    def test_hymt_resident_cache_reuse_and_unload(self):
        hymt = _load_remote_module("colab_hymt_worker")
        calls = []

        def fake_load(model_id, quant, backend="transformers"):
            calls.append((model_id, quant, backend))
            return ("tok", "mdl")

        with (
            mock.patch.object(hymt, "load_hymt_model", side_effect=fake_load),
            mock.patch.object(hymt, "unload_hymt") as mocked_unload,
        ):
            t1, m1 = hymt.get_or_load_hymt_model("tencent/Hy-MT3-7B", "auto", "transformers")
            t2, m2 = hymt.get_or_load_hymt_model("tencent/Hy-MT3-7B", "auto", "transformers")
            self.assertEqual((t1, m1), (t2, m2))
            self.assertEqual(len(calls), 1)
            hymt.unload_cached_hymt()
            mocked_unload.assert_called_once_with("tok", "mdl")
            self.assertNotIn("_AUTOSUB_HYMT_STATE", hymt.__dict__)

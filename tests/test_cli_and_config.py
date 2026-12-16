"""Tests for config loading, CLI dry-run, secret redaction, opus extraction, and notebook syntax."""
import ast
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, mock

import audio_extract
from config import DEFAULTS, load_settings
from translation_config import TranslationConfig, redact

ROOT = Path(__file__).resolve().parent.parent


class CliAndConfigTests(TestCase):
    def test_defaults_and_config_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps({"gpu": "T4", "hymt_batch": 8}), encoding="utf-8")
            loaded = load_settings(cfg_path)
            self.assertEqual(loaded["gpu"], "T4")
            self.assertEqual(loaded["hymt_batch"], "8")
            self.assertEqual(loaded["translation_provider"], "colab_hymt")
            self.assertEqual(loaded["model"], "tencent/Hy-MT3-7B")

    def test_translation_config_colab_hymt_no_api_key_required(self):
        cfg = TranslationConfig.from_values({"translation_provider": "colab_hymt"})
        cfg.validate_auth({})
        self.assertEqual(cfg.model, "tencent/Hy-MT3-7B")
        self.assertTrue(cfg.is_colab_llm)

    def test_redact_masks_keys(self):
        msg = redact("error with secret-xyz-123 and hf-abc", {"GEMINI_API_KEY": "secret-xyz-123", "HF_TOKEN": "hf-abc"})
        self.assertNotIn("secret-xyz-123", msg)
        self.assertNotIn("hf-abc", msg)
        self.assertIn("[REDACTED]", msg)

    def test_cli_dry_run_for_srt_and_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "hello.en.srt"
            srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n", encoding="utf-8")
            vid = root / "sample.mp4"
            vid.write_bytes(b"fake")

            res_srt = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), str(srt), "--no_config", "--dry_run"],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res_srt.returncode, 0, res_srt.stderr)
            self.assertIn("colab_hymt", res_srt.stdout)

            res_vid = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), str(vid), "--no_config", "--dry_run", "--translation_provider", "gemini"],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(res_vid.returncode, 0, res_vid.stderr)
            self.assertIn("Turbo pipeline", res_vid.stdout)

    def test_bundled_notebook_valid_json_and_python_ast(self):
        nb_path = ROOT / "notebooks" / "autosub_translator.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell.get("source", [])), filename=f"cell_{idx}.py")

    def test_audio_extract_opus_command_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vid = root / "clip.mp4"
            vid.write_bytes(b"fake-video")
            captured = {}

            def fake_run(cmd, capture_output=True, text=True):
                captured["cmd"] = cmd
                tmp_out = Path(cmd[-1])
                tmp_out.write_bytes(b"OggS-fake-opus")
                return mock.Mock(returncode=0, stderr="")

            with (
                mock.patch("audio_extract.shutil.which", return_value="ffmpeg"),
                mock.patch("audio_extract.subprocess.run", side_effect=fake_run),
                mock.patch(
                    "audio_extract.subprocess.check_output",
                    side_effect=["6\n5.1\n", "opus\n48000\n1\n", "opus\n48000\n1\n"],
                ),
            ):
                out = audio_extract.extract_audio(vid, root / "out", audio_format="opus", downmix="auto")
                self.assertTrue(audio_extract.valid_audio(out))

            self.assertEqual(out.suffix, ".opus")
            self.assertIn("libopus", captured["cmd"])
            self.assertIn("-map", captured["cmd"])
            self.assertTrue(any("0.50*FC+0.25*FL+0.25*FR" in str(arg) for arg in captured["cmd"]))

    def test_audio_extract_stereo_uses_standard_ac1_and_parse_glossary(self):
        from scheduler import parse_glossary
        self.assertEqual(parse_glossary("Mike=迈克, Stan=斯坦"), [["Mike", "迈克"], ["Stan", "斯坦"]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vid = root / "stereo.mp4"
            vid.write_bytes(b"fake-video")
            captured = {}

            def fake_run(cmd, capture_output=True, text=True):
                captured["cmd"] = cmd
                Path(cmd[-1]).write_bytes(b"OggS-fake-opus")
                return mock.Mock(returncode=0, stderr="")

            with (
                mock.patch("audio_extract.shutil.which", return_value="ffmpeg"),
                mock.patch("audio_extract.subprocess.run", side_effect=fake_run),
                mock.patch("audio_extract.subprocess.check_output", side_effect=["2\nstereo\n", "opus\n48000\n1\n"]),
            ):
                audio_extract.extract_audio(vid, root / "out", audio_format="opus", downmix="auto")
            self.assertIn("-ac", captured["cmd"])
            self.assertFalse(any("0.50*FC" in str(arg) for arg in captured["cmd"]))

    def test_vad_threshold_validation(self):
        import config
        import main

        self.assertEqual(main.unit_interval_float("0.25"), 0.25)
        with self.assertRaises(Exception):
            main.unit_interval_float("1.5")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "bad.json"
            cfg.write_text('{"vad_threshold": 1.2}', encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_settings(cfg)

    def test_log_handles_cp1252_stdout(self):
        import common

        buf = io.BytesIO()
        wrapper = io.TextIOWrapper(buf, encoding="cp1252", errors="strict")
        with mock.patch("sys.stdout", wrapper):
            common.Log.info("正在挂载 Google Drive（测试）...")
            common.Log.warn("lost；4 秒后重试 (1/3)...")
            wrapper.flush()
        output = buf.getvalue().decode("cp1252")
        self.assertIn("Google Drive", output)
        self.assertIn("[WARN] lost", output)

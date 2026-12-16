"""Tests for config loading, CLI dry-run, and secret redaction."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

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

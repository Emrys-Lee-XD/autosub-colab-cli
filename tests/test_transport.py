"""Tests for DriveMountTransport and DirectTransport."""
import tempfile
import threading
import time
from pathlib import Path
from unittest import TestCase, mock

import common
from colab_runner import ColabRunner
from transport import DirectTransport, DriveMountTransport


class TransportTests(TestCase):
    def test_drive_mount_upload_delayed_download_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_root = root / "drive"
            drive_root.mkdir()
            src_audio = root / "clip.stt.flac"
            src_audio.write_bytes(b"fLaC-mock-audio-data")

            transport = DriveMountTransport(
                "batch_001",
                drive_root,
                drive_folder="autosub_colab_jobs",
                drive_mount_path="/content/drive",
                sync_timeout=10,
            )
            meta = transport.upload_file(src_audio, "audio/job1.stt.flac")
            staged = drive_root / "autosub_colab_jobs" / "batch_001" / "audio" / "job1.stt.flac"
            self.assertTrue(staged.is_file())
            self.assertEqual(meta["sha256"], common.file_sha256(src_audio))

            # Simulate delayed DriveFS arrival for Colab-produced SRT
            remote_out = drive_root / "autosub_colab_jobs" / "batch_001" / "out" / "job1.translated.srt"
            payload = "1\n00:00:00,000 --> 00:00:01,000\nhi\n你好\n\n".encode("utf-8")
            import hashlib
            expected_sha = hashlib.sha256(payload).hexdigest()

            def delayed_write():
                time.sleep(0.25)
                remote_out.parent.mkdir(parents=True, exist_ok=True)
                remote_out.write_bytes(payload)

            threading.Thread(target=delayed_write, daemon=True).start()
            local_dst = root / "local_out" / "job1.srt"
            transport.wait_and_download_file("out/job1.translated.srt", local_dst, expected_sha256=expected_sha, timeout=5)
            self.assertEqual(local_dst.read_bytes(), payload)

            # Cleanup removes entire batch directory from Drive
            transport.cleanup_batch()
            self.assertFalse((drive_root / "autosub_colab_jobs" / "batch_001").exists())

    def test_direct_transport_upload_download_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = ColabRunner(colab_cmd="colab")
            transport = DirectTransport("batch_direct", runner, scratch_dir=root / "scratch")

            audio = root / "sample.stt.flac"
            audio.write_bytes(b"audio-bytes")
            transport.upload_file(audio, "audio/abc.stt.flac")

            with (
                mock.patch.object(runner, "exec_code", return_value="") as mocked_exec,
                mock.patch.object(runner, "upload", return_value="ok") as mocked_up,
                mock.patch.object(runner, "download") as mocked_dl,
            ):
                transport.prepare_remote(runner, "sess-direct")
                self.assertGreaterEqual(mocked_exec.call_count, 2)
                mocked_up.assert_called_once()

                expected_bytes = b"1\n00:00:00,000 --> 00:00:01,000\ntest\n\n"
                import hashlib
                expected_sha = hashlib.sha256(expected_bytes).hexdigest()

                def fake_download(session, remote_path, local_path, timeout=600):
                    Path(local_path).write_bytes(expected_bytes)
                    return "ok"

                mocked_dl.side_effect = fake_download
                dst = root / "out.srt"
                transport.wait_and_download_file("source/abc.source.srt", dst, expected_sha256=expected_sha)
                self.assertEqual(dst.read_bytes(), expected_bytes)

                transport.cleanup_batch()
                self.assertFalse((root / "scratch").exists())

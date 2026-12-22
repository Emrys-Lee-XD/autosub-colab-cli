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

    def test_direct_transport_tar_bundle_and_long_cjk_download(self):
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = ColabRunner(colab_cmd="colab")
            transport = DirectTransport("batch_tar", runner, scratch_dir=root / "scratch")

            a1 = root / "one.opus"
            a2 = root / "two.opus"
            a1.write_bytes(b"opus-1")
            a2.write_bytes(b"opus-2")

            uploaded_tars = []
            exec_calls = []

            def fake_upload(session, local_path, remote_path, timeout=600):
                with tarfile.open(local_path, "r:") as tf:
                    uploaded_tars.append(sorted(tf.getnames()))
                return "ok"

            def fake_exec(session, code, **kw):
                exec_calls.append(code)
                return ""

            def fake_dl_bundle(session, remote_path, local_path, timeout=600):
                # Return a tar containing status + source SRT
                with tarfile.open(local_path, "w:") as tf:
                    for rel, body in (
                        ("status/j1.stt.json", b'{"status":"ok","job_id":"j1"}'),
                        ("source/j1.source.srt", b"1\n00:00:00,000 --> 00:00:01,000\nhello\n\n"),
                    ):
                        info = tarfile.TarInfo(rel)
                        info.size = len(body)
                        tf.addfile(info, io.BytesIO(body))
                return "ok"

            with (
                mock.patch.object(runner, "exec_code", side_effect=fake_exec),
                mock.patch.object(runner, "upload", side_effect=fake_upload),
                mock.patch.object(runner, "download", side_effect=fake_dl_bundle) as mocked_dl,
            ):
                transport.prepare_remote(runner, "sess-tar")
                metas = transport.upload_bundle(
                    [(a1, "audio/j1.stt.opus"), (a2, "audio/j2.stt.opus")],
                    json_items=[({"batch_id": "batch_tar"}, "manifest.json")],
                )
                self.assertEqual(len(metas), 3)
                self.assertEqual(uploaded_tars, [["audio/j1.stt.opus", "audio/j2.stt.opus", "manifest.json"]])

                dl_dir = root / "dl"
                fetched = transport.download_bundle(
                    ["status/j1.stt.json", "source/j1.source.srt"],
                    dl_dir,
                    delete_remote=["audio/j1.stt.opus"],
                )
                self.assertIn("status/j1.stt.json", fetched)
                self.assertIn("source/j1.source.srt", fetched)
                self.assertIn("audio/j1.stt.opus", "\n".join(exec_calls))

                # Ensure wait_and_download_file downloads into short scratch path, NOT long local_dst directly
                long_dir = root / ("日" * 35) / ("美" * 35)
                long_dst = long_dir / "out.srt"
                seen_dl_targets = []

                def record_dl(session, remote_path, local_path, timeout=600):
                    seen_dl_targets.append(Path(local_path))
                    Path(local_path).write_bytes(b"ok-content")
                    return "ok"

                mocked_dl.side_effect = record_dl
                transport.wait_and_download_file("out/j1.translated.srt", long_dst)
                self.assertEqual(long_dst.read_bytes(), b"ok-content")
                self.assertEqual(seen_dl_targets[0].parent, (root / "scratch"))
                self.assertNotIn("日", str(seen_dl_targets[0]))

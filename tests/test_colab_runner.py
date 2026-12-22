"""Tests for colab_runner path translation, command building, and session teardown."""
from pathlib import Path
from unittest import TestCase, mock

from colab_runner import ColabConnectionLostError, ColabRunner, colab_session, win_to_wsl_path


class ColabRunnerTests(TestCase):
    def test_win_to_wsl_path(self):
        self.assertEqual(win_to_wsl_path(r"D:\Videos\test.mp4"), "/mnt/d/Videos/test.mp4")
        self.assertEqual(win_to_wsl_path(r"C:\Users\demo\我的视频\ep 01.flac"), "/mnt/c/Users/demo/我的视频/ep 01.flac")
        self.assertEqual(win_to_wsl_path("/mnt/d/already/posix.py"), "/mnt/d/already/posix.py")

    def test_resolve_wsl_when_native_missing(self):
        runner = ColabRunner()
        fake_probe = mock.Mock(returncode=0, stdout="/home/demo/.local/bin/colab\n", stderr="")
        with (
            mock.patch("colab_runner.shutil.which", side_effect=lambda name: "wsl" if name == "wsl" else None),
            mock.patch("colab_runner.os.name", "nt"),
            mock.patch("colab_runner.subprocess.run", return_value=fake_probe),
        ):
            prefix, uses_wsl = runner.resolve_prefix()
        self.assertEqual(prefix, ["wsl", "--exec", "/home/demo/.local/bin/colab"])
        self.assertTrue(uses_wsl)

    def test_exec_script_uses_timeout_zero_and_wsl_path(self):
        runner = ColabRunner()
        runner._prefix = ["wsl", "--exec", "/home/demo/.local/bin/colab"]
        runner._uses_wsl = True
        captured = {}

        def fake_stream(args, *, timeout=None, on_line=None):
            captured["args"] = list(args)
            return "ok"

        with mock.patch.object(runner, "_run_streaming", side_effect=fake_stream):
            runner.exec_script(
                "sess-1",
                Path(r"D:\work\autosub-colab-cli\remote\colab_stt_worker.py"),
                env={"AUTOSUB_STT_MODE": "batch"},
                exec_timeout=0,
            )

        self.assertEqual(
            captured["args"],
            [
                "exec",
                "-s",
                "sess-1",
                "-f",
                "/mnt/d/work/autosub-colab-cli/remote/colab_stt_worker.py",
                "--timeout",
                "0",
                "--env",
                "AUTOSUB_STT_MODE=batch",
            ],
        )

    def test_drivemount_inherits_stdio(self):
        runner = ColabRunner(colab_cmd="colab")
        with mock.patch("colab_runner.subprocess.run", return_value=mock.Mock(returncode=0)) as mocked_run:
            runner.drivemount("sess-2", "/content/drive")
        mocked_run.assert_called_once_with(["colab", "drivemount", "-s", "sess-2", "/content/drive"])

    def test_colab_session_stops_on_exception_unless_keep(self):
        runner = ColabRunner(colab_cmd="colab")
        with (
            mock.patch.object(runner, "new_session") as mocked_new,
            mock.patch.object(runner, "stop_session") as mocked_stop,
        ):
            with self.assertRaises(RuntimeError):
                with colab_session(runner, "s1", gpu="L4", keep_session=False):
                    raise RuntimeError("boom")
            mocked_new.assert_called_once_with("s1", gpu="L4", high_mem=False)
            mocked_stop.assert_called_once_with("s1")

        with (
            mock.patch.object(runner, "new_session"),
            mock.patch.object(runner, "stop_session") as mocked_stop2,
        ):
            with colab_session(runner, "s2", gpu="T4", keep_session=True):
                pass
            mocked_stop2.assert_not_called()

    def test_exec_script_retries_on_connection_lost(self):
        runner = ColabRunner(colab_cmd="colab")
        calls = {"n": 0}

        def flaky_stream(args, *, timeout=None, on_line=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ColabConnectionLostError("lost")
            return "ok"

        with (
            mock.patch.object(runner, "_run_streaming", side_effect=flaky_stream),
            mock.patch("colab_runner.time.sleep"),
        ):
            res = runner.exec_script("s1", Path("remote/colab_stt_worker.py"))
        self.assertEqual(res, "ok")
        self.assertEqual(calls["n"], 2)

    def test_idle_watchdog_kills_silent_process(self):
        import sys
        from colab_runner import ColabIdleTimeoutError

        runner = ColabRunner(colab_cmd=sys.executable)
        with self.assertRaises(ColabIdleTimeoutError):
            runner._run_streaming(["-c", "import time; time.sleep(5)"], idle_timeout=0.35)

    def test_gpu_fallback_chain_on_503_and_no_silent_t4(self):
        from colab_runner import parse_gpu_chain

        self.assertEqual(parse_gpu_chain("L4", "A100,G4,L4"), ["L4", "A100", "G4"])
        runner = ColabRunner(colab_cmd="colab")
        tried = []

        def fake_new(session, *, gpu="L4", high_mem=False):
            tried.append(gpu)
            if gpu == "L4":
                raise RuntimeError("HTTP 503 Service Unavailable")

        with (
            mock.patch.object(runner, "new_session", side_effect=fake_new),
            mock.patch.object(runner, "stop_session") as mocked_stop,
            mock.patch("colab_runner.time.sleep"),
        ):
            with colab_session(runner, "s-fb", gpu="L4", gpu_fallback="A100", provision_retries=1):
                pass
        self.assertEqual(tried, ["L4", "A100"])
        self.assertEqual(runner.last_allocated_gpu, "A100")
        mocked_stop.assert_called_once_with("s-fb")

        # Without T4 in fallback, T4 is never tried automatically
        tried.clear()

        def always_503(session, *, gpu="L4", high_mem=False):
            tried.append(gpu)
            raise RuntimeError("503 capacity exhausted")

        with (
            mock.patch.object(runner, "new_session", side_effect=always_503),
            mock.patch("colab_runner.time.sleep"),
        ):
            with self.assertRaises(RuntimeError):
                with colab_session(runner, "s-no-t4", gpu="L4", gpu_fallback="", provision_retries=2):
                    pass
        self.assertEqual(tried, ["L4", "L4"])
        self.assertNotIn("T4", tried)

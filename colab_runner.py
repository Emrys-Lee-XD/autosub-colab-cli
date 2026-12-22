"""Cross-platform wrapper around google-colab-cli (`colab`), supporting native and WSL execution."""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Sequence

import common
from translation_config import redact


class ColabConnectionLostError(RuntimeError):
    """Raised when google-colab-cli reports WebSocket 'Connection was lost.'."""


class ColabIdleTimeoutError(RuntimeError):
    """Raised when a streaming Colab command emits no output within `idle_timeout`."""


_CAPACITY_ERROR_MARKERS = (
    "503",
    "service unavailable",
    "temporarily unavailable",
    "unavailable",
    "capacity",
    "no backend",
    "cannot currently connect",
)


def parse_gpu_chain(primary: str, fallback_spec: str = "") -> list[str]:
    """Return deduplicated uppercase GPU allocation order [primary, ...fallbacks]."""
    chain: list[str] = []
    for raw in [primary, *(fallback_spec or "").split(",")]:
        item = str(raw or "").strip().upper()
        if item and item not in chain:
            chain.append(item)
    return chain or ["L4"]


def _is_capacity_error(exc: Exception) -> bool:
    text = str(exc or "").lower()
    return any(marker in text for marker in _CAPACITY_ERROR_MARKERS)


_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def win_to_wsl_path(path: Path | str) -> str:
    raw = str(path)
    if raw.startswith("/"):
        return raw
    resolved = str(Path(raw).resolve()) if not _WIN_DRIVE_RE.match(raw) else raw
    match = _WIN_DRIVE_RE.match(resolved)
    if not match:
        return resolved.replace("\\", "/")
    drive = match.group(1).lower()
    rest = match.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def _clean_output(text: str) -> str:
    return redact((text or "").strip())


class ColabRunner:
    """Invokes `google-colab-cli` natively or via `wsl --exec` on Windows."""

    def __init__(self, *, colab_cmd: str = "", wsl_distro: str = "", scratch_dir: Optional[Path] = None):
        self.explicit_cmd = colab_cmd.strip()
        self.wsl_distro = wsl_distro.strip()
        self.scratch_dir = Path(scratch_dir) if scratch_dir else Path(tempfile.gettempdir()) / "autosub-colab-scripts"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self._prefix: Optional[list[str]] = None
        self._uses_wsl: Optional[bool] = None
        self.last_allocated_gpu: str = ""

    def resolve_prefix(self) -> tuple[list[str], bool]:
        if self._prefix is not None and self._uses_wsl is not None:
            return list(self._prefix), self._uses_wsl

        if self.explicit_cmd:
            self._prefix = [self.explicit_cmd]
            self._uses_wsl = False
            return list(self._prefix), False

        native = shutil.which("colab")
        if native:
            self._prefix = [native]
            self._uses_wsl = False
            return list(self._prefix), False

        if os.name == "nt" and shutil.which("wsl"):
            wsl_base = ["wsl"]
            if self.wsl_distro:
                wsl_base.extend(["-d", self.wsl_distro])
            probe = subprocess.run(
                [*wsl_base, "bash", "-lc", 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; command -v colab'],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            colab_path = (probe.stdout or "").strip().splitlines()
            if probe.returncode == 0 and colab_path:
                self._prefix = [*wsl_base, "--exec", colab_path[-1].strip()]
                self._uses_wsl = True
                return list(self._prefix), True

        raise RuntimeError(
            "未找到 `colab` CLI（本机 PATH 与 WSL 中均未找到）。"
            "请先安装 `google-colab-cli` 并完成登录，或通过 --colab_cmd 指定路径。"
        )

    @property
    def uses_wsl(self) -> bool:
        _, uses_wsl = self.resolve_prefix()
        return uses_wsl

    def _local_arg(self, path: Path | str) -> str:
        return win_to_wsl_path(path) if self.uses_wsl else str(Path(path).resolve())

    def _build_cmd(self, *args: str) -> list[str]:
        prefix, _ = self.resolve_prefix()
        return [*prefix, *args]

    def _run_capture(self, args: Sequence[str], *, timeout: Optional[float] = None) -> str:
        cmd = self._build_cmd(*args)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        output = _clean_output((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else ""))
        if proc.returncode != 0:
            raise RuntimeError(f"colab 命令失败 ({proc.returncode}): {' '.join(args)}\n{output}".strip())
        return output

    def _run_streaming(
        self,
        args: Sequence[str],
        *,
        timeout: Optional[float] = None,
        idle_timeout: Optional[float] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> str:
        cmd = self._build_cmd(*args)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        lines: list[str] = []
        conn_lost = threading.Event()
        last_output = [time.monotonic()]

        def reader():
            assert proc.stdout is not None
            for raw in proc.stdout:
                last_output[0] = time.monotonic()
                line = redact(raw.rstrip("\r\n"))
                lines.append(line)
                if "RuntimeError: Connection was lost." in line:
                    conn_lost.set()
                if on_line:
                    on_line(line)
                else:
                    print(f"   [colab] {line}", flush=True)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None
        idle_limit = idle_timeout if idle_timeout and idle_timeout > 0 else None
        try:
            while True:
                now = time.monotonic()
                waits = [1.0]
                if deadline is not None:
                    waits.append(max(0.0, deadline - now))
                if idle_limit is not None:
                    waits.append(max(0.0, idle_limit - (now - last_output[0])))
                slice_wait = min(waits)
                try:
                    code = proc.wait(timeout=slice_wait)
                    break
                except subprocess.TimeoutExpired:
                    if conn_lost.is_set():
                        # google-colab-cli leaves websocket ping threads alive after Connection was lost.
                        time.sleep(2.0)
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=5)
                        raise ColabConnectionLostError(
                            f"colab WebSocket 连接中断（已终止挂起进程）: {' '.join(args)}"
                        )
                    now = time.monotonic()
                    if idle_limit is not None and (now - last_output[0]) >= idle_limit:
                        proc.kill()
                        proc.wait(timeout=5)
                        raise ColabIdleTimeoutError(
                            f"colab 空闲无输出超时 ({idle_limit:.0f}s): {' '.join(args)}"
                        )
                    if deadline is not None and now >= deadline:
                        proc.kill()
                        proc.wait(timeout=5)
                        raise RuntimeError(f"colab 命令超时 ({timeout}s): {' '.join(args)}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            thread.join(timeout=5)
            if proc.stdout:
                proc.stdout.close()

        if code != 0:
            tail = "\n".join(lines[-20:])
            if conn_lost.is_set():
                raise ColabConnectionLostError(f"colab WebSocket 连接中断 ({code}): {' '.join(args)}\n{tail}".strip())
            raise RuntimeError(f"colab 执行失败 ({code}): {' '.join(args)}\n{tail}".strip())
        return "\n".join(lines)

    def version(self) -> str:
        return self._run_capture(["version"], timeout=15)

    def whoami(self) -> str:
        return self._run_capture(["whoami"], timeout=15)

    def usage(self) -> str:
        return self._run_capture(["usage"], timeout=20)

    def sessions(self) -> str:
        return self._run_capture(["sessions"], timeout=20)

    def new_session(self, session: str, *, gpu: str = "L4", high_mem: bool = False) -> str:
        args = ["new", "-s", session]
        gpu_norm = gpu.strip().upper()
        if gpu_norm and gpu_norm != "CPU":
            args.extend(["--gpu", gpu_norm])
        if high_mem:
            args.append("--high-mem")
        return self._run_streaming(args, timeout=300)

    def drivemount(self, session: str, mount_path: str = "/content/drive") -> None:
        cmd = self._build_cmd("drivemount", "-s", session, mount_path)
        if not sys.stdin.isatty():
            common.Log.warn(
                "当前为非交互终端；若尚未完成 Colab Drive OAuth 授权，drivemount 可能会挂起。建议改用 --transport direct。"
            )
        common.Log.info("正在挂载 Google Drive（如弹出授权提示，请按终端提示完成确认）...")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"colab drivemount 失败 ({proc.returncode})")

    def install_packages(self, session: str, packages: Sequence[str], *, timeout: float = 900) -> str:
        if not packages:
            return ""
        return self._run_streaming(["install", "-s", session, *packages], timeout=timeout)

    def upload(self, session: str, local_path: Path, remote_path: str, *, timeout: float = 600) -> str:
        src = self._local_arg(local_path)
        return self._run_capture(["upload", "-s", session, src, remote_path], timeout=timeout)

    def download(self, session: str, remote_path: str, local_path: Path, *, timeout: float = 600) -> str:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        dst = self._local_arg(local_path)
        return self._run_capture(["download", "-s", session, remote_path, dst], timeout=timeout)

    def rm(self, session: str, remote_path: str, *, timeout: float = 60) -> str:
        return self._run_capture(["rm", "-s", session, remote_path], timeout=timeout)

    def restart_kernel(self, session: str) -> str:
        return self._run_capture(["restart-kernel", "-s", session], timeout=60)

    def stop_session(self, session: str) -> str:
        return self._run_capture(["stop", "-s", session], timeout=60)

    def stop_all(self) -> str:
        return self._run_capture(["stop", "--all"], timeout=60)

    def exec_script(
        self,
        session: str,
        local_script: Path,
        *,
        env: Optional[dict[str, str]] = None,
        exec_timeout: float = 0,
        wall_timeout: Optional[float] = None,
        idle_timeout: Optional[float] = None,
        on_line: Optional[Callable[[str], None]] = None,
        retries: int = 3,
    ) -> str:
        script_arg = self._local_arg(local_script)
        args = ["exec", "-s", session, "-f", script_arg, "--timeout", str(exec_timeout)]
        if env:
            for key, value in env.items():
                args.extend(["--env", f"{key}={value}"])
        for attempt in range(1, max(1, retries) + 1):
            try:
                stream_kwargs = {"timeout": wall_timeout, "on_line": on_line}
                if idle_timeout is not None:
                    stream_kwargs["idle_timeout"] = idle_timeout
                return self._run_streaming(args, **stream_kwargs)
            except ColabConnectionLostError as exc:
                if attempt >= retries:
                    raise
                common.Log.warn(f"{exc}；4 秒后重试 ({attempt}/{retries})...")
                time.sleep(4.0)
        raise RuntimeError("Unreachable")

    def exec_code(
        self,
        session: str,
        code: str,
        *,
        env: Optional[dict[str, str]] = None,
        exec_timeout: float = 0,
        wall_timeout: Optional[float] = None,
        idle_timeout: Optional[float] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> str:
        script = self.scratch_dir / f"exec_{uuid.uuid4().hex}.py"
        try:
            script.write_text(code, encoding="utf-8")
            return self.exec_script(
                session,
                script,
                env=env,
                exec_timeout=exec_timeout,
                wall_timeout=wall_timeout,
                idle_timeout=idle_timeout,
                on_line=on_line,
            )
        finally:
            script.unlink(missing_ok=True)


@contextmanager
def colab_session(
    runner: ColabRunner,
    session_name: str,
    *,
    gpu: str = "L4",
    gpu_fallback: str | Sequence[str] = (),
    provision_retries: int = 2,
    provision_backoff: float = 20.0,
    high_mem: bool = False,
    keep_session: bool = False,
):
    """Allocate a Colab session with optional GPU fallback chain and guaranteed `stop_session`."""
    created = False
    interrupted = {"flag": False}
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

    def _on_signal(signum, frame):
        interrupted["flag"] = True
        raise KeyboardInterrupt(f"Signal {signum} received")

    fallback_spec = gpu_fallback if isinstance(gpu_fallback, str) else ",".join(gpu_fallback)
    chain = parse_gpu_chain(gpu, fallback_spec)
    rounds = max(1, int(provision_retries))

    try:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _on_signal)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, _on_signal)
        last_exc: Optional[Exception] = None
        allocated = ""
        for round_idx in range(1, rounds + 1):
            for candidate in chain:
                try:
                    common.Log.step(f"Provisioning Colab VM (session={session_name}, gpu={candidate})")
                    runner.new_session(session_name, gpu=candidate, high_mem=high_mem)
                    created = True
                    allocated = candidate
                    runner.last_allocated_gpu = candidate
                    common.Log.success(f"Colab session ready: {session_name}")
                    break
                except Exception as exc:
                    last_exc = exc
                    if not _is_capacity_error(exc):
                        raise
                    common.Log.warn(f"GPU {candidate} 暂不可用/503：{redact(exc)}")
            if created:
                break
            if round_idx < rounds:
                wait_s = max(0.0, float(provision_backoff) * round_idx)
                common.Log.warn(
                    f"候选 GPU ({','.join(chain)}) 本轮均不可用；{wait_s:.0f}s 后重试 ({round_idx}/{rounds})..."
                )
                if wait_s > 0:
                    time.sleep(wait_s)
        if not created:
            assert last_exc is not None
            raise last_exc
        if allocated != chain[0]:
            common.Log.info(f"已自动切换至备用 GPU: {allocated}")
        yield session_name
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if created and not keep_session:
            try:
                common.Log.info(f"Stopping Colab session to save compute units: {session_name}")
                runner.stop_session(session_name)
                common.Log.success(f"Colab session stopped: {session_name}")
            except Exception as exc:
                common.Log.warn(f"Failed to stop Colab session {session_name}: {exc}")
        elif created and keep_session:
            common.Log.warn(f"Keeping Colab session running as requested (--keep_session): {session_name}")

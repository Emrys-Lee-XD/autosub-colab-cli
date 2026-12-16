"""Shared logging, state I/O, workspace, and SRT validation helpers."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional, List

from language_config import normalized_text
from srt_utils import read_srt

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".m4v", ".webm", ".ts"}
WORKSPACE_ROOT_NAME = ".autosub_work"
WORKSPACE_MARKER_NAME = ".autosub-owned.json"


class Log:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"

    @staticmethod
    def _emit(text: str) -> None:
        out = sys.stdout
        try:
            print(text, file=out, flush=True)
        except UnicodeEncodeError:
            enc = getattr(out, "encoding", None) or "utf-8"
            safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
            print(safe, file=out, flush=True)

    @staticmethod
    def step(msg):
        Log._emit(f"\n{Log.BOLD}{Log.CYAN}>> {msg}{Log.RESET}")

    @staticmethod
    def info(msg):
        Log._emit(f"   {msg}")

    @staticmethod
    def success(msg):
        Log._emit(f"{Log.GREEN}   [OK] {msg}{Log.RESET}")

    @staticmethod
    def warn(msg):
        Log._emit(f"{Log.YELLOW}   [WARN] {msg}{Log.RESET}")

    @staticmethod
    def error(msg):
        Log._emit(f"{Log.RED}   [ERROR] {msg}{Log.RESET}")

    @staticmethod
    def retry(msg):
        Log._emit(f"{Log.MAGENTA}   [RETRY] {msg}{Log.RESET}")


if os.name == "nt" and sys.stdout.isatty():
    os.system("color")


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd: List[str], cwd: Optional[Path] = None, dry_run: bool = False,
        timeout_seconds: Optional[int] = None) -> None:
    if dry_run:
        Log.info("[dry-run] " + " ".join(cmd))
        return
    try:
        p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Subprocess timed out after {timeout_seconds}s: {' '.join(cmd)}") from exc
    if p.returncode != 0:
        raise RuntimeError(f"Subprocess failed: {' '.join(cmd)}")


def ffprobe_duration_seconds(video: Path) -> Optional[float]:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video),
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=30).strip()
        return float(out) if out else None
    except Exception:
        return None


def video_identity(video: Path, sample_size: int = 64 * 1024) -> dict:
    stat = video.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    with video.open("rb") as stream:
        digest.update(stream.read(sample_size))
        if stat.st_size > sample_size:
            stream.seek(max(0, stat.st_size - sample_size))
            digest.update(stream.read(sample_size))
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_sha256": digest.hexdigest(),
    }


def hide_output(path: Path) -> None:
    if os.name != "nt" or not path.exists():
        return
    try:
        subprocess.run(["attrib", "+h", str(path)], check=False, capture_output=True, text=True)
    except Exception:
        pass


def unhide_output(path: Path) -> None:
    if os.name != "nt" or not path.exists():
        return
    try:
        subprocess.run(["attrib", "-h", "-r", str(path)], check=False, capture_output=True, text=True)
    except Exception:
        pass


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unhide_output(path)
    atomic_write_json(path, state)
    hide_output(path)


def append_log(log_path: Optional[Path], target: Path, event: str, **fields) -> None:
    if not log_path:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    unhide_output(log_path)
    row = {
        "time": now_text(),
        "video": str(target.resolve()),
        "event": event,
        **fields,
    }
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    hide_output(log_path)


def move_replace(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        unhide_output(dst)
    os.replace(src, dst)


def backup_existing(path: Path, label: str) -> Path:
    unhide_output(path)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.stem}.{label}.{stamp}{path.suffix}")
    if backup.exists():
        backup = path.with_name(f"{path.stem}.{label}.{stamp}.{uuid.uuid4().hex[:8]}{path.suffix}")
    shutil.move(str(path), str(backup))
    Log.warn(f"Existing file preserved as backup: {backup.name}")
    return backup


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "default"


def path_fingerprint(path: Path) -> str:
    normalized = str(path.resolve()).casefold().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:12]


def workspace_path(video: Path) -> Path:
    identity_hash = hashlib.sha256(json.dumps(video_identity(video), sort_keys=True).encode()).hexdigest()[:12]
    name = f"{safe_filename(video.stem)}.{path_fingerprint(video)}.{identity_hash}"
    return video.parent / WORKSPACE_ROOT_NAME / name


def prepare_workspace(video: Path) -> Path:
    work_dir = workspace_path(video)
    marker = work_dir / WORKSPACE_MARKER_NAME
    expected = str(video.resolve())

    if work_dir.exists():
        marker_data = load_state(marker)
        if marker_data.get("video") != expected:
            raise RuntimeError(f"Refusing to reuse unowned workspace: {work_dir}")
    else:
        work_dir.mkdir(parents=True)
        atomic_write_json(marker, {"video": expected, "created_at": now_text()})

    hide_output(work_dir.parent)
    return work_dir


def cleanup_workspace(video: Path, work_dir: Path) -> bool:
    expected = workspace_path(video)
    marker = work_dir / WORKSPACE_MARKER_NAME
    if work_dir.resolve() != expected.resolve():
        Log.warn(f"Workspace path check failed; preserving: {work_dir}")
        return False
    marker_data = load_state(marker)
    if marker_data.get("video") != str(video.resolve()):
        Log.warn(f"Workspace ownership marker missing or invalid; preserving: {work_dir}")
        return False

    try:
        shutil.rmtree(work_dir)
    except OSError as exc:
        Log.warn(f"Could not clean workspace; preserving remaining files: {work_dir} ({exc})")
        return False
    try:
        work_dir.parent.rmdir()
    except OSError:
        pass
    return True


def source_ready(path: Path) -> bool:
    try:
        return bool(read_srt(path))
    except (OSError, ValueError):
        return False


def valid_translation(source: Path, output: Path, source_language: str, mode: str, *, source_encoding="auto") -> bool:
    try:
        originals, result = read_srt(source, encoding=source_encoding), read_srt(output)
    except (OSError, ValueError):
        return False
    if len(originals) != len(result):
        return False
    for original, translated in zip(originals, result):
        if original[:3] != translated[:3]:
            return False
        if mode == "bilingual":
            lines = translated[3].splitlines()
            if len(lines) != 2 or lines[0] != normalized_text(original[3], source_language) or not lines[1].strip():
                return False
        elif not translated[3].strip():
            return False
    return True


def cached_translations(state, source, desired_output, translation_key, source_language, *, source_encoding="auto"):
    records = state.get("outputs", {}) if isinstance(state.get("outputs"), dict) else {}
    for raw_path, record in records.items():
        candidate = Path(raw_path)
        if candidate == desired_output or not isinstance(record, dict) or record.get("translation_identity") != translation_key:
            continue
        if not candidate.is_file() or record.get("sha256") != file_sha256(candidate):
            continue
        mode = "bilingual" if candidate.name.endswith(".bilingual.srt") else "translated"
        if not valid_translation(source, candidate, source_language, mode, source_encoding=source_encoding):
            continue
        blocks = read_srt(candidate)
        return [block[3].splitlines()[1] if mode == "bilingual" else block[3] for block in blocks]
    return None


def render_translations(path, source, translations, source_language, target_language, mode, *, source_encoding="auto"):
    blocks = read_srt(source, encoding=source_encoding)
    if len(blocks) != len(translations):
        raise RuntimeError("Cached translation count mismatch")
    tmp = Path(path).with_name(f".{Path(path).name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for block, translated in zip(blocks, translations):
                text = normalized_text(translated, target_language)
                body = (normalized_text(block[3], source_language) + "\n" + text
                        if mode == "bilingual" else text)
                stream.write(f"{block[0]}\n{block[1]} --> {block[2]}\n{body}\n\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

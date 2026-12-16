"""Dual file transport layer: Google Drive (mount / API) and direct Colab transfer."""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
import string
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import common
from colab_runner import ColabRunner

DRIVE_FOLDER_CANDIDATES = ("我的云端硬盘", "My Drive")


def detect_local_drive_root(explicit: str = "") -> Optional[Path]:
    """Locate local Google Drive for Desktop root (e.g. Z:\\我的云端硬盘)."""
    if explicit and explicit.strip():
        candidate = Path(explicit.strip()).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
        raise RuntimeError(f"指定的本地 Drive 目录不存在：{explicit}")

    env_root = os.environ.get("AUTOSUB_DRIVE_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser()
        if candidate.is_dir():
            return candidate.resolve()

    if os.name == "nt":
        # Check Z: first since Drive for Desktop commonly maps to Z:/G:
        letters = ["Z", "G"] + [c for c in string.ascii_uppercase if c not in ("A", "B", "C", "G", "Z")]
        for letter in letters:
            root = Path(f"{letter}:\\")
            if not root.exists():
                continue
            for name in DRIVE_FOLDER_CANDIDATES:
                sub = root / name
                if sub.is_dir():
                    return sub
    else:
        for base in (Path("/mnt/z"), Path("/mnt/g"), Path.home() / "Google Drive"):
            if not base.exists():
                continue
            for name in DRIVE_FOLDER_CANDIDATES:
                sub = base / name
                if sub.is_dir():
                    return sub
    return None


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


class BaseTransport(ABC):
    """Abstract interface for staging audio/SRTs between local machine and Colab."""

    name: str = "base"

    def __init__(self, batch_id: str):
        self.batch_id = batch_id
        self._runner: Optional[ColabRunner] = None
        self._session: Optional[str] = None

    @property
    @abstractmethod
    def remote_batch_dir(self) -> str:
        """POSIX path inside the Colab VM."""

    def remote_path(self, rel_path: str) -> str:
        rel = rel_path.strip("/").replace("\\", "/")
        return posixpath.join(self.remote_batch_dir, rel) if rel else self.remote_batch_dir

    @abstractmethod
    def prepare_remote(self, runner: ColabRunner, session: str) -> None:
        """Make `remote_batch_dir` accessible on the running Colab VM."""

    @abstractmethod
    def upload_file(self, local_path: Path, rel_path: str) -> dict:
        """Upload/stage a local file and return {rel_path, size, sha256}."""

    @abstractmethod
    def upload_json(self, data: dict, rel_path: str) -> dict:
        """Write JSON payload atomically to the remote batch area."""

    @abstractmethod
    def wait_and_download_file(
        self,
        rel_path: str,
        local_dst: Path,
        *,
        expected_sha256: Optional[str] = None,
        timeout: float = 300,
    ) -> Path:
        """Wait until the remote output file is ready, verify hash, and copy to `local_dst`."""

    @abstractmethod
    def read_remote_json(self, rel_path: str, *, timeout: float = 300) -> Optional[dict]:
        """Read a JSON status file produced by Colab."""

    @abstractmethod
    def delete_remote_file(self, rel_path: str) -> None:
        """Remove a single intermediate file."""

    @abstractmethod
    def cleanup_batch(self) -> None:
        """Remove all intermediate files and the batch directory."""


class DriveMountTransport(BaseTransport):
    """Uses local Google Drive for Desktop mount + Colab `drivemount`."""

    name = "drive-mount"

    def __init__(
        self,
        batch_id: str,
        local_drive_root: Path,
        *,
        drive_folder: str = "autosub_colab_jobs",
        drive_mount_path: str = "/content/drive",
        sync_timeout: float = 300,
    ):
        super().__init__(batch_id)
        self.local_drive_root = Path(local_drive_root)
        self.drive_folder = drive_folder.strip("/\\") or "autosub_colab_jobs"
        self.drive_mount_path = drive_mount_path.rstrip("/") or "/content/drive"
        self.sync_timeout = sync_timeout
        self.local_batch_dir = self.local_drive_root / self.drive_folder / self.batch_id
        self.local_batch_dir.mkdir(parents=True, exist_ok=True)

    @property
    def remote_batch_dir(self) -> str:
        return posixpath.join(self.drive_mount_path, "MyDrive", self.drive_folder, self.batch_id)

    def _local_path(self, rel_path: str) -> Path:
        clean = Path(*[part for part in rel_path.replace("\\", "/").split("/") if part and part != "."])
        return self.local_batch_dir / clean

    def prepare_remote(self, runner: ColabRunner, session: str) -> None:
        self._runner = runner
        self._session = session
        mounted_check = (
            "import os, pathlib, sys\n"
            f"p = pathlib.Path({self.drive_mount_path!r}) / 'MyDrive'\n"
            "sys.exit(0 if p.is_dir() else 2)\n"
        )
        try:
            runner.exec_code(session, mounted_check, exec_timeout=30, wall_timeout=60)
            common.Log.info(f"Colab Drive already mounted at {self.drive_mount_path}")
        except RuntimeError:
            runner.drivemount(session, self.drive_mount_path)

        # Ensure batch dir exists on remote side (creating from Colab if DriveFS hasn't pushed empty dir yet)
        # and verify visibility of a probe file written locally.
        probe_rel = f".sync_probe_{uuid.uuid4().hex[:8]}.txt"
        probe_local = self._local_path(probe_rel)
        probe_local.write_text("ok", encoding="utf-8")
        common.Log.info(f"Waiting for Google Drive sync into Colab: {self.remote_batch_dir}")
        wait_code = f"""
import os, pathlib, time
target = pathlib.Path({self.remote_path(probe_rel)!r})
deadline = time.monotonic() + {float(self.sync_timeout)}
while time.monotonic() < deadline:
    if target.is_file() and target.read_text(encoding="utf-8") == "ok":
        print("Drive sync verified:", target.parent, flush=True)
        break
    time.sleep(2.0)
else:
    raise TimeoutError(f"Timed out waiting for Drive sync: {{target}}")
"""
        try:
            runner.exec_code(session, wait_code, exec_timeout=self.sync_timeout + 30)
        finally:
            probe_local.unlink(missing_ok=True)

    def upload_file(self, local_path: Path, rel_path: str) -> dict:
        local_path = Path(local_path).resolve()
        dst = self._local_path(rel_path)
        _atomic_copy(local_path, dst)
        return {
            "rel_path": rel_path.replace("\\", "/"),
            "size": local_path.stat().st_size,
            "sha256": common.file_sha256(local_path),
        }

    def upload_json(self, data: dict, rel_path: str) -> dict:
        dst = self._local_path(rel_path)
        common.atomic_write_json(dst, data)
        return {
            "rel_path": rel_path.replace("\\", "/"),
            "size": dst.stat().st_size,
            "sha256": common.file_sha256(dst),
        }

    def _wait_local_ready(
        self,
        path: Path,
        *,
        expected_sha256: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Path:
        limit = self.sync_timeout if timeout is None else timeout
        deadline = time.monotonic() + limit
        last_size = -1
        while time.monotonic() < deadline:
            if path.is_file():
                try:
                    size = path.stat().st_size
                    if expected_sha256:
                        if common.file_sha256(path) == expected_sha256:
                            return path
                    elif size > 0 and size == last_size:
                        return path
                    last_size = size
                except OSError:
                    pass
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for Drive synced file: {path}")

    def wait_and_download_file(
        self,
        rel_path: str,
        local_dst: Path,
        *,
        expected_sha256: Optional[str] = None,
        timeout: float = 300,
    ) -> Path:
        src = self._local_path(rel_path)
        self._wait_local_ready(src, expected_sha256=expected_sha256, timeout=timeout or self.sync_timeout)
        _atomic_copy(src, local_dst)
        return local_dst

    def read_remote_json(self, rel_path: str, *, timeout: float = 300) -> Optional[dict]:
        path = self._local_path(rel_path)
        limit = self.sync_timeout if timeout is None else timeout
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except (OSError, ValueError):
                    pass
            time.sleep(1.0)
        return None

    def delete_remote_file(self, rel_path: str) -> None:
        local_target = self._local_path(rel_path)
        local_target.unlink(missing_ok=True)
        if self._runner and self._session:
            remote_target = self.remote_path(rel_path)
            code = f"import pathlib; pathlib.Path({remote_target!r}).unlink(missing_ok=True)\n"
            try:
                self._runner.exec_code(self._session, code, exec_timeout=30, wall_timeout=60)
            except Exception:
                pass

    def cleanup_batch(self) -> None:
        if self._runner and self._session:
            code = (
                "import shutil, pathlib\n"
                f"shutil.rmtree(pathlib.Path({self.remote_batch_dir!r}), ignore_errors=True)\n"
            )
            try:
                self._runner.exec_code(self._session, code, exec_timeout=60, wall_timeout=90)
            except Exception as exc:
                common.Log.warn(f"Remote Drive cleanup warning: {exc}")
        shutil.rmtree(self.local_batch_dir, ignore_errors=True)
        try:
            self.local_batch_dir.parent.rmdir()
        except OSError:
            pass


class DriveApiTransport(BaseTransport):
    """Google Drive REST API v3 transport for users without Google Drive for Desktop."""

    name = "drive-api"
    SCOPES = ["https://www.googleapis.com/auth/drive.file"]

    def __init__(
        self,
        batch_id: str,
        *,
        drive_folder: str = "autosub_colab_jobs",
        drive_mount_path: str = "/content/drive",
        credentials_path: str = "",
        token_path: str = "",
        sync_timeout: float = 300,
    ):
        super().__init__(batch_id)
        self.drive_folder = drive_folder.strip("/\\") or "autosub_colab_jobs"
        self.drive_mount_path = drive_mount_path.rstrip("/") or "/content/drive"
        self.credentials_path = credentials_path.strip()
        self.token_path = token_path.strip() or str(Path.home() / ".config" / "autosub-colab" / "drive_token.json")
        self.sync_timeout = sync_timeout
        self._service = None
        self._folder_cache: dict[str, str] = {}

    @property
    def remote_batch_dir(self) -> str:
        return posixpath.join(self.drive_mount_path, "MyDrive", self.drive_folder, self.batch_id)

    def _client(self):
        if self._service is not None:
            return self._service
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise RuntimeError(
                "Drive API 传输需要安装 `google-api-python-client` 与 `google-auth-oauthlib`：\n"
                "  pip install -r requirements-drive-api.txt\n"
                "或安装 Google Drive for Desktop 挂载本地云端硬盘，或改用 `--transport direct`。"
            ) from exc

        creds = None
        token_file = Path(self.token_path).expanduser()
        if token_file.is_file():
            creds = Credentials.from_authorized_user_file(str(token_file), self.SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not self.credentials_path or not Path(self.credentials_path).expanduser().is_file():
                    raise RuntimeError(
                        "使用 `--drive_backend api` 需要 OAuth 客户端凭据 JSON（--drive_credentials）。\n"
                        "如不想配置 OAuth，可直接使用 Google Drive for Desktop 挂载或 `--transport direct`。"
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(Path(self.credentials_path).expanduser()), self.SCOPES
                )
                creds = flow.run_local_server(port=0)
            token_file.parent.mkdir(parents=True, exist_ok=True)
            token_file.write_text(creds.to_json(), encoding="utf-8")
        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def _ensure_folder(self, name: str, parent_id: Optional[str] = None) -> str:
        cache_key = f"{parent_id or 'root'}/{name}"
        if cache_key in self._folder_cache:
            return self._folder_cache[cache_key]
        service = self._client()
        safe_name = name.replace("'", "\\'")
        query = f"name='{safe_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        if parent_id:
            query += f" and '{parent_id}' in parents"
        resp = service.files().list(q=query, fields="files(id, name)", pageSize=5).execute()
        files = resp.get("files", [])
        if files:
            folder_id = files[0]["id"]
        else:
            meta = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
            if parent_id:
                meta["parents"] = [parent_id]
            folder_id = service.files().create(body=meta, fields="id").execute()["id"]
        self._folder_cache[cache_key] = folder_id
        return folder_id

    def _ensure_rel_parent(self, rel_path: str) -> tuple[str, str]:
        root_id = self._ensure_folder(self.drive_folder)
        batch_id_folder = self._ensure_folder(self.batch_id, root_id)
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
        parent_id = batch_id_folder
        for folder in parts[:-1]:
            parent_id = self._ensure_folder(folder, parent_id)
        return parent_id, parts[-1]

    def _find_file(self, rel_path: str) -> Optional[dict]:
        service = self._client()
        parent_id, name = self._ensure_rel_parent(rel_path)
        safe_name = name.replace("'", "\\'")
        query = f"name='{safe_name}' and '{parent_id}' in parents and trashed=false"
        resp = service.files().list(q=query, fields="files(id, name, size, md5Checksum)", pageSize=5).execute()
        files = resp.get("files", [])
        return files[0] if files else None

    def prepare_remote(self, runner: ColabRunner, session: str) -> None:
        self._runner = runner
        self._session = session
        mounted_check = (
            "import pathlib, sys\n"
            f"sys.exit(0 if (pathlib.Path({self.drive_mount_path!r}) / 'MyDrive').is_dir() else 2)\n"
        )
        try:
            runner.exec_code(session, mounted_check, exec_timeout=30, wall_timeout=60)
        except RuntimeError:
            runner.drivemount(session, self.drive_mount_path)
        self._ensure_folder(self.batch_id, self._ensure_folder(self.drive_folder))

    def upload_file(self, local_path: Path, rel_path: str) -> dict:
        from googleapiclient.http import MediaFileUpload

        service = self._client()
        local_path = Path(local_path).resolve()
        parent_id, name = self._ensure_rel_parent(rel_path)
        existing = self._find_file(rel_path)
        media = MediaFileUpload(str(local_path), resumable=True)
        if existing:
            service.files().update(fileId=existing["id"], media_body=media).execute()
        else:
            service.files().create(body={"name": name, "parents": [parent_id]}, media_body=media).execute()
        return {
            "rel_path": rel_path.replace("\\", "/"),
            "size": local_path.stat().st_size,
            "sha256": common.file_sha256(local_path),
        }

    def upload_json(self, data: dict, rel_path: str) -> dict:
        import tempfile

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp_path = Path(tmp.name)
        try:
            return self.upload_file(tmp_path, rel_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def wait_and_download_file(
        self,
        rel_path: str,
        local_dst: Path,
        *,
        expected_sha256: Optional[str] = None,
        timeout: float = 300,
    ) -> Path:
        from googleapiclient.http import MediaIoBaseDownload

        service = self._client()
        deadline = time.monotonic() + (timeout or self.sync_timeout)
        info = None
        while time.monotonic() < deadline:
            info = self._find_file(rel_path)
            if info and int(info.get("size", 0)) > 0:
                break
            time.sleep(2.0)
        if not info:
            raise TimeoutError(f"Timed out waiting for Drive API file: {rel_path}")

        local_dst = Path(local_dst)
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dst.with_name(f".{local_dst.name}.{uuid.uuid4().hex}.tmp")
        try:
            request = service.files().get_media(fileId=info["id"])
            with tmp.open("wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            if expected_sha256 and common.file_sha256(tmp) != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch on downloaded Drive file: {rel_path}")
            os.replace(tmp, local_dst)
        finally:
            tmp.unlink(missing_ok=True)
        return local_dst

    def read_remote_json(self, rel_path: str, *, timeout: float = 300) -> Optional[dict]:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self.wait_and_download_file(rel_path, tmp_path, timeout=timeout)
            return json.loads(tmp_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        finally:
            tmp_path.unlink(missing_ok=True)

    def delete_remote_file(self, rel_path: str) -> None:
        info = self._find_file(rel_path)
        if info:
            self._client().files().delete(fileId=info["id"]).execute()

    def cleanup_batch(self) -> None:
        try:
            root_id = self._ensure_folder(self.drive_folder)
            batch_id_folder = self._ensure_folder(self.batch_id, root_id)
            self._client().files().delete(fileId=batch_id_folder).execute()
        except Exception as exc:
            common.Log.warn(f"Drive API cleanup warning: {exc}")


class DirectTransport(BaseTransport):
    """Direct upload/download to/from the Colab VM via `colab upload`/`colab download`."""

    name = "direct"

    def __init__(self, batch_id: str, runner: ColabRunner, *, scratch_dir: Optional[Path] = None):
        super().__init__(batch_id)
        self._runner = runner
        self._pending_uploads: list[tuple[Path, str]] = []
        self._prepared = False
        self.scratch_dir = Path(scratch_dir) if scratch_dir else runner.scratch_dir / f"direct_{batch_id}"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    @property
    def remote_batch_dir(self) -> str:
        return posixpath.join("/content/autosub_work", self.batch_id)

    def prepare_remote(self, runner: ColabRunner, session: str) -> None:
        self._runner = runner
        self._session = session
        mkdir_code = (
            "import pathlib\n"
            f"base = pathlib.Path({self.remote_batch_dir!r})\n"
            "for sub in ('audio', 'source', 'out', 'status', 'checkpoints'):\n"
            "    (base / sub).mkdir(parents=True, exist_ok=True)\n"
        )
        runner.exec_code(session, mkdir_code, exec_timeout=60, wall_timeout=90)
        self._prepared = True
        for local_path, rel_path in self._pending_uploads:
            self._upload_now(local_path, rel_path)
        self._pending_uploads.clear()

    def _upload_now(self, local_path: Path, rel_path: str) -> None:
        assert self._runner and self._session
        remote_target = self.remote_path(rel_path)
        parent = posixpath.dirname(remote_target)
        self._runner.exec_code(
            self._session,
            f"import pathlib; pathlib.Path({parent!r}).mkdir(parents=True, exist_ok=True)\n",
            exec_timeout=30,
            wall_timeout=60,
        )
        self._runner.upload(self._session, local_path, remote_target)

    def upload_file(self, local_path: Path, rel_path: str) -> dict:
        local_path = Path(local_path).resolve()
        if self._prepared and self._session:
            self._upload_now(local_path, rel_path)
        else:
            # Stage path until Colab session exists
            staged = self.scratch_dir / rel_path.replace("/", os.sep)
            _atomic_copy(local_path, staged)
            self._pending_uploads.append((staged, rel_path))
        return {
            "rel_path": rel_path.replace("\\", "/"),
            "size": local_path.stat().st_size,
            "sha256": common.file_sha256(local_path),
        }

    def upload_json(self, data: dict, rel_path: str) -> dict:
        staged = self.scratch_dir / rel_path.replace("/", os.sep)
        common.atomic_write_json(staged, data)
        if self._prepared and self._session:
            self._upload_now(staged, rel_path)
        else:
            self._pending_uploads.append((staged, rel_path))
        return {
            "rel_path": rel_path.replace("\\", "/"),
            "size": staged.stat().st_size,
            "sha256": common.file_sha256(staged),
        }

    def wait_and_download_file(
        self,
        rel_path: str,
        local_dst: Path,
        *,
        expected_sha256: Optional[str] = None,
        timeout: float = 300,
    ) -> Path:
        assert self._runner and self._session
        local_dst = Path(local_dst)
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_dst.with_name(f".{local_dst.name}.{uuid.uuid4().hex}.tmp")
        try:
            self._runner.download(self._session, self.remote_path(rel_path), tmp, timeout=max(60, timeout))
            if expected_sha256 and common.file_sha256(tmp) != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch on downloaded file: {rel_path}")
            os.replace(tmp, local_dst)
        finally:
            tmp.unlink(missing_ok=True)
        return local_dst

    def read_remote_json(self, rel_path: str, *, timeout: float = 300) -> Optional[dict]:
        tmp = self.scratch_dir / f".dl_{uuid.uuid4().hex}.json"
        try:
            self.wait_and_download_file(rel_path, tmp, timeout=timeout)
            data = json.loads(tmp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None
        finally:
            tmp.unlink(missing_ok=True)

    def delete_remote_file(self, rel_path: str) -> None:
        if self._runner and self._session:
            try:
                self._runner.rm(self._session, self.remote_path(rel_path))
            except Exception:
                pass

    def cleanup_batch(self) -> None:
        if self._runner and self._session:
            try:
                self._runner.exec_code(
                    self._session,
                    f"import shutil, pathlib; shutil.rmtree(pathlib.Path({self.remote_batch_dir!r}), ignore_errors=True)\n",
                    exec_timeout=30,
                    wall_timeout=60,
                )
            except Exception:
                pass
        shutil.rmtree(self.scratch_dir, ignore_errors=True)


def create_transport(args, runner: ColabRunner, batch_id: str) -> BaseTransport:
    transport = getattr(args, "transport", "drive")
    if transport == "direct":
        return DirectTransport(batch_id, runner)

    backend = getattr(args, "drive_backend", "auto")
    drive_folder = getattr(args, "drive_folder", "autosub_colab_jobs")
    drive_mount_path = getattr(args, "drive_mount_path", "/content/drive")
    sync_timeout = float(getattr(args, "drive_sync_timeout", 300))

    if backend in ("auto", "mount"):
        local_root = detect_local_drive_root(getattr(args, "drive_local_root", ""))
        if local_root is not None:
            return DriveMountTransport(
                batch_id,
                local_root,
                drive_folder=drive_folder,
                drive_mount_path=drive_mount_path,
                sync_timeout=sync_timeout,
            )
        if backend == "mount":
            raise RuntimeError(
                "未检测到本地 Google Drive 挂载目录（例如 Z:\\我的云端硬盘 或 Z:\\My Drive）。"
                "请指定 --drive_local_root，或改用 --drive_backend api / --transport direct。"
            )

    return DriveApiTransport(
        batch_id,
        drive_folder=drive_folder,
        drive_mount_path=drive_mount_path,
        credentials_path=getattr(args, "drive_credentials", ""),
        token_path=getattr(args, "drive_token_path", ""),
        sync_timeout=sync_timeout,
    )

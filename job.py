"""Local job state, audio extraction, SRT commit, and validation for Colab pipelines."""
from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

import audio_extract
import common
from language_config import output_identity, output_path, source_path, stt_identity, translation_identity
from srt_utils import read_srt
from translation_config import TranslationConfig, redact


class ColabJob:
    def __init__(self, inp, args, script_dir, store, checkpoint_dir):
        self.inp = Path(inp).resolve()
        self.args = copy.copy(args)
        self.translation = TranslationConfig.from_values(self.args)
        self.script_dir = Path(script_dir)
        self.store = store
        self.checkpoint_dir = Path(checkpoint_dir)
        self.job_id = common.path_fingerprint(self.inp)
        self.is_srt = self.inp.suffix.lower() == ".srt"
        self.srt_encoding = getattr(self.args, "srt_encoding", "auto") if self.is_srt else "auto"
        self.args.srt_encoding = self.srt_encoding
        self.audio_format = getattr(self.args, "audio_format", "flac")
        self.video_id = self.input_identity()
        self.stt_key = None if self.is_srt else stt_identity(args)
        self.original = self.inp if self.is_srt else source_path(self.inp, args.source_language)
        self.output = output_path(self.inp, args.target_language, args.output_mode)
        self.state = store.get(self.inp)
        self.phase = "pending"
        self.started = False
        self.work_dir: Path | None = None
        self.audio_file: Path | None = None
        self.audio_proof: Path | None = None
        self.output_tmp: Path | None = None
        self.cached = None
        self.source_hash = None
        self.translation_key = None
        self.render_key = None
        self.checkpoint: Path | None = None
        self.error: str | None = None
        self.audio_upload_meta: dict | None = None
        self.source_upload_meta: dict | None = None
        self.prepare()

    def input_identity(self):
        return {"source_sha256": common.file_sha256(self.inp)} if self.is_srt else common.video_identity(self.inp)

    def ensure_unchanged(self):
        if self.input_identity() != self.video_id:
            raise RuntimeError(f"Input changed while processing; existing results preserved: {self.inp}")

    def prepare(self):
        args, state = self.args, self.state
        matches = state.get("video_identity") == self.video_id
        if self.is_srt:
            try:
                valid = bool(read_srt(self.original, encoding=self.srt_encoding))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"输入 SRT 无法读取：{exc}") from exc
        else:
            valid = common.source_ready(self.original)
        self.source_hash = common.file_sha256(self.original) if valid else None

        reusable = self.is_srt or (
            matches
            and valid
            and state.get("stt_identity") == self.stt_key
            and state.get("source_sha256") == self.source_hash
        )
        key = translation_identity(args, self.source_hash) if self.source_hash else None
        render_key = output_identity(args, self.source_hash) if self.source_hash else None
        records = state.get("outputs", {})
        record = records.get(str(self.output)) if isinstance(records, dict) else None

        if self.output.exists() and not args.force:
            if (
                matches
                and reusable
                and isinstance(record, dict)
                and record.get("translation_identity") == key
                and record.get("output_identity") == render_key
                and record.get("sha256") == common.file_sha256(self.output)
                and common.valid_translation(
                    self.original,
                    self.output,
                    args.source_language,
                    args.output_mode,
                    source_encoding=self.srt_encoding,
                )
            ):
                self.phase = "complete"
                return
            if not (matches and isinstance(record, dict)):
                raise RuntimeError(f"Existing output has unknown provenance: {self.output}. Use --force to back it up.")

        empty_source = not self.original.exists() or (
            not valid and not self.original.read_text(encoding="utf-8-sig").strip()
        )
        if (
            not self.is_srt
            and not args.force
            and not args.retry_no_text
            and matches
            and empty_source
            and state.get("status") == "no_text"
            and state.get("stt_identity") == self.stt_key
        ):
            self.phase = "no_text"
            return

        known_source = matches and state.get("stt_identity") and state.get("source_sha256") == self.source_hash
        if valid and not reusable and not self.is_srt and not (args.force or known_source):
            raise RuntimeError(
                f"Existing source subtitles have unknown provenance: {self.original}. Use --force to back them up."
            )
        empty_known = matches and state.get("status") == "no_text" and empty_source
        if (
            self.original.exists()
            and not valid
            and not self.is_srt
            and not (args.force or args.retry_no_text or empty_known)
        ):
            raise RuntimeError(
                f"Existing source subtitles are empty or invalid: {self.original}. Use --retry_no_text or --force."
            )

        if self.is_srt or (reusable and not args.force):
            self.phase = "source_ready"
        self.cached = (
            common.cached_translations(
                state,
                self.original,
                self.output,
                key,
                args.source_language,
                source_encoding=self.srt_encoding,
            )
            if reusable and matches and not args.force
            else None
        )
        if not args.dry_run and self.cached is None:
            self.translation.validate_auth()

    def save(self, **fields):
        self.state = self.store.update(self.inp, video_identity=self.video_id, **fields)

    def log(self, event, **fields):
        self.store.log(self.inp, event, job_id=self.job_id, **fields)

    def start(self):
        if self.started:
            return
        self.ensure_unchanged()
        self.work_dir = common.prepare_workspace(self.inp)
        self.audio_file = self.work_dir / f"{self.inp.stem}.stt.{self.audio_format}"
        self.audio_proof = self.work_dir / "audio.done.json"
        self.output_tmp = self.work_dir / f"{uuid.uuid4().hex}.translated.srt"
        self.started = True

        if self.phase == "pending" and not self.args.force:
            audio = self.state.get("audio", {})
            if (
                isinstance(audio, dict)
                and audio.get("identity") == self.audio_identity()
                and audio.get("path") == str(self.audio_file)
                and self.audio_file.is_file()
                and audio.get("size") == self.audio_file.stat().st_size
                and audio_extract.valid_audio(self.audio_file)
            ):
                self.phase = "audio_ready"
            elif (
                self.state.get("audio_attempt") == self.audio_identity()
                and self.state.get("video_identity") == self.video_id
                and self.audio_completed()
            ):
                self.commit_audio()

        self.save(
            status=self.phase,
            stage=self.phase,
            error=None,
            stt_identity=self.stt_key,
            work_dir=str(self.work_dir),
        )
        if self.phase == "source_ready" and not self.is_srt and not self.args.keep_workspace:
            if self.audio_file:
                self.audio_file.unlink(missing_ok=True)

    def audio_identity(self):
        downmix = getattr(self.args, "downmix", "auto")
        return f"{self.audio_format}:16k:mono:{downmix}:v2:{self.video_id.get('sample_sha256', '')}"

    def audio_completed(self) -> bool:
        try:
            assert self.audio_proof and self.audio_file
            proof = json.loads(self.audio_proof.read_text(encoding="utf-8"))
            return (
                isinstance(proof, dict)
                and proof.get("identity") == self.audio_identity()
                and proof.get("size") == self.audio_file.stat().st_size
                and audio_extract.valid_audio(self.audio_file)
            )
        except (OSError, ValueError):
            return False

    def extract_local_audio(self) -> Path:
        self.start()
        if self.phase == "audio_ready":
            assert self.audio_file is not None
            return self.audio_file
        if self.phase != "pending":
            raise RuntimeError(f"Cannot extract audio in phase={self.phase}")
        assert self.work_dir and self.audio_file and self.audio_proof
        self.audio_proof.unlink(missing_ok=True)
        self.phase = "extracting"
        self.save(status="running", stage="extracting", audio_attempt=self.audio_identity())
        extracted = audio_extract.extract_audio(
            self.inp,
            self.work_dir,
            audio_format=self.audio_format,
            target_name=self.audio_file.name,
            downmix=getattr(self.args, "downmix", "auto"),
        )
        common.atomic_write_json(
            self.audio_proof,
            dict(identity=self.audio_identity(), size=extracted.stat().st_size),
        )
        self.commit_audio()
        return extracted

    def commit_audio(self):
        self.ensure_unchanged()
        assert self.audio_file is not None
        if not audio_extract.valid_audio(self.audio_file):
            raise RuntimeError(f"Extracted audio is invalid: {self.audio_file}")
        self.phase = "audio_ready"
        self.save(
            status=self.phase,
            stage=self.phase,
            audio=dict(identity=self.audio_identity(), path=str(self.audio_file), size=self.audio_file.stat().st_size),
            audio_attempt=None,
        )

    def commit_source_from(self, candidate_srt: Path) -> bool:
        """Atomically validate & commit a downloaded source SRT beside the video. Returns has_text."""
        self.start()
        self.ensure_unchanged()
        if not candidate_srt.is_file():
            raise RuntimeError(f"Downloaded source SRT missing: {candidate_srt}")
        has_text = common.source_ready(candidate_srt)
        if not has_text and candidate_srt.read_text(encoding="utf-8-sig").strip():
            raise RuntimeError(f"STT produced invalid SRT: {candidate_srt}")
        digest = common.file_sha256(candidate_srt)
        self.save(source_pending=dict(sha256=digest, stt_identity=self.stt_key))
        if self.original.exists():
            common.backup_existing(self.original, "backup")
        common.move_replace(candidate_srt, self.original)
        common.hide_output(self.original)
        self.source_hash = digest if has_text else None
        self.phase = "source_ready" if has_text else "no_text"
        self.save(
            status=self.phase,
            stage=self.phase,
            stt_identity=self.stt_key,
            source_sha256=self.source_hash,
            source_attempt=None,
            source_pending=None,
            audio=None,
        )
        if not self.args.keep_workspace:
            if self.audio_file:
                self.audio_file.unlink(missing_ok=True)
            if self.audio_proof:
                self.audio_proof.unlink(missing_ok=True)
        if not has_text:
            self.cleanup()
        return has_text

    def prepare_translation(self):
        self.start()
        self.ensure_unchanged()
        digest = common.file_sha256(self.original)
        if self.source_hash is not None and digest != self.source_hash:
            raise RuntimeError("Source subtitles changed before translation")
        self.source_hash = digest
        self.translation_key = translation_identity(self.args, self.source_hash)
        self.render_key = output_identity(self.args, self.source_hash)
        self.checkpoint = self.checkpoint_dir / f"{self.job_id}.{self.translation_key[:24]}.part.json"
        if self.args.force:
            self.checkpoint.unlink(missing_ok=True)
        self.phase = "translating"
        self.save(
            status="source_ready",
            stage="translating",
            source_sha256=self.source_hash,
            stt_identity=self.stt_key,
        )

    def translate_local_cloud(self, runner=None, *, prepared: bool = False):
        """Translate locally using Gemini or OpenAI-compatible API (`translate.py`)."""
        if not prepared:
            self.prepare_translation()
        assert self.output_tmp and self.checkpoint
        if self.cached is not None:
            common.render_translations(
                self.output_tmp,
                self.original,
                self.cached,
                self.args.source_language,
                self.args.target_language,
                self.args.output_mode,
                source_encoding=self.srt_encoding,
            )
            return
        cmd = [
            common.sys.executable,
            "translate.py",
            "--in", str(self.original),
            "--out", str(self.output_tmp),
            *self.translation.cli_arguments(),
            "--source_language", self.args.source_language,
            "--target_language", self.args.target_language,
            "--output_mode", self.args.output_mode,
            "--checkpoint", str(self.checkpoint),
            "--batch", str(self.args.batch),
            "--sleep", str(self.args.sleep),
            "--line_retries", str(self.args.retries),
            "--request_timeout_seconds", str(getattr(self.args, "request_timeout_seconds", 60)),
        ]
        if self.srt_encoding != "auto":
            cmd += ["--srt_encoding", self.srt_encoding]
        (runner or common.run)(
            cmd,
            cwd=self.script_dir,
            timeout_seconds=int(self.args.translate_timeout_minutes) * 60,
        )

    def commit_output_from(self, candidate_out: Path | None = None) -> Path:
        self.ensure_unchanged()
        if self.source_hash is None:
            self.source_hash = common.file_sha256(self.original)
        if not self.translation_key:
            self.translation_key = translation_identity(self.args, self.source_hash)
        if not self.render_key:
            self.render_key = output_identity(self.args, self.source_hash)

        target_tmp = candidate_out or self.output_tmp
        assert target_tmp is not None
        if not common.valid_translation(
            self.original,
            target_tmp,
            self.args.source_language,
            self.args.output_mode,
            source_encoding=self.srt_encoding,
        ):
            raise RuntimeError(f"Translated SRT failed validation: {target_tmp}")

        record = dict(
            path=str(self.output),
            translation_identity=self.translation_key,
            output_identity=self.render_key,
            sha256=common.file_sha256(target_tmp),
        )
        self.save(output_pending=record)
        if self.output.exists():
            common.backup_existing(self.output, "backup")
        common.move_replace(target_tmp, self.output)
        common.unhide_output(self.output)

        current = self.store.get(self.inp)
        outputs = current.get("outputs", {})
        outputs = dict(outputs) if isinstance(outputs, dict) else {}
        outputs[str(self.output)] = record
        self.phase = "complete"
        self.save(
            status="complete",
            stage="done",
            outputs=outputs,
            output=str(self.output),
            translation_identity=self.translation_key,
            output_identity=self.render_key,
            output_pending=None,
            error=None,
        )
        self.cleanup()
        common.Log.success(f"Matched output -> {self.output}")
        return self.output

    def fail(self, error):
        err_text = redact(error)
        self.error = str(err_text)
        self.phase = "failed"
        self.save(status="failed", stage="error", error=self.error, stt_identity=self.stt_key)
        self.log("file_failed", error=self.error)

    def cleanup(self):
        if self.work_dir and not self.args.keep_workspace:
            common.cleanup_workspace(self.inp, self.work_dir)

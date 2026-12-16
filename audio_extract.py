#!/usr/bin/env python3
"""Local FFmpeg audio extraction to 16 kHz mono Opus, FLAC, or PCM WAV (with 5.1 center-channel downmix)."""
import argparse
import os
import shutil
import subprocess
import uuid
import wave
from pathlib import Path


def check_ffmpeg():
    if not shutil.which("ffmpeg"):
        raise RuntimeError("'ffmpeg' not found in PATH. Please install FFmpeg first.")


def probe_audio_channels(video: Path) -> tuple[int, str]:
    """Return (channels, channel_layout) of stream a:0 via ffprobe, or (0, '') on failure."""
    if not shutil.which("ffprobe"):
        return 0, ""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels,channel_layout",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video),
    ]
    try:
        lines = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=30).strip().splitlines()
        channels = int(lines[0]) if lines and lines[0].isdigit() else 0
        layout = lines[1].strip() if len(lines) > 1 else ""
        return channels, layout
    except Exception:
        return 0, ""


def should_center_downmix(video: Path, downmix: str) -> bool:
    if downmix == "standard":
        return False
    if downmix == "center":
        return True
    channels, layout = probe_audio_channels(video)
    layout_upper = layout.upper()
    return channels >= 5 or any(tok in layout_upper for tok in ("5.1", "7.1", "FC"))


def valid_audio(path: Path) -> bool:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    suffix = path.suffix.lower()
    if suffix == ".wav":
        try:
            with wave.open(str(path), "rb") as stream:
                if not (
                    stream.getnchannels() == 1
                    and stream.getframerate() == 16000
                    and stream.getsampwidth() == 2
                    and stream.getnframes() > 0
                ):
                    return False
                stream.setpos(stream.getnframes() - 1)
                return len(stream.readframes(1)) == 2
        except (OSError, EOFError, wave.Error):
            return False
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ]
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=30).strip().splitlines()
            if len(out) < 3:
                return False
            if suffix == ".opus":
                return out[0] == "opus" and out[2] == "1"
            return out[1] == "16000" and out[2] == "1"
        except Exception:
            return False
    return True


def extract_audio(
    video: Path,
    out_dir: Path,
    *,
    audio_format: str = "flac",
    target_name: str = "",
    downmix: str = "auto",
) -> Path:
    check_ffmpeg()
    video = Path(video).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")
    if audio_format not in ("opus", "flac", "wav"):
        raise ValueError(f"Unsupported audio format: {audio_format}")
    if downmix not in ("auto", "center", "standard"):
        raise ValueError(f"Unsupported downmix mode: {downmix}")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = target_name or f"{video.stem}.stt.{audio_format}"
    out_path = out_dir / base_name
    tmp_path = out_dir / f".{out_path.stem}.{uuid.uuid4().hex}.tmp.{audio_format}"

    if audio_format == "opus":
        codec_args = ["-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip"]
    elif audio_format == "flac":
        codec_args = ["-c:a", "flac", "-compression_level", "5"]
    else:
        codec_args = ["-c:a", "pcm_s16le"]

    if should_center_downmix(video, downmix):
        channel_args = ["-af", "pan=mono|c0=0.70*FC+0.15*FL+0.15*FR"]
    else:
        channel_args = ["-ac", "1"]

    cmd = [
        "ffmpeg", "-y", "-i", str(video),
        "-map", "0:a:0", "-vn", *channel_args, "-ar", "16000", *codec_args,
        "-loglevel", "error",
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg extraction failed ({proc.returncode}): {proc.stderr.strip()}")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    if not valid_audio(out_path):
        raise RuntimeError(f"Extracted audio failed validation: {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--audio_format", choices=("opus", "flac", "wav"), default="flac")
    ap.add_argument("--downmix", choices=("auto", "center", "standard"), default="auto")
    args = ap.parse_args()
    video = Path(args.video).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else video.parent
    result = extract_audio(video, out_dir, audio_format=args.audio_format, downmix=args.downmix)
    print(f"Audio extracted -> {result}")


if __name__ == "__main__":
    main()

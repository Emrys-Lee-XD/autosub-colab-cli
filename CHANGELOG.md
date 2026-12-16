# Changelog

All notable changes to `autosub-colab-cli` are documented in this file.

## [v0.1.1] - 2026-12-16

### Fixed
- **Windows Console Encoding (`common.py`)**: Prevent `UnicodeEncodeError` in `common.Log` on non-UTF-8 (`cp1252`) consoles by gracefully replacing unencodable characters when writing to `sys.stdout`.
- **Tests (`tests/test_cli_and_config.py`)**: Added `test_log_handles_cp1252_stdout` regression test verifying fallback output on `cp1252` streams.

## [v0.1.0] - 2026-12-16

### Added
- **Standalone Pure-CLI Colab Architecture**: Forked from `Emrys-Lee-XD/autosub-translator` without GUI or local GPU dependencies; supports Windows native and WSL `google-colab-cli` auto-detection.
- **Dual Execution Modes**:
  - `colab_hymt` (default): Phased local FFmpeg extraction -> Drive / `direct` staging -> resident Colab `faster-whisper` -> explicit VRAM unload -> true GPU parallel batched `tencent/Hy-MT3-7B` (`padding_side="left"`, length bucketing, `use_cache=True`, full `eos_token_id`, context window, glossary, optional `vllm` backend) -> automatic local subtitle matching and intermediate cleanup.
  - `gemini` / `openai_compatible` Turbo pipeline: audio prefetch + resident Colab Whisper + concurrent local cloud API translation (API keys never leave local machine; `.srt` inputs skip Colab).
- **Audio & VAD Controls**:
  - Added 5.1/7.1 balanced center-channel speech downmix (`0.50*FC+0.25*FL+0.25*FR`) via `--downmix auto|center|standard`, plus lightweight `--audio_format opus`.
  - Exposed `--vad_threshold` (default `0.25`), `--vad_max_speech_seconds` (default `15.0`), and `--vad_speech_pad_ms` (default `250`) to prevent long-movie timeline drift while preserving dialogue recall.
- **Remote Worker & Colab Resilience**:
  - Automatic CUDA 12 runtime library provisioning (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) and PyAV 19+ `metadata_errors` compatibility shim in `remote/colab_stt_worker.py`.
  - Automatic `compressed-tensors` dependency installation when using `FP8` Hy-MT3 models in `remote/colab_hymt_worker.py`.
  - Transient `Connection was lost` hang detection and automatic exec retry in `colab_runner.py`, plus guaranteed `colab stop` cleanup.
  - Upgraded bundled Colab notebook (`notebooks/autosub_translator.ipynb`) with Hy-MT3-7B batch mode.
- **Testing & CI**:
  - Added 25 unit tests covering CLI/config, runner, remote workers, schedulers, and transports, plus GitHub Actions CI across Ubuntu and Windows.

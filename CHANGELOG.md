# Changelog

All notable changes to `autosub-colab-cli` are documented in this file.

## [v0.2.0] - 2026-12-22

### Added
- **Single-VM Rolling Waves & Background Extraction (`scheduler.py`)**: Added `--wave_size` (default `20`) and `--extract_workers` (default `3`). Audio extraction runs in parallel locally and overlaps in the background with Colab GPU STT, keeping both `faster-whisper` and `Hy-MT3-7B` resident across waves within a single session while committing subtitles locally after every wave.
- **Direct Tar-Bundle Transfer (`transport.py`)**: Added `upload_bundle` and `download_bundle` to pack each wave's audio/SRTs/status files into a single uncompressed `.tar` (dramatically reducing WSL/Colab round-trips and WebSocket reconnects).
- **Idle Watchdog & Auto-Recovery (`colab_runner.py`, `scheduler.py`)**: Added `ColabIdleTimeoutError` with `--stt_idle_timeout_seconds` (`480`), `--translate_idle_timeout_seconds` (`900`), and `--max_vm_restarts` (`2`) so hung nodes are killed and automatically replaced.
- **GPU Fallback Chain (`colab_runner.py`)**: Added `--gpu_fallback` and `--gpu_provision_retries` (`2`) with backoff on `HTTP 503`; never silently downgrades to `T4` unless explicitly included in `--gpu_fallback`.
- **Hy-MT3 Resident Caching & Metrics (`remote/colab_hymt_worker.py`, `scheduler.py`)**: Added `AUTOSUB_KEEP_HYMT=1` kernel caching (`get_or_load_hymt_model` / `unload_cached_hymt`), forwarded `HF_TOKEN` to STT worker, and persisted per-batch timing summaries to `.autosub_metrics.json`.

### Fixed
- **WSL `Errno 36` Long CJK Paths (`transport.py`)**: `DirectTransport.wait_and_download_file` always downloads into a short ASCII scratch file before atomically copying to the local target path via Python; removed redundant per-file `mkdir` RPCs.
- **Remote Package Installs (`remote/colab_stt_worker.py`, `remote/colab_hymt_worker.py`)**: Combined missing `faster-whisper` + CUDA 12 runtime installs into a single non-silent call (streaming progress resets the idle watchdog) and removed redundant `av<19` downgrade constraint.
- **Non-Interactive `drivemount` Warning (`colab_runner.py`)**: Emits a clear warning when invoked without a TTY.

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

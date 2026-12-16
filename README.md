# Autosub Colab CLI

基于 [Emrys-Lee-XD/autosub-translator](https://github.com/Emrys-Lee-XD/autosub-translator) 的独立纯命令行 Fork，去掉全部 GUI 与本地 GPU 依赖：视频文件留在本地，本地用 FFmpeg 提取紧凑音频上传至 Google Drive（或直传 Colab），由 Google Colab GPU 完成 Whisper 语音转写与可选的 **Hy-MT3-7B** 大模型翻译（或切换为云端 Gemini / OpenAI 兼容 API 的 Turbo 并行翻译），全部处理完成后自动清理云端与本地临时过程文件，并将字幕精准匹配回本地视频目录。

## 两种执行架构

### 1. Colab 本地大模型分批模式（`--translation_provider colab_hymt`，默认）
适合使用开源翻译大模型（默认 `tencent/Hy-MT3-7B`）进行零 API 费用翻译：
1. **本地提取音频**：FFmpeg 将所有待处理视频转为 16 kHz 单声道 FLAC（体积约为 WAV 的 1/6，也可设 `--audio_format opus` 超轻量或 `wav`）；5.1/7.1 多声道电影默认优先加权提取中置声道对白（`--downmix auto`）。
2. **上传中转**：通过 Google Drive（自动识别本地 `Z:\我的云端硬盘` 或 Drive API）或 `--transport direct` 写入批次目录及 `manifest.json`。
3. **Colab 批量语音识别**：单次启动 Colab GPU（默认 `L4` 24GB 显存），自动补齐 CUDA 12 运行库并常驻加载 `faster-whisper`（内置 VAD 15 秒上限护栏防长电影时间戳漂移），依次完成全部音频识别并立即回传 `.source.<lang>.srt` 到本地，随后**显式卸载 Whisper 释放全部显存**。
4. **Colab 批量大模型翻译**：在同一台 Colab 实例中加载 `tencent/Hy-MT3-7B`（L4/A100 自动原生 `bfloat16`，T4 等 <20GB 显存卡自动切换 4-bit NF4 量化；可通过 `--hf_cache_dir` 指定 Drive 持久化缓存），按长度分桶并行 `batch_size=24` 推理每条独立序列并附带前后文语境（`--hymt_context_window 2`）与可选术语表（`--hymt_glossary`），支持断点续传。
5. **回传匹配与全量清理**：将译文回传至各视频原目录（支持嵌套子文件夹），完成时间戳与条数校验后写入 `.autosub_state.json`，**自动删除 Drive / Colab 中的所有中间文件与本地 `.autosub_work`**，并自动 `colab stop` 释放算力。

> 仓库同时内置了可直接上传/打开的 Colab Notebook 模板：[notebooks/autosub_translator.ipynb](notebooks/autosub_translator.ipynb)（支持 `cloud_api` Turbo 与 `hy_mt3` 分批双引擎，以及可选清理过程文件）。

### 2. 云端 API + Turbo 模式（`--translation_provider gemini` / `openai_compatible`）
适合使用 Gemini 或自定义 OpenAI 兼容 API（如 DeepSeek、Qwen、本地兼容网关）：
- **音频预取上传**（默认预取 2 个）、**Colab 常驻 Whisper 识别**、**本地云端 API 翻译**三者流水线并行。
- 识别完一条立即传回原文并删除临时音频，同时本地开始翻译下一条（API Key 仅留在本地，不发送到 Colab）。
- 若输入全部为 `.srt` 文件或原文均已就绪，会直接本地翻译，**零 Colab 算力消耗**。

## 环境准备

1. **本地依赖**（无需安装 PyTorch / faster-whisper / transformers）：
   ```powershell
   pip install -r requirements.txt
   Copy-Item config.json.example config.json
   ```
   确认本机终端可执行 `ffmpeg -version` 与 `ffprobe -version`。
2. **Google Colab CLI**：
   - 在本机或 WSL 中安装并登录 [`google-colab-cli`](https://github.com/googlecolab/colab-cli)（`colab whoami` 可正常显示账号）。
   - Windows 本机运行 `main.py` 时会自动探测本机或 WSL 中的 `colab` 可执行文件。
3. **文件传输方式（二选一）**：
   - **Google Drive 挂载（默认 `--transport drive`）**：本机安装 Google Drive for Desktop（如已挂载 `Z:\我的云端硬盘`），首次会话时按提示完成 `colab drivemount` 授权即可；无桌面客户端的用户可安装 `pip install -r requirements-drive-api.txt` 并配合 `--drive_backend api`。
   - **直传模式（`--transport direct`）**：通过 `colab upload/download` 直接传输至 Colab VM `/content/autosub_work`，无需挂载 Drive。

## 常用命令

```powershell
# 1. 环境自检（检查 ffmpeg、WSL colab 登录状态与余额、Drive 挂载盘）
.\autosub-colab.bat --doctor

# 2. 预演（不启动 Colab、不调用 API）
.\autosub-colab.bat "D:\Videos" --dry_run

# 3. 默认模式：Colab L4 + Whisper large-v3 + Hy-MT3-7B 分批全自动处理文件夹
.\autosub-colab.bat "D:\Videos" --source_language ja --target_language zh-CN

# 4. 使用 T4 省算力模式（Hy-MT3-7B 自动启用 4-bit 量化）
.\autosub-colab.bat "D:\Videos" --gpu T4 --source_language ja --target_language zh-CN

# 5. 使用直传通道（不依赖 Google Drive）
.\autosub-colab.bat "D:\Videos\sample.mp4" --transport direct --source_language en --target_language zh-CN

# 6. 云端 Gemini Turbo 模式（Colab 常驻识别 + 本地 Gemini 并行翻译）
$env:GEMINI_API_KEY="your-key"
.\autosub-colab.bat "D:\Videos" --translation_provider gemini --model gemini-3.8-flash --turbo

# 7. 翻译已有 SRT（使用 Hy-MT3-7B 或本地直接走 Gemini）
.\autosub-colab.bat "D:\Videos\movie.source.ja.srt" --translation_provider colab_hymt
.\autosub-colab.bat "D:\Videos\movie.source.ja.srt" --translation_provider gemini

# 8. 异常中断后清理残留 Colab 会话
.\autosub-colab.bat --cleanup_sessions
```

## 断点恢复与安全保障

- 所有进度记录在目标目录 `.autosub_state.json` 与 `.autosub_checkpoints/`，中断重跑同一命令会自动跳过已校验成品、复用已识别原文。
- `colab_session` 上下文管理器在正常结束、异常退出及 `Ctrl+C` 时均会自动执行 `colab stop` 释放 GPU，避免空转计费。
- 所有本地与云端日志均对 API Key 和 `HF_TOKEN` 进行 `[REDACTED]` 脱敏。

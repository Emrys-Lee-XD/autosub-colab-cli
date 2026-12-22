# Autosub Colab CLI

基于 [Emrys-Lee-XD/autosub-translator](https://github.com/Emrys-Lee-XD/autosub-translator) 的独立纯命令行（Pure CLI）分支项目：彻底移除 GUI 与本地 GPU 依赖，视频文件全程保留在本地，由本地 FFmpeg 提取紧凑音频上传至 Google Drive（或直传 Colab），通过 `google-colab-cli` 调度 Google Colab GPU 完成 Whisper 语音识别与可选的 **Hy-MT3-7B** 大模型并行翻译（也可切换至云端 Gemini / OpenAI 兼容 API 走 Turbo 流水线），处理完成后自动清理云端与本地过程文件，并将译文精准回写至原视频目录。

---

## 核心特性与两种执行架构

### 1. Colab 大模型分批模式（`--translation_provider colab_hymt`，默认）

适合零 API 费用、大批量离线影片字幕制作（默认模型 `tencent/Hy-MT3-7B`）：

1. **本地音频提取**：FFmpeg 提取第一条音轨为 16 kHz 单声道音频（支持 `flac` / `opus` / `wav`）。遇到 5.1 / 7.1 多声道电影时，默认（`--downmix auto` / `center`）采用加权中置人声混音 `0.50*FC+0.25*FL+0.25*FR`。
2. **文件暂存上传**：支持通过 Google Drive（自动识别本地 `Z:\我的云端硬盘` / `G:\My Drive` 或 Drive API）或 `--transport direct`（直接上传至 Colab VM `/content/autosub_work`）写入任务与 `manifest.json`。
3. **Colab 常驻批量语音识别（STT）**：单次拉起 Colab GPU（默认 `L4`），自动补齐 CUDA 12 运行库并应用 PyAV 19+ `metadata_errors` 兼容补丁后常驻加载 `faster-whisper`，集成 `--vad_threshold`（默认 `0.25`）、`--vad_max_speech_seconds`（默认 `15.0`）与首尾语音缓冲 `speech_pad_ms=250`，逐片识别并即时回传 `.source.<lang>.srt`。全部识别完成后**显式卸载 Whisper 并清空显存**。
4. **Colab 真 GPU 并行大模型翻译**：在同一会话中加载 `tencent/Hy-MT3-7B`：
   - L4 / A100 自动使用原生 `bfloat16`，T4 等 `<20 GiB` 显存 GPU 自动切换 4-bit 量化；遇到 `FP8` 模型自动补齐 `compressed-tensors` 依赖；支持可选 `--hymt_backend vllm` 与 `--hf_cache_dir` 持久化权重缓存。
   - 按文本长度分桶、`padding_side="left"` 真 GPU 并行推理（默认 `--hymt_batch 24`），显式开启 `use_cache=True` 并保留完整 `eos_token_id` 列表，配合滑动前后文语境（`--hymt_context_window 2`）与自定义人名/专名术语表（`--hymt_glossary`），支持断点续传。
5. **回传校验与全量清理**：将双语/纯译文字幕按原目录层级精准匹配写回本地，自动清理 Drive / Colab 中间文件及本地 `.autosub_work`，并在结束/异常/`Ctrl+C` 时自动 `colab stop` 释放算力。

> 内置可直接在 Colab 网页打开运行的 Notebook 模板：[notebooks/autosub_translator.ipynb](notebooks/autosub_translator.ipynb)。

### 2. 云端 API + Turbo 流水线模式（`--translation_provider gemini` / `openai_compatible`）

适合调用 Gemini 或 OpenAI 兼容接口（DeepSeek、Qwen、本地网关等）：

- **音频预取上传 + Colab 常驻 Whisper + 本地并发翻译**三者流水线并行；API Key 仅留在本地环境，不会发送至 Colab。
- 当输入为独立 `.srt` 或所有原文均已就绪时，完全跳过 Colab，**零算力消耗**直接本地翻译。

---

## 环境准备

1. **安装本地轻量依赖**（无需安装 PyTorch / faster-whisper / transformers）：
   ```powershell
   pip install -r requirements.txt
   Copy-Item config.json.example config.json
   ```
   确认终端可直接运行 `ffmpeg -version` 与 `ffprobe -version`（建议 Python 3.10+）。

2. **配置 Google Colab CLI**：
   - 在本机或 WSL 中安装并登录 [`google-colab-cli`](https://github.com/googlecolab/colab-cli)（执行 `colab whoami` 验证账号）。
   - Windows 下 `main.py` 会自动探测本机或 WSL 内的 `colab` 可执行文件。

3. **选择传输方式（二选一）**：
   - **Google Drive（默认 `--transport drive`）**：本机已安装 Google Drive for Desktop（如 `Z:\我的云端硬盘`），首次按提示完成 `colab drivemount` 授权；若无桌面客户端，可安装 `pip install -r requirements-drive-api.txt` 并配合 `--drive_backend api`。
   - **直传模式（`--transport direct`）**：直接通过 `colab upload/download` 传至 Colab VM，不依赖 Google Drive。

---

## 快速开始与常用命令

```powershell
# 1. 环境自检（检查 ffmpeg、colab 登录状态与配额、Drive 挂载目录）
.\autosub-colab.bat --doctor

# 2. 预演（检查扫描列表与计划，不启动 Colab、不调用 API）
.\autosub-colab.bat "D:\Videos" --dry_run

# 3. 默认模式：Colab L4 + Whisper large-v3 + Hy-MT3-7B 全自动批量处理
.\autosub-colab.bat "D:\Videos" --source_language ja --target_language zh-CN

# 4. 长时长 4K 5.1 多声道电影推荐参数（Opus 轻量音频 + 直传 + 术语表）
.\autosub-colab.bat "D:\Movies\film.mkv" --gpu L4 --transport direct --audio_format opus --downmix center --source_language en --target_language zh-CN --output_mode bilingual --whisper_model large-v3 --hallucination_filter conservative --vad_threshold 0.25 --translation_provider colab_hymt --model tencent/Hy-MT3-7B --hymt_batch 24 --hymt_context_window 2 --hymt_glossary "Michael=迈克,Nick=尼克,Steven=史蒂文"

# 5. 使用 T4 省算力模式（Hy-MT3-7B 自动启用 4-bit 量化）
.\autosub-colab.bat "D:\Videos" --gpu T4 --source_language ja --target_language zh-CN

# 6. 使用 FP8 版本 Hy-MT3 模型（自动安装 compressed-tensors）
.\autosub-colab.bat "D:\Videos" --gpu L4 --model tencent/Hy-MT3-7B-FP8

# 7. 云端 Gemini Turbo 模式（Colab 常驻识别 + 本地 Gemini 并行翻译）
$env:GEMINI_API_KEY="your-key"
.\autosub-colab.bat "D:\Videos" --translation_provider gemini --model gemini-3.8-flash --turbo

# 8. 翻译已有 SRT（使用 Colab Hy-MT3 或纯本地走 Gemini）
.\autosub-colab.bat "D:\Videos\movie.source.en.srt" --translation_provider colab_hymt
.\autosub-colab.bat "D:\Videos\movie.source.en.srt" --translation_provider gemini

# 9. 异常中断后一键清理残留 Colab 会话
.\autosub-colab.bat --cleanup_sessions
```

---

## 主要参数速查

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--gpu` | `L4` | Colab GPU 类型：`L4` / `T4` / `A100` / `G4` / `H100` |
| `--gpu_fallback` | `""` | 503 时的备用 GPU 链，如 `"A100,G4"`（仅显式写入 `T4` 才会降级） |
| `--gpu_provision_retries` | `2` | GPU 分配重试轮次 |
| `--wave_size` | `20` | 单会话滚动分波大小（`0` 为单波；每波即刻回传落盘） |
| `--extract_workers` | `3` | 本地并发 FFmpeg 抽音频线程数（`1`–`8`，后台与 GPU 重叠） |
| `--stt_idle_timeout_seconds` | `480` | STT 阶段无新输出看门狗超时（秒，`0` 关闭） |
| `--translate_idle_timeout_seconds` | `900` | Hy-MT3 阶段无新输出看门狗超时（秒，`0` 关闭） |
| `--max_vm_restarts` | `2` | 遇到坏节点空闲超时后的自动换机重试上限 |
| `--transport` | `drive` | 传输通道：`drive` / `direct`（Direct 默认使用 Tar 打包与短路径防 `Errno 36`） |
| `--audio_format` | `flac` | 提取音频格式：`flac` / `opus` / `wav` |
| `--downmix` | `auto` | 5.1/7.1 中置人声混音：`auto` / `center` / `standard` |
| `--whisper_model` | `large-v3` | `faster-whisper` 模型名称 |
| `--vad_threshold` | `0.25` | Silero VAD 人声检测阈值（`0.0`–`1.0`） |
| `--vad_max_speech_seconds` | `15.0` | 单段 VAD 最大语音时长（防长轴合并漂移） |
| `--hallucination_filter` | `off` | 幻听过滤：`off` / `conservative` / `aggressive` |
| `--translation_provider` | `colab_hymt` | 翻译引擎：`colab_hymt` / `gemini` / `openai_compatible` |
| `--model` | `tencent/Hy-MT3-7B` | 翻译模型名（Hy-MT3 或云端 API 模型） |
| `--hymt_backend` | `transformers` | Hy-MT3 推理后端：`transformers` / `vllm` |
| `--hymt_quantization` | `auto` | 量化策略：`auto` / `none` / `4bit` / `8bit` |
| `--hymt_batch` | `24` | Hy-MT3 GPU 并行批量大小 |
| `--hymt_context_window` | `2` | Hy-MT3 前后文上下文句数 |
| `--hymt_glossary` | `""` | 术语表，如 `"Mike=迈克,Nick=尼克"` |
| `--hf_cache_dir` | `""` | Drive 持久化 HuggingFace 模型缓存路径 |
| `--output_mode` | `bilingual` | 输出格式：`bilingual` / `translated` |

完整默认值可参考 [config.json.example](config.json.example)。

---

## 实测参考（Colab L4 + 3 小时 4K 5.1 电影）

在一段 ~3 小时 4K（5.1 DTS 音轨、约 1,001 条对白）长片上的端到端实测表现：

- **全程耗时**：约 `10–15 分钟`（含音频提取、上传、Whisper `large-v3` 识别、`Hy-MT3-7B` 加载与翻译及自动清理）
- **Hy-MT3 并行翻译吞吐**：`7.91–11.78 lines/s`（`gpu_batch=24`, `context=2`, `retries=0`）
- **Colab 算力消耗**：`0.22–0.31 compute units`
- **字幕质量护栏**：启用 `vad_max_speech_seconds=15.0` 与术语表后，无 `>20s` 超长失控时间轴，0 提示词泄漏，中译文人名一致率大幅提升。

---

## 断点恢复与安全保障

- 进度持久化记录在目标目录 `.autosub_state.json` 与 `.autosub_checkpoints/`，中断重跑同一命令会自动跳过已校验成品并复用已识别原文。
- 会话上下文在正常完成、异常报错及 `Ctrl+C` 时均自动执行 `colab stop`，避免空转计费。
- 所有日志中的 API Key 与 `HF_TOKEN` 自动做 `[REDACTED]` 脱敏处理。

## 致谢与许可

- 上游项目：[Emrys-Lee-XD/autosub-translator](https://github.com/Emrys-Lee-XD/autosub-translator)
- 开源协议：[MIT License](LICENSE)

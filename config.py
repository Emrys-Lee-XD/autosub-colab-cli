"""CLI configuration loading and validation (zero GUI dependencies)."""
import json
import math
from pathlib import Path

from language_config import language_tag
from model_config import DEFAULT_HYMT_MODEL, DEFAULT_LOCATION, DEFAULT_MODEL, LEGACY_DEFAULT_MODELS
from srt_utils import SRT_ENCODINGS
from translation_config import CUSTOM_KEY_ENV, HYMT_QUANTIZATIONS, PROVIDERS, RESPONSE_FORMATS

ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = ROOT / "config.json"

GPU_CHOICES = ("L4", "T4", "A100", "H100", "G4", "CPU")
TRANSPORT_CHOICES = ("drive", "direct")
DRIVE_BACKEND_CHOICES = ("auto", "mount", "api")
AUDIO_FORMAT_CHOICES = ("opus", "flac", "wav")

DEFAULTS = dict(
    input="",
    source_language="auto",
    target_language="zh-CN",
    srt_encoding="auto",
    output_mode="bilingual",
    existing="reuse",
    keep_workspace=False,
    keep_remote=False,
    no_progress_log=False,
    retries="3",
    # Colab settings
    gpu="L4",
    gpu_fallback="",
    gpu_provision_retries="2",
    high_mem=False,
    keep_session=False,
    session_name="",
    colab_cmd="",
    wsl_distro="",
    hf_cache_dir="",
    colab_setup_timeout_seconds="900",
    colab_stt_timeout_seconds="0",
    colab_translate_timeout_seconds="0",
    stt_idle_timeout_seconds="480",
    translate_idle_timeout_seconds="900",
    max_vm_restarts="2",
    wave_size="20",
    extract_workers="3",
    # Transport settings
    transport="drive",
    drive_backend="auto",
    drive_local_root="",
    drive_folder="autosub_colab_jobs",
    drive_mount_path="/content/drive",
    drive_sync_timeout="300",
    drive_credentials="",
    drive_token_path="",
    # Audio & Whisper settings
    audio_format="flac",
    downmix="auto",
    whisper_model="large-v3",
    compute_type="float16",
    hallucination_filter="off",
    dedupe_window_seconds="0.1",
    vad_threshold="0.25",
    vad_max_speech_seconds="15.0",
    vad_speech_pad_ms="250",
    initial_prompt="",
    # Translation settings
    translation_provider="colab_hymt",
    model=DEFAULT_HYMT_MODEL,
    hymt_backend="transformers",
    hymt_quantization="auto",
    hymt_batch="24",
    hymt_context_window="2",
    hymt_glossary="",
    hymt_max_new_tokens="4096",
    hymt_temperature="0.3",
    gemini_backend="developer",
    api_key="",
    project="",
    location=DEFAULT_LOCATION,
    credentials="",
    api_base_url="",
    custom_api_key="",
    custom_api_key_env=CUSTOM_KEY_ENV,
    response_format="text",
    request_timeout_seconds="60",
    batch="20",
    sleep="1.0",
    translate_timeout_minutes="10",
    # Turbo (for cloud API modes)
    turbo=True,
    audio_prefetch="2",
)

CHOICES = dict(
    gpu=GPU_CHOICES,
    transport=TRANSPORT_CHOICES,
    drive_backend=DRIVE_BACKEND_CHOICES,
    audio_format=AUDIO_FORMAT_CHOICES,
    downmix=("auto", "center", "standard"),
    translation_provider=PROVIDERS,
    hymt_backend=("transformers", "vllm"),
    hymt_quantization=HYMT_QUANTIZATIONS,
    response_format=RESPONSE_FORMATS,
    hallucination_filter=("off", "conservative", "aggressive"),
    existing=("reuse", "force", "retry_no_text"),
    gemini_backend=("developer", "vertex"),
    output_mode=("bilingual", "translated"),
    srt_encoding=SRT_ENCODINGS,
)

NUMBERS = {
    "retries": (int, 1, "重试次数"),
    "colab_setup_timeout_seconds": (int, 30, "Colab 环境准备超时"),
    "colab_stt_timeout_seconds": (int, 0, "Colab 识别超时"),
    "colab_translate_timeout_seconds": (int, 0, "Colab 翻译超时"),
    "gpu_provision_retries": (int, 1, "GPU 分配重试轮次"),
    "stt_idle_timeout_seconds": (int, 0, "STT 空闲无输出超时"),
    "translate_idle_timeout_seconds": (int, 0, "Hy-MT 空闲无输出超时"),
    "max_vm_restarts": (int, 0, "坏节点自动重开上限"),
    "wave_size": (int, 0, "单会话滚动分波大小"),
    "extract_workers": (int, 1, "本地并发抽音频线程数"),
    "drive_sync_timeout": (float, 1, "Drive 同步超时"),
    "dedupe_window_seconds": (float, 0, "重复字幕时间窗口"),
    "vad_threshold": (float, 0, "VAD 人声阈值"),
    "vad_max_speech_seconds": (float, 1, "VAD 最大单段时长"),
    "vad_speech_pad_ms": (int, 0, "VAD 首尾保留毫秒"),
    "hymt_batch": (int, 1, "Hy-MT 并行批大小"),
    "hymt_context_window": (int, 0, "Hy-MT 上下文句数"),
    "hymt_max_new_tokens": (int, 64, "Hy-MT 最大输出 tokens"),
    "hymt_temperature": (float, 0, "Hy-MT 采样温度"),
    "request_timeout_seconds": (float, 0.001, "单次 API 超时"),
    "batch": (int, 1, "云端 API 每批翻译条数"),
    "sleep": (float, 0, "云端 API 请求间隔"),
    "translate_timeout_minutes": (int, 1, "云端翻译超时"),
    "audio_prefetch": (int, 1, "音频预取数量"),
}


def load_settings(path=SETTINGS_PATH):
    values = DEFAULTS.copy()
    path = Path(path)
    try:
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        saved = {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} 的 JSON 格式错误：第 {exc.lineno} 行。") from exc
    if not isinstance(saved, dict):
        raise ValueError(f"{path.name} 的顶层必须是 JSON 对象。")
    for key, default in DEFAULTS.items():
        if key not in saved:
            continue
        item = saved[key]
        if key in ("source_language", "target_language"):
            values[key] = language_tag(item, allow_auto=key == "source_language")
            continue
        if key in NUMBERS and type(item) in (int, float):
            item = str(item)
        if not isinstance(item, type(default)):
            raise ValueError(f"配置项 {key} 类型无效。")
        if key in CHOICES and item not in CHOICES[key]:
            raise ValueError(f"配置项 {key} 值无效：{item!r}")
        if key in NUMBERS:
            convert, minimum, label = NUMBERS[key]
            try:
                parsed = convert(item)
            except (TypeError, ValueError):
                raise ValueError(f"{label} 需要有效数值。") from None
            if not math.isfinite(parsed) or parsed < minimum:
                raise ValueError(f"{label} 必须为有限数值且不小于 {minimum:g}。")
            if key == "vad_threshold" and parsed > 1.0:
                raise ValueError(f"{label} 必须介于 0 和 1 之间。")
            if key == "extract_workers" and parsed > 8:
                raise ValueError(f"{label} 必须在 1 到 8 之间。")
        values[key] = item
    provider = values["translation_provider"]
    if provider == "gemini" and ("model" not in saved or values["model"] in LEGACY_DEFAULT_MODELS):
        values["model"] = DEFAULT_MODEL
    elif provider == "colab_hymt" and "model" not in saved:
        values["model"] = DEFAULT_HYMT_MODEL
    elif provider == "openai_compatible" and "model" not in saved:
        values["model"] = ""
    return values

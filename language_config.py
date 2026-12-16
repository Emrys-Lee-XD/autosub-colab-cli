"""Language, output, and recovery identities shared across CLI and Colab workers."""
import hashlib
import json
import re
from pathlib import Path
from translation_config import TranslationConfig

LANGUAGES = {
    "ja": "日语",
    "en": "英语",
    "zh-CN": "简体中文",
    "zh-TW": "繁体中文",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "it": "意大利语",
    "es": "西班牙语",
}

HYMT_LANGUAGE_NAMES = {
    "zh": "中文",
    "zh-CN": "简体中文",
    "zh-Hans": "简体中文",
    "zh-TW": "繁体中文",
    "zh-Hant": "繁体中文",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "it": "意大利语",
    "es": "西班牙语",
    "pt": "葡萄牙语",
    "pt-BR": "葡萄牙语",
    "ru": "俄语",
    "ar": "阿拉伯语",
    "th": "泰语",
    "vi": "越南语",
    "id": "印尼语",
    "ms": "马来语",
    "hi": "印地语",
    "tr": "土耳其语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "uk": "乌克兰语",
    "yue": "粤语",
}

PROMPT_VERSION = 2
OUTPUT_VERSION = 1


def language_tag(value, *, allow_auto=False):
    value = str(value).strip()
    if value == "auto" and allow_auto:
        return value
    if not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})*", value):
        raise ValueError(f"Invalid language tag: {value!r}")
    return value


def language_label(value):
    return LANGUAGES.get(value, value)


def hymt_language_name(value):
    if value in HYMT_LANGUAGE_NAMES:
        return HYMT_LANGUAGE_NAMES[value]
    base = str(value).split("-", 1)[0]
    return HYMT_LANGUAGE_NAMES.get(base, language_label(value))


def normalized_text(text, language):
    """Preserve Latin word boundaries while joining East Asian subtitle lines."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if language.startswith(("ja", "zh", "cmn", "yue")) or (
        language == "auto"
        and sum(bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", line)) for line in lines) > len(lines) / 2
    ):
        return "".join(lines)
    return " ".join(lines)


def identity(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def stt_identity(args):
    fields = {
        "version": 2,
        "mode": "colab_whisper",
        "language": getattr(args, "source_language", "auto"),
        "model": getattr(args, "whisper_model", "large-v3"),
        "compute_type": getattr(args, "compute_type", "float16"),
        "hallucination_filter": getattr(args, "hallucination_filter", "off"),
        "dedupe_window_seconds": getattr(args, "dedupe_window_seconds", 0.1),
        "initial_prompt": getattr(args, "initial_prompt", ""),
        "audio_format": getattr(args, "audio_format", "flac"),
        "downmix": getattr(args, "downmix", "auto"),
        "vad_threshold": float(getattr(args, "vad_threshold", 0.25)),
        "vad_max_speech_seconds": float(getattr(args, "vad_max_speech_seconds", 15.0)),
        "vad_speech_pad_ms": int(getattr(args, "vad_speech_pad_ms", 250)),
    }
    return identity(fields)


def translation_identity(args, source_hash):
    fields = {
        "version": 2,
        "prompt": PROMPT_VERSION,
        "source_sha256": source_hash,
        "source_language": getattr(args, "source_language", "auto"),
        "target_language": getattr(args, "target_language", "zh-CN"),
        **TranslationConfig.from_values(args).identity_fields(),
    }
    encoding = getattr(args, "srt_encoding", "auto")
    if encoding != "auto":
        fields["srt_encoding"] = encoding
    return identity(fields)


def output_identity(args, source_hash):
    return identity({
        "version": OUTPUT_VERSION,
        "translation": translation_identity(args, source_hash),
        "mode": getattr(args, "output_mode", "bilingual"),
    })


def source_path(video, language):
    video = Path(video)
    return video.with_name(f"{video.stem}.source.{language}.srt")


def output_path(source, language, mode):
    source = Path(source)
    stem = source.stem if source.suffix.lower() != ".srt" else source.name[:-4]
    return source.with_name(f"{stem}.{language}.{mode}.srt")

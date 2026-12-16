"""Shared defaults for CLI, Colab workers, and translator."""

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_HYMT_MODEL = "tencent/Hy-MT3-7B"
DEFAULT_LOCATION = "global"
DEFAULT_THINKING_LEVEL = "LOW"

LEGACY_DEFAULT_MODELS = {"gemini-3.1-flash-lite"}

RECOMMENDED_HYMT_MODELS = (
    "tencent/Hy-MT3-7B",
    "tencent/Hy-MT3-1.8B",
    "tencent/Hy-MT3-7B-FP8",
    "tencent/Hy-MT3-30B-A3B",
)

RECOMMENDED_GEMINI_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
)

RECOMMENDED_OPENAI_MODELS = (
    "gpt-4o-mini",
    "gpt-4o",
    "deepseek-chat",
    "qwen-plus",
)

RECOMMENDED_WHISPER_MODELS = (
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
)

RECOMMENDED_COMPUTE_TYPES = (
    "default",
    "float16",
    "int8",
    "float32",
)

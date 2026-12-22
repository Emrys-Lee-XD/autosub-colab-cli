#!/usr/bin/env python3
"""Self-contained Colab Hy-MT3 translation worker with true GPU parallel batching & context."""
from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

SRT_TIME_RE = re.compile(r"(\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3})\s*-->\s*(\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3})")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def wait_for_file(path: Path, *, expected_sha256: str = "", expected_size: int = 0, timeout: float = 300) -> Path:
    deadline = time.monotonic() + max(1.0, float(timeout))
    last_size = -1
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                size = path.stat().st_size
                if expected_sha256:
                    if file_sha256(path) == expected_sha256:
                        return path
                elif expected_size > 0:
                    if size == expected_size:
                        return path
                elif size > 0 and size == last_size:
                    return path
                last_size = size
            except OSError:
                pass
        time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for synced file: {path}")


def _milliseconds(value: str) -> int:
    value = str(value).replace(".", ",")
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


def read_srt(path: Path) -> list[tuple[str, str, str, str]]:
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("Empty SRT")
    blocks = []
    previous_index = 0
    for chunk in re.split(r"\n[ \t]*\n", text):
        lines = chunk.strip().splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ValueError("Malformed SRT block")
        index = int(lines[0].strip())
        match = SRT_TIME_RE.fullmatch(lines[1].strip())
        if not match or index <= previous_index:
            raise ValueError("Invalid SRT index or timestamp")
        start, end = match.groups()
        start = start.replace(".", ",")
        end = end.replace(".", ",")
        if _milliseconds(end) <= _milliseconds(start):
            raise ValueError("SRT end must be after start")
        body = "\n".join(lines[2:]).strip()
        if not body or any("-->" in line for line in lines[2:]):
            raise ValueError("Empty text or missing block separator")
        blocks.append((str(index), start, end, body))
        previous_index = index
    return blocks


def normalized_text(text: str, language: str) -> str:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if language.startswith(("ja", "zh", "cmn", "yue")) or (
        language == "auto"
        and sum(bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", line)) for line in lines) > len(lines) / 2
    ):
        return "".join(lines)
    return " ".join(lines)


def write_translated_srt(
    out_path: Path,
    blocks: list[tuple[str, str, str, str]],
    translations: list[str],
    source_language: str,
    target_language: str,
    output_mode: str,
) -> None:
    if len(blocks) != len(translations):
        raise RuntimeError(f"Translation count mismatch: expected {len(blocks)}, got {len(translations)}")
    if any(not isinstance(text, str) or not text.strip() for text in translations):
        raise RuntimeError("Every translation must contain text")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for (idx, start, end, source_raw), translated in zip(blocks, translations):
                text = normalized_text(translated, target_language)
                source = normalized_text(source_raw, source_language)
                body = f"{source}\n{text}" if output_mode == "bilingual" else text
                stream.write(f"{idx}\n{start} --> {end}\n{body}\n\n")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def clean_json_markdown(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
    if text.endswith("```"):
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def build_single_prompt(line: str, target_lang_name: str, glossary: list[list[str] | tuple[str, str]] | None = None) -> str:
    prefix = ""
    if glossary:
        terms = "\n".join(f"{src} 翻译成 {dst}" for src, dst in glossary)
        prefix = f"参考下面的翻译：\n{terms}\n\n"
    return (
        f"{prefix}将以下文本翻译为{target_lang_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n"
        f"{line}"
    )


def build_line_prompt(
    lines: list[str],
    index: int,
    target_lang_name: str,
    *,
    context_window: int = 2,
    glossary: list[list[str] | tuple[str, str]] | None = None,
) -> str:
    """Build an independent-sequence Hy-MT3 prompt with optional glossary and context window."""
    if context_window <= 0 or len(lines) <= 1:
        return build_single_prompt(lines[index], target_lang_name, glossary=glossary)

    bg_parts: list[str] = []
    start = max(0, index - context_window)
    for idx in range(start, index):
        bg_parts.append(f"前文：{lines[idx]}")
    if index + 1 < len(lines):
        bg_parts.append(f"后文：{lines[index + 1]}")

    if not bg_parts:
        return build_single_prompt(lines[index], target_lang_name, glossary=glossary)

    glossary_block = ""
    if glossary:
        terms = "\n".join(f"{src} 翻译成 {dst}" for src, dst in glossary)
        glossary_block = f"参考下面的翻译：\n{terms}\n\n"

    bg_text = "\n".join(bg_parts)
    return (
        f"{glossary_block}"
        f"*【背景信息】*\n{bg_text}\n\n"
        f"请结合背景信息将【待翻译文本】翻译为{target_lang_name}，偏口语化，"
        "注意只需要输出【待翻译文本】的翻译结果，不要输出背景信息，不要额外解释：\n\n"
        f"*【待翻译文本】*\n{lines[index]}"
    )


def clean_line_translation(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    for marker in ("*【待翻译文本】*", "【待翻译文本】", "译文：", "翻译结果：", "Translation:"):
        if marker in text:
            text = text.split(marker, 1)[-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith(("*【背景信息】*", "【背景信息】", "前文：", "后文："))]
    return " ".join(lines).strip()


def _version_tuple(ver: str) -> tuple[int, ...]:
    nums = []
    for part in re.split(r"[.\-+]", ver):
        if part.isdigit():
            nums.append(int(part))
        else:
            break
    return tuple(nums)


def ensure_hymt_dependencies(need_bnb: bool, backend: str = "transformers", model_id: str = "") -> None:
    need_install: list[str] = []
    try:
        ver = importlib.metadata.version("transformers")
        if _version_tuple(ver) < (5, 6, 0):
            need_install.append("transformers>=5.6.0")
    except importlib.metadata.PackageNotFoundError:
        need_install.append("transformers>=5.6.0")

    for pkg in ("accelerate", "sentencepiece"):
        if importlib.util.find_spec(pkg) is None:
            need_install.append(pkg)

    if need_bnb and importlib.util.find_spec("bitsandbytes") is None:
        need_install.append("bitsandbytes")

    if "FP8" in (model_id or "").upper() and importlib.util.find_spec("compressed_tensors") is None:
        need_install.append("compressed-tensors")

    if backend == "vllm" and importlib.util.find_spec("vllm") is None:
        need_install.append("vllm")

    if need_install:
        print(f"[colab-hymt] Installing packages (preserving live torch): {', '.join(need_install)}...", flush=True)
        constraint_lines = []
        for pinned in ("torch", "torchvision", "torchaudio", "numpy"):
            try:
                ver = importlib.metadata.version(pinned)
                constraint_lines.append(f"{pinned}=={ver}")
            except importlib.metadata.PackageNotFoundError:
                pass
        constraint_path: Path | None = None
        c_args: list[str] = []
        try:
            if constraint_lines:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    prefix="autosub_hymt_constraints_",
                    suffix=".txt",
                    delete=False,
                ) as tmp_cf:
                    tmp_cf.write("\n".join(constraint_lines) + "\n")
                    constraint_path = Path(tmp_cf.name)
                c_args = ["-c", str(constraint_path)]
                print(f"[colab-hymt] Constraints: {', '.join(constraint_lines)}", flush=True)
            installer = shutil.which("uv")
            if installer:
                cmd = [installer, "pip", "install", "--system", *c_args, *need_install]
            else:
                cmd = [sys.executable, "-m", "pip", "install", *c_args, *need_install]
            subprocess.run(cmd, check=True)
        finally:
            if constraint_path is not None:
                constraint_path.unlink(missing_ok=True)
        for mod_name in list(sys.modules):
            if mod_name == "transformers" or mod_name.startswith("transformers."):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()


def resolve_quantization_and_dtype(model_id: str, requested_quant: str):
    import torch

    if not torch.cuda.is_available():
        return "none", torch.float32

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    major, _ = props.major, props.minor
    supports_bf16 = major >= 8
    default_dtype = torch.bfloat16 if supports_bf16 else torch.float16

    quant = requested_quant or "auto"
    if quant == "auto":
        upper = model_id.upper()
        if "FP8" in upper or "GGUF" in upper:
            quant = "none"
        elif vram_gb < 20.0 and ("7B" in upper or "30B" in upper):
            quant = "4bit"
        else:
            quant = "none"

    print(
        f"[colab-hymt] GPU={props.name}, VRAM={vram_gb:.1f} GiB, bf16={supports_bf16}, quantization={quant}",
        flush=True,
    )
    return quant, default_dtype


def load_hymt_model(model_id: str, requested_quant: str, backend: str = "transformers"):
    import torch

    if backend == "vllm":
        ensure_hymt_dependencies(False, backend="vllm", model_id=model_id)
        from transformers import AutoTokenizer
        from vllm import LLM

        print(f"[colab-hymt] Loading vLLM engine for {model_id}...", flush=True)
        t0 = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        llm = LLM(
            model=model_id,
            trust_remote_code=True,
            max_model_len=4096,
            gpu_memory_utilization=0.90,
        )
        print(f"[colab-hymt] vLLM engine loaded in {time.monotonic() - t0:.1f}s", flush=True)
        return tokenizer, llm

    preliminary_bnb = requested_quant in ("4bit", "8bit") or (
        requested_quant == "auto"
        and torch.cuda.is_available()
        and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) < 20.0
        and "FP8" not in model_id.upper()
    )
    ensure_hymt_dependencies(preliminary_bnb, backend="transformers", model_id=model_id)

    quant, dtype = resolve_quantization_and_dtype(model_id, requested_quant)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _vers = {}
    for _pkg in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            _vers[_pkg] = importlib.metadata.version(_pkg)
        except importlib.metadata.PackageNotFoundError:
            _vers[_pkg] = "not-installed"
    print(f"[colab-hymt] Versions: {_vers}", flush=True)
    print(f"[colab-hymt] Loading tokenizer & model {model_id}...", flush=True)
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    kwargs = {"device_map": "auto", "trust_remote_code": True}

    if quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig

        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    # Ensure pad_token_id is configured cleanly for left-padded batched generation
    if tokenizer.pad_token_id is None:
        cfg_pad = getattr(getattr(model, "config", None), "pad_token_id", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        if cfg_pad is not None:
            tokenizer.pad_token_id = cfg_pad
        elif isinstance(eos, (list, tuple)) and eos:
            tokenizer.pad_token_id = eos[0]
        elif eos is not None:
            tokenizer.pad_token_id = eos

    print(f"[colab-hymt] Model loaded in {time.monotonic() - t0:.1f}s", flush=True)
    return tokenizer, model


def unload_hymt(tokenizer=None, model=None):
    del tokenizer, model
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    print("[colab-hymt] Model unloaded and CUDA cache cleared.", flush=True)


def unload_cached_hymt():
    state = globals().pop("_AUTOSUB_HYMT_STATE", None)
    if state is not None:
        tok = state.pop("tokenizer", None)
        mdl = state.pop("model", None)
        state.clear()
        del state
        unload_hymt(tok, mdl)
    else:
        unload_hymt()


def get_or_load_hymt_model(model_id: str, requested_quant: str, backend: str = "transformers"):
    state = globals().get("_AUTOSUB_HYMT_STATE")
    key = (model_id, requested_quant or "auto", backend or "transformers")
    if isinstance(state, dict) and state.get("key") == key and state.get("model") is not None:
        print(f"[colab-hymt] Reusing resident Hy-MT3 model {model_id} ({backend})", flush=True)
        return state["tokenizer"], state["model"]
    if state is not None:
        unload_cached_hymt()
    tokenizer, model = load_hymt_model(model_id, requested_quant, backend=backend)
    globals()["_AUTOSUB_HYMT_STATE"] = {"key": key, "tokenizer": tokenizer, "model": model}
    return tokenizer, model


def _format_chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            pass
    return prompt


def _resolve_eos_and_pad(tokenizer, model):
    gen_cfg = getattr(model, "generation_config", None)
    model_cfg = getattr(model, "config", None)
    eos = getattr(gen_cfg, "eos_token_id", None)
    if eos is None:
        eos = getattr(model_cfg, "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)

    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(gen_cfg, "pad_token_id", None) or getattr(model_cfg, "pad_token_id", None)
    if pad is None:
        pad = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
    return eos, pad


def generate_batch_transformers(
    tokenizer,
    model,
    prompts: list[str],
    *,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    import torch

    if not prompts:
        return []

    tokenizer.padding_side = "left"
    formatted = [_format_chat_prompt(tokenizer, p) for p in prompts]
    eos_id, pad_id = _resolve_eos_and_pad(tokenizer, model)
    if pad_id is not None and getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = pad_id

    inputs = tokenizer(formatted, return_tensors="pt", padding=True)
    device = getattr(model, "device", None) or next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "top_p": 0.6,
        "top_k": 20,
        "repetition_penalty": 1.05,
        "use_cache": True,
    }
    if temperature and float(temperature) > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
    else:
        gen_kwargs["do_sample"] = False
    if eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id

    input_len = inputs["input_ids"].shape[-1]
    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and len(prompts) > 1:
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(prompts) // 2
            print(f"[colab-hymt] CUDA OOM at batch={len(prompts)}, splitting into {mid} + {len(prompts) - mid}", flush=True)
            return (
                generate_batch_transformers(
                    tokenizer, model, prompts[:mid], max_new_tokens=max_new_tokens, temperature=temperature
                )
                + generate_batch_transformers(
                    tokenizer, model, prompts[mid:], max_new_tokens=max_new_tokens, temperature=temperature
                )
            )
        raise

    generated = outputs[:, input_len:]
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return [clean_line_translation(text) for text in decoded]


def generate_batch_vllm(
    tokenizer,
    llm,
    prompts: list[str],
    *,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    from vllm import SamplingParams

    formatted = [_format_chat_prompt(tokenizer, p) for p in prompts]
    params = SamplingParams(
        max_tokens=int(max_new_tokens),
        temperature=float(temperature) if temperature and float(temperature) > 0 else 0.0,
        top_p=0.6 if temperature and float(temperature) > 0 else 1.0,
        top_k=20 if temperature and float(temperature) > 0 else -1,
        repetition_penalty=1.05,
    )
    outputs = llm.generate(formatted, params, use_tqdm=False)
    return [clean_line_translation(out.outputs[0].text if out.outputs else "") for out in outputs]


def load_checkpoint(path: Path, total: int, source_sha: str, model_id: str, target_lang: str, context_window: int) -> list[str | None]:
    if not path.is_file():
        return [None] * total
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [None] * total
    if not isinstance(data, dict) or data.get("version") != 2:
        return [None] * total
    if (
        data.get("source_sha256") != source_sha
        or data.get("model") != model_id
        or data.get("target_language") != target_lang
        or data.get("context_window") != context_window
        or data.get("total") != total
    ):
        return [None] * total
    items = data.get("translations")
    if not isinstance(items, list) or len(items) != total:
        return [None] * total
    return [item.strip() if isinstance(item, str) and item.strip() else None for item in items]


def save_checkpoint(
    path: Path,
    translations: list[str | None],
    total: int,
    source_sha: str,
    model_id: str,
    target_lang: str,
    context_window: int,
) -> None:
    atomic_write_json(
        path,
        {
            "version": 2,
            "source_sha256": source_sha,
            "model": model_id,
            "target_language": target_lang,
            "context_window": context_window,
            "total": total,
            "translations": translations,
        },
    )


def translate_one_job(tokenizer, model, batch_dir: Path, job: dict, cfg: dict, sync_timeout: float) -> dict:
    job_id = job["job_id"]
    src_path = batch_dir / job["source_rel"]
    out_path = batch_dir / job["out_rel"]
    status_path = batch_dir / job["translate_status_rel"]
    ckpt_path = batch_dir / "checkpoints" / f"{job_id}.hymt.part.json"

    try:
        wait_for_file(
            src_path,
            expected_sha256=job.get("source_sha256", ""),
            expected_size=int(job.get("source_size", 0) or 0),
            timeout=sync_timeout,
        )
        blocks = read_srt(src_path)
        src_sha = file_sha256(src_path)
        src_lang = cfg["source_language"]
        tgt_lang = cfg["target_language"]
        tgt_name = cfg.get("target_language_name", tgt_lang)
        model_id = cfg["model"]
        backend = cfg.get("hymt_backend", "transformers")
        batch_size = max(1, int(cfg.get("hymt_batch", 24)))
        context_window = max(0, int(cfg.get("hymt_context_window", 2)))
        glossary = cfg.get("hymt_glossary") or []
        max_tokens = int(cfg.get("hymt_max_new_tokens", 4096))
        temperature = float(cfg.get("hymt_temperature", 0.3))
        output_mode = cfg.get("output_mode", "bilingual")

        lines = [normalized_text(b[3], src_lang) for b in blocks]
        total = len(lines)
        translations = load_checkpoint(ckpt_path, total, src_sha, model_id, tgt_lang, context_window)
        pending_indices = [i for i, val in enumerate(translations) if val is None]
        done_count = total - len(pending_indices)

        if done_count:
            print(f"[colab-hymt] Resuming {job.get('name', job_id)}: {done_count}/{total} already done", flush=True)
        else:
            print(
                f"[colab-hymt] Translating {job.get('name', job_id)} ({total} lines, "
                f"backend={backend}, gpu_batch={batch_size}, context={context_window})...",
                flush=True,
            )

        t0 = time.monotonic()
        single_retries = 0

        if pending_indices:
            # Build all pending prompts and sort by prompt length for efficient GPU padding (length bucketing)
            pending_items = []
            for idx in pending_indices:
                prompt = build_line_prompt(
                    lines,
                    idx,
                    tgt_name,
                    context_window=context_window,
                    glossary=glossary,
                )
                pending_items.append((idx, lines[idx], prompt))
            pending_items.sort(key=lambda x: len(x[2]))

            if backend == "vllm":
                prompts = [item[2] for item in pending_items]
                replies = generate_batch_vllm(
                    tokenizer, model, prompts, max_new_tokens=max_tokens, temperature=temperature
                )
                for (orig_idx, orig_line, _), reply in zip(pending_items, replies):
                    if not reply:
                        single_retries += 1
                        retry_out = generate_batch_vllm(
                            tokenizer,
                            model,
                            [build_single_prompt(orig_line, tgt_name, glossary=glossary)],
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                        )
                        reply = retry_out[0] if retry_out else ""
                    if not reply:
                        raise RuntimeError(f"Empty translation returned for line {orig_idx + 1}: {orig_line}")
                    translations[orig_idx] = reply
                save_checkpoint(ckpt_path, translations, total, src_sha, model_id, tgt_lang, context_window)
                print(f"[colab-hymt]   {job.get('name', job_id)}: 100% ({total}/{total})", flush=True)
            else:
                for pos in range(0, len(pending_items), batch_size):
                    sub = pending_items[pos:pos + batch_size]
                    sub_prompts = [item[2] for item in sub]
                    max_src_chars = max(len(item[1]) for item in sub)
                    tight_tokens = min(max_tokens, max(96, int(max_src_chars * 2.5) + 64))
                    replies = generate_batch_transformers(
                        tokenizer,
                        model,
                        sub_prompts,
                        max_new_tokens=tight_tokens,
                        temperature=temperature,
                    )
                    for (orig_idx, orig_line, _), reply in zip(sub, replies):
                        if not reply:
                            single_retries += 1
                            retry_out = generate_batch_transformers(
                                tokenizer,
                                model,
                                [build_single_prompt(orig_line, tgt_name, glossary=glossary)],
                                max_new_tokens=tight_tokens,
                                temperature=temperature,
                            )
                            reply = retry_out[0] if retry_out else ""
                        if not reply:
                            raise RuntimeError(f"Empty translation returned for line {orig_idx + 1}: {orig_line}")
                        translations[orig_idx] = reply

                    save_checkpoint(ckpt_path, translations, total, src_sha, model_id, tgt_lang, context_window)
                    done_now = sum(1 for v in translations if v is not None)
                    pct = done_now * 100 // total
                    elapsed_so_far = max(0.01, time.monotonic() - t0)
                    processed_so_far = pos + len(sub)
                    rate = processed_so_far / elapsed_so_far
                    print(
                        f"[colab-hymt]   {job.get('name', job_id)}: {pct}% ({done_now}/{total}) [{rate:.2f} lines/s]",
                        flush=True,
                    )

        final_translations = [str(v) for v in translations]
        write_translated_srt(out_path, blocks, final_translations, src_lang, tgt_lang, output_mode)
        ckpt_path.unlink(missing_ok=True)
        elapsed = max(0.01, time.monotonic() - t0)
        lines_per_sec = round(len(pending_indices) / elapsed, 2) if pending_indices else 0.0
        payload = {
            "status": "ok",
            "job_id": job_id,
            "out_rel": job["out_rel"],
            "sha256": file_sha256(out_path),
            "size": out_path.stat().st_size,
            "lines": total,
            "backend": backend,
            "batch_size": batch_size,
            "single_retries": single_retries,
            "lines_per_sec": lines_per_sec,
            "elapsed_seconds": round(elapsed, 2),
        }
        atomic_write_json(status_path, payload)
        print(
            f"[colab-hymt] Done {job.get('name', job_id)}: lines={total}, rate={lines_per_sec} lines/s, "
            f"retries={single_retries}, elapsed={payload['elapsed_seconds']}s",
            flush=True,
        )
        return payload
    except Exception as exc:
        err = {"status": "error", "job_id": job_id, "error": str(exc)}
        atomic_write_json(status_path, err)
        print(f"[colab-hymt] Failed {job.get('name', job_id)}: {exc}", flush=True)
        return err


def main():
    mode = os.environ.get("AUTOSUB_HYMT_MODE", "batch").strip()
    if mode == "unload":
        unload_cached_hymt()
        return

    hf_home = os.environ.get("AUTOSUB_HF_HOME", "").strip()
    if hf_home:
        Path(hf_home).mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = hf_home
        print(f"[colab-hymt] Using HF_HOME={hf_home}", flush=True)
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    batch_dir = Path(os.environ["AUTOSUB_BATCH_DIR"])
    sync_timeout = float(os.environ.get("AUTOSUB_DRIVE_SYNC_TIMEOUT", "300"))
    manifest_path = Path(os.environ.get("AUTOSUB_MANIFEST", str(batch_dir / "manifest.json")))
    wait_for_file(manifest_path, timeout=sync_timeout)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cfg = manifest["hymt_config"]
    jobs = manifest.get("translate_jobs", [])
    if not jobs:
        print("[colab-hymt] No translation jobs in manifest.", flush=True)
        return

    failures = 0
    try:
        tokenizer, model = get_or_load_hymt_model(
            cfg["model"],
            cfg.get("hymt_quantization", "auto"),
            backend=cfg.get("hymt_backend", "transformers"),
        )
        total = len(jobs)
        for idx, job in enumerate(jobs, 1):
            print(f"[colab-hymt] === Job {idx}/{total}: {job.get('name', job['job_id'])} ===", flush=True)
            res = translate_one_job(tokenizer, model, batch_dir, job, cfg, sync_timeout)
            if res["status"] == "error":
                failures += 1
    finally:
        if os.environ.get("AUTOSUB_KEEP_HYMT", "0") != "1":
            unload_cached_hymt()

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

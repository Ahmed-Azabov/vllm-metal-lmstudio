from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelParserSelection:
    reasoning_parser: str | None = None
    tool_call_parser: str | None = None
    enable_auto_tool_choice: bool = False
    reason: str = "none"


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _read_chat_template_text(model_dir: Path) -> str:
    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            return jinja_path.read_text(encoding="utf-8")
        except OSError:
            pass

    tok_cfg = _read_json_dict(model_dir / "tokenizer_config.json")
    if tok_cfg:
        tpl = tok_cfg.get("chat_template")
        if isinstance(tpl, str):
            return tpl
        if isinstance(tpl, list):
            parts = [
                item.get("template", "")
                for item in tpl
                if isinstance(item, dict) and isinstance(item.get("template"), str)
            ]
            return "\n".join(parts)
    return ""


def _normalize_override(env_name: str) -> tuple[bool, str | None]:
    raw = os.environ.get(env_name)
    if raw is None:
        return (False, None)
    val = raw.strip()
    if not val or val.lower() in {"none", "off", "false", "0", "disabled"}:
        return (True, None)
    return (True, val)


def detect_model_parsers(
    model_dir: str | Path,
    *,
    config_data: dict | None = None,
) -> ModelParserSelection:
    """Detect model-appropriate vLLM reasoning and tool-call parsers.

    Inspects ``config.json`` (``model_type``, ``architectures``) and the local
    chat template (``chat_template.jinja`` / ``tokenizer_config.json``).
    Environment overrides ``VLLM_LMSTUDIO_REASONING_PARSER`` and
    ``VLLM_LMSTUDIO_TOOL_CALL_PARSER`` take precedence (set to ``none`` to
    disable).
    """
    root = Path(model_dir)
    cfg = config_data if config_data is not None else (_read_json_dict(root / "config.json") or {})
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}

    model_type = str(
        cfg.get("model_type") or text_cfg.get("model_type") or ""
    ).lower()
    architectures = [
        str(a).lower()
        for a in (cfg.get("architectures") or [])
        if isinstance(a, str)
    ]
    chat_template = _read_chat_template_text(root)

    reasoning_parser: str | None = None
    tool_call_parser: str | None = None
    reasons: list[str] = []

    has_think_tags = "<think>" in chat_template or "</think>" in chat_template

    # --- Reasoning parser selection ---
    if model_type in {"lfm2", "lfm2_moe"} or any("lfm2" in a for a in architectures):
        if has_think_tags:
            # LFM2.5 chat_template.jinja primes `<|im_start|>assistant\n<think>`;
            # DeepSeekR1ReasoningParser handles missing <think> in generated tokens
            # and splits on </think> in both streaming and non-streaming modes.
            reasoning_parser = "deepseek_r1"
            reasons.append("lfm2_think->deepseek_r1")
    elif model_type.startswith("qwen3") or any("qwen3" in a for a in architectures):
        if has_think_tags:
            reasoning_parser = "qwen3"
            reasons.append("qwen3_think->qwen3")
    elif model_type == "gpt_oss" or any("gptoss" in a for a in architectures):
        reasoning_parser = "openai_gptoss"
        reasons.append("gpt_oss->openai_gptoss")
    elif model_type in {"glm4_moe", "glm4"}:
        if has_think_tags:
            reasoning_parser = "glm45"
            reasons.append("glm4_think->glm45")
    elif model_type == "gemma4":
        if "thought" in chat_template.lower() or has_think_tags:
            reasoning_parser = "gemma4"
            reasons.append("gemma4_think->gemma4")
    elif model_type in {"deepseek_v3", "deepseek_v4"}:
        if has_think_tags:
            reasoning_parser = "deepseek_v3"
            reasons.append("deepseek_v3_think->deepseek_v3")
    elif model_type == "minimax_m2":
        reasoning_parser = "minimax_m2"
        reasons.append("minimax_m2->minimax_m2")
    elif "mistral" in model_type and "[THINK]" in chat_template:
        reasoning_parser = "mistral"
        reasons.append("mistral_think->mistral")
    elif has_think_tags:
        reasoning_parser = "deepseek_r1"
        reasons.append("generic_think->deepseek_r1")

    # --- Tool-call parser selection ---
    if (
        model_type in {"lfm2", "lfm2_moe"}
        or "<|tool_call_start|>" in chat_template
    ):
        if "<|tool_call_start|>" in chat_template:
            tool_call_parser = "lfm2"
            reasons.append("lfm2_tool->lfm2")
    elif model_type == "gpt_oss" or any("gptoss" in a for a in architectures):
        tool_call_parser = "openai"
        reasons.append("gpt_oss_tool->openai")
    elif model_type in {"glm4_moe", "glm4"} and "<tool_call>" in chat_template:
        tool_call_parser = "glm45"
        reasons.append("glm4_tool->glm45")
    elif model_type == "gemma4" and "call:" in chat_template:
        tool_call_parser = "gemma4"
        reasons.append("gemma4_tool->gemma4")
    elif "<tool_call>" in chat_template:
        if "<function=" in chat_template:
            tool_call_parser = "qwen3_coder"
            reasons.append("xml_tool->qwen3_coder")
        else:
            tool_call_parser = "hermes"
            reasons.append("hermes_tool->hermes")
    elif "[TOOL_CALLS]" in chat_template:
        tool_call_parser = "mistral"
        reasons.append("mistral_tool->mistral")
    elif "<|python_tag|>" in chat_template:
        tool_call_parser = "llama3_json"
        reasons.append("llama_tool->llama3_json")

    r_overridden, r_val = _normalize_override("VLLM_LMSTUDIO_REASONING_PARSER")
    if r_overridden:
        reasoning_parser = r_val
        reasons.append(f"override_reasoning={r_val or 'none'}")

    t_overridden, t_val = _normalize_override("VLLM_LMSTUDIO_TOOL_CALL_PARSER")
    if t_overridden:
        tool_call_parser = t_val
        reasons.append(f"override_tool={t_val or 'none'}")

    return ModelParserSelection(
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        enable_auto_tool_choice=bool(tool_call_parser),
        reason=",".join(reasons) if reasons else "none",
    )

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import __version__
from .model_parsers import detect_model_parsers

_CLI_START_WALL_S = time.time()
_CLI_START_MONO_NS = time.monotonic_ns()


DEFAULT_CONTEXT_LENGTH = 8192


@dataclass(frozen=True)
class DiscoveredModel:
    model_id: str
    model_path: str
    discovered_path: str = ""
    estimated_size: int = 0
    model_type: str = "llm"
    engine_type: str = "batched"
    config_model_type: str = ""


@dataclass(frozen=True)
class LaunchConfig:
    model: DiscoveredModel
    host: str
    port: int
    log_level: str
    max_num_seqs: int | None
    max_model_len: int
    context_length_source: str
    memory_guard: str | None
    memory_guard_gb: float | None
    vllm_args: list[str]
    env_updates: dict[str, str]
    model_alias: str | None = None
    is_pinned: bool = True
    is_default: bool = True
    is_favorite: bool = False
    is_hidden: bool = False
    max_tokens: int | None = None
    reasoning_parser: str | None = None
    tool_call_parser: str | None = None
    enable_auto_tool_choice: bool = False
    parser_detection_reason: str = "none"
    max_num_batched_tokens: int | None = None
    enable_prefix_caching: bool | None = None
    additional_config: dict[str, object] | None = None
    cli_start_wall_s: float = _CLI_START_WALL_S
    cli_start_mono_ns: int = _CLI_START_MONO_NS


def format_startup_error(message: str, code: str = "model_load_failed") -> str:
    payload = {
        "schemaVersion": 1,
        "code": code,
        "message": message,
    }
    return f"LMSTUDIO_STARTUP_ERROR:{json.dumps(payload)}"


def emit_startup_error(message: str, code: str = "model_load_failed") -> None:
    sys.stderr.write(format_startup_error(message, code=code) + "\n")
    sys.stderr.flush()


def build_omlx_compat_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-metal-lmstudio",
        description="LM Studio omlx-server compatibility adapter for vLLM-Metal",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
    )
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Start OpenAI-compatible server")
    serve_parser.add_argument("--model-dir", type=str, default=None)
    serve_parser.add_argument("--host", type=str, default=None)
    serve_parser.add_argument("--port", type=int, default=None)
    serve_parser.add_argument(
        "--log-level",
        type=str,
        choices=["trace", "debug", "info", "warning", "error"],
        default=None,
    )
    serve_parser.add_argument("--sse-keepalive-mode", type=str, default=None)
    serve_parser.add_argument("--max-audio-upload-size", type=str, default=None)
    serve_parser.add_argument("--max-image-upload-size", type=str, default=None)
    serve_parser.add_argument("--max-image-side-length", type=int, default=None)
    serve_parser.add_argument("--max-concurrent-requests", type=int, default=None)
    serve_parser.add_argument("--embedding-batch-size", type=int, default=None)
    serve_parser.add_argument("--memory-guard", type=str, default=None)
    serve_parser.add_argument("--memory-guard-gb", type=float, default=None)
    serve_parser.add_argument("--paged-ssd-cache-dir", type=str, default=None)
    serve_parser.add_argument("--paged-ssd-cache-max-size", type=str, default=None)
    serve_parser.add_argument("--hot-cache-max-size", type=str, default=None)
    serve_parser.add_argument(
        "--hot-cache-write-through", action="store_true", default=None
    )
    serve_parser.add_argument("--no-cache", action="store_true")
    serve_parser.add_argument("--initial-cache-blocks", type=int, default=None)
    serve_parser.add_argument("--mcp-config", type=str, default=None)
    serve_parser.add_argument("--hf-endpoint", type=str, default=None)
    serve_parser.add_argument(
        "--hf-cache",
        dest="hf_cache_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    serve_parser.add_argument("--ms-endpoint", type=str, default=None)
    serve_parser.add_argument("--http-proxy", type=str, default=None)
    serve_parser.add_argument("--https-proxy", type=str, default=None)
    serve_parser.add_argument("--no-proxy", type=str, default=None)
    serve_parser.add_argument("--ca-bundle", type=str, default=None)
    serve_parser.add_argument("--base-path", type=str, default=None)
    serve_parser.add_argument("--context-length", type=int, default=None)
    serve_parser.add_argument("--max-context-window", type=int, default=None)
    serve_parser.add_argument("--max-model-len", type=int, default=None)
    serve_parser.add_argument("--api-key", type=str, default=None)
    serve_parser.add_argument("--headless", action="store_true")

    return parser


def discover_model_in_dir(model_dir: str | Path) -> DiscoveredModel:
    root = Path(model_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {root}")

    candidates: list[Path] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        # Symlinks to directories are valid and preserve weights without duplication.
        if entry.is_dir():
            candidates.append(entry)

    if not candidates:
        raise FileNotFoundError(f"No model directories found in {root}")

    # Prefer entries containing config.json if multiple directories exist.
    with_config = [c for c in candidates if (c / "config.json").exists()]
    chosen = with_config[0] if with_config else candidates[0]
    resolved = chosen.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Broken model symlink: {chosen} -> {resolved}")

    config_model_type = ""
    model_type = "llm"
    engine_type = "batched"
    config_data = _read_json_dict(resolved / "config.json")
    if config_data:
        raw_mt = config_data.get("model_type")
        if isinstance(raw_mt, str):
            config_model_type = raw_mt
        if "vision_config" in config_data:
            model_type = "vlm"
            engine_type = "vlm"

    estimated_size = 0
    try:
        for f in resolved.rglob("*"):
            if f.is_file() and not f.name.startswith("."):
                estimated_size += f.stat().st_size
    except OSError:
        pass

    return DiscoveredModel(
        model_id=chosen.name,
        model_path=str(resolved),
        discovered_path=str(chosen),
        estimated_size=estimated_size,
        model_type=model_type,
        engine_type=engine_type,
        config_model_type=config_model_type,
    )


def _map_log_level(omlx_level: str | None) -> tuple[str, str]:
    """Return (vllm_logging_level, uvicorn_log_level)."""
    if not omlx_level:
        return ("INFO", "info")
    normalized = omlx_level.lower()
    if normalized == "trace":
        return ("DEBUG", "debug")
    if normalized in {"debug", "info", "warning", "error"}:
        return (normalized.upper(), normalized)
    return ("INFO", "info")


def _extract_primary_host(raw_host: str | None) -> str:
    if not raw_host:
        return "127.0.0.1"
    parts = [part.strip() for part in raw_host.split(",") if part.strip()]
    return parts[0] if parts else "127.0.0.1"


_PYTHON_PREFIX_FLAGS = frozenset("BuEsSOIqvP")


def normalize_omlx_invocation(argv: Sequence[str]) -> list[str]:
    """Strip leading Python interpreter flags and `-m omlx_engine` prefix if present."""
    args = list(argv)
    idx = 0
    prefix_unbuffered = False
    while idx < len(args):
        cur = args[idx]
        if cur == "-m" and idx + 1 < len(args) and args[idx + 1] == "omlx_engine":
            if prefix_unbuffered:
                os.environ["PYTHONUNBUFFERED"] = "1"
            return args[idx + 2 :]
        if cur == "-momlx_engine":
            if prefix_unbuffered:
                os.environ["PYTHONUNBUFFERED"] = "1"
            return args[idx + 1 :]
        if (
            cur.startswith("-")
            and not cur.startswith("--")
            and len(cur) > 1
            and all(ch in _PYTHON_PREFIX_FLAGS for ch in cur[1:])
        ):
            if "u" in cur[1:]:
                prefix_unbuffered = True
            idx += 1
            continue
        break
    return args


def _redact_sensitive_flags(tokens: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for tok in tokens:
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if tok in {"--api-key", "--hf-token", "--token"}:
            redacted.append(tok)
            redact_next = True
            continue
        if tok.startswith(("--api-key=", "--hf-token=", "--token=")):
            key = tok.split("=", 1)[0]
            redacted.append(f"{key}=<redacted>")
            continue
        redacted.append(tok)
    return redacted


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        iv = int(value)
        return iv if iv > 0 and iv == value else None
    if isinstance(value, str) and value.strip().isdigit():
        iv = int(value.strip())
        return iv if iv > 0 else None
    return None


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _resolve_managed_settings(
    base_path: str | None,
    model: DiscoveredModel,
) -> dict[str, object]:
    """Read LM Studio / oMLX managed settings from --base-path if present."""
    if not base_path:
        return {}

    base = Path(base_path)
    resolved: dict[str, object] = {}

    model_settings_data = _read_json_dict(base / "model_settings.json")
    if model_settings_data:
        models_map = model_settings_data.get("models")
        if isinstance(models_map, dict):
            entry = None
            for key in (model.model_id, Path(model.model_path).name):
                candidate = models_map.get(key)
                if isinstance(candidate, dict):
                    entry = candidate
                    break
            if entry is None and len(models_map) == 1:
                only_val = next(iter(models_map.values()))
                if isinstance(only_val, dict):
                    entry = only_val
            if entry is not None:
                for field_name in (
                    "max_context_window",
                    "max_context_length",
                    "context_length",
                ):
                    ctx = _positive_int(entry.get(field_name))
                    if ctx is not None:
                        resolved["model_context_length"] = ctx
                        break
                alias = entry.get("model_alias")
                if isinstance(alias, str) and alias.strip():
                    resolved["model_alias"] = alias.strip()
                for bool_key in ("is_pinned", "is_default", "is_favorite", "is_hidden"):
                    val = entry.get(bool_key)
                    if isinstance(val, bool):
                        resolved[bool_key] = val
                max_tok = _positive_int(entry.get("max_tokens"))
                if max_tok is not None:
                    resolved["max_tokens"] = max_tok

    settings_data = _read_json_dict(base / "settings.json")
    if settings_data:
        sampling = settings_data.get("sampling")
        if isinstance(sampling, dict):
            for field_name in ("max_context_window_policy", "max_context_window"):
                ctx = _positive_int(sampling.get(field_name))
                if ctx is not None:
                    resolved["global_context_length"] = ctx
                    break

        scheduler = settings_data.get("scheduler")
        if isinstance(scheduler, dict):
            seqs = _positive_int(
                scheduler.get("max_concurrent_requests")
                or scheduler.get("max_num_seqs")
            )
            if seqs is not None:
                resolved["max_concurrent_requests"] = seqs

        memory = settings_data.get("memory")
        if isinstance(memory, dict):
            tier = memory.get("memory_guard_tier")
            if isinstance(tier, str) and tier.strip():
                resolved["memory_guard"] = tier.strip()
            ceiling = memory.get("memory_guard_custom_ceiling_gb")
            if (
                isinstance(ceiling, (int, float))
                and not isinstance(ceiling, bool)
                and ceiling > 0
            ):
                resolved["memory_guard_gb"] = float(ceiling)

    return resolved


def _resolve_context_length(
    args: argparse.Namespace,
    managed: dict[str, object],
) -> tuple[int, str]:
    """Resolve max_model_len: CLI > model_settings.json > settings.json > 8192 fallback."""
    for flag_name, attr_name in (
        ("--context-length", "context_length"),
        ("--max-context-window", "max_context_window"),
        ("--max-model-len", "max_model_len"),
    ):
        raw_val = getattr(args, attr_name, None)
        if raw_val is not None:
            if raw_val <= 0:
                raise ValueError(f"{flag_name} must be a positive integer")
            return int(raw_val), f"cli:{flag_name}"

    model_ctx = managed.get("model_context_length")
    if isinstance(model_ctx, int) and model_ctx > 0:
        return model_ctx, "base_path:model_settings.json"

    global_ctx = managed.get("global_context_length")
    if isinstance(global_ctx, int) and global_ctx > 0:
        return global_ctx, "base_path:settings.json"

    return DEFAULT_CONTEXT_LENGTH, "default_fallback"


def translate_serve_args(
    args: argparse.Namespace,
    unknown_args: Sequence[str] = (),
) -> LaunchConfig:
    if unknown_args:
        safe_unknown = _redact_sensitive_flags(unknown_args)
        sys.stderr.write(
            f"[vllm-metal-lmstudio] Ignoring unsupported oMLX flags: {' '.join(safe_unknown)}\n"
        )
        sys.stderr.flush()

    if not args.model_dir:
        raise ValueError("--model-dir is required for serve")

    model = discover_model_in_dir(args.model_dir)
    managed = _resolve_managed_settings(getattr(args, "base_path", None), model)
    max_model_len, context_length_source = _resolve_context_length(args, managed)

    host = _extract_primary_host(args.host)
    port = args.port if args.port is not None else 8000
    vllm_log_level, uvicorn_log_level = _map_log_level(args.log_level)

    max_num_seqs = None
    if args.max_concurrent_requests is not None:
        if args.max_concurrent_requests <= 0:
            raise ValueError("--max-concurrent-requests must be a positive integer")
        max_num_seqs = int(args.max_concurrent_requests)
    elif isinstance(managed.get("max_concurrent_requests"), int):
        max_num_seqs = int(managed["max_concurrent_requests"])

    memory_guard = args.memory_guard
    if memory_guard is None and isinstance(managed.get("memory_guard"), str):
        memory_guard = str(managed["memory_guard"])

    memory_guard_gb = args.memory_guard_gb
    if memory_guard_gb is None and isinstance(managed.get("memory_guard_gb"), float):
        memory_guard_gb = float(managed["memory_guard_gb"])

    env_updates: dict[str, str] = {
        "VLLM_LOGGING_LEVEL": vllm_log_level,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": os.environ.get("VLLM_NO_USAGE_STATS", "1"),
        "VLLM_DO_NOT_TRACK": os.environ.get("VLLM_DO_NOT_TRACK", "1"),
    }
    if model.model_type == "llm":
        env_updates["VLLM_METAL_MULTIMODAL_MODE"] = os.environ.get(
            "VLLM_METAL_MULTIMODAL_MODE", "text-only"
        )
        env_updates["VLLM_LMSTUDIO_SKIP_TORCHVISION"] = os.environ.get(
            "VLLM_LMSTUDIO_SKIP_TORCHVISION", "1"
        )
    if args.hf_endpoint:
        env_updates["HF_ENDPOINT"] = args.hf_endpoint
    if args.http_proxy:
        env_updates["HTTP_PROXY"] = args.http_proxy
        env_updates["http_proxy"] = args.http_proxy
    if args.https_proxy:
        env_updates["HTTPS_PROXY"] = args.https_proxy
        env_updates["https_proxy"] = args.https_proxy
    if args.no_proxy:
        env_updates["NO_PROXY"] = args.no_proxy
        env_updates["no_proxy"] = args.no_proxy
    if args.ca_bundle:
        env_updates["REQUESTS_CA_BUNDLE"] = args.ca_bundle
        env_updates["SSL_CERT_FILE"] = args.ca_bundle

    model_alias = managed.get("model_alias")
    if not isinstance(model_alias, str) or not model_alias:
        model_alias = None
    is_pinned = managed.get("is_pinned") if isinstance(managed.get("is_pinned"), bool) else True
    is_default = managed.get("is_default") if isinstance(managed.get("is_default"), bool) else True
    is_favorite = managed.get("is_favorite") if isinstance(managed.get("is_favorite"), bool) else False
    is_hidden = managed.get("is_hidden") if isinstance(managed.get("is_hidden"), bool) else False
    max_tokens = managed.get("max_tokens") if isinstance(managed.get("max_tokens"), int) else None

    parser_sel = detect_model_parsers(model.model_path)
    max_num_batched_tokens = _positive_int(
        os.environ.get("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS")
    )
    enable_prefix_caching: bool | None = None
    raw_prefix = os.environ.get("VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING", "").strip().lower()
    if raw_prefix in {"1", "true", "yes", "on"}:
        enable_prefix_caching = True
    elif raw_prefix in {"0", "false", "no", "off"}:
        enable_prefix_caching = False

    additional_config: dict[str, object] = {}
    raw_tq = os.environ.get("VLLM_LMSTUDIO_TURBOQUANT", "").strip().lower()
    enable_tq = raw_tq in {"1", "true", "yes", "on"}

    if enable_tq:
        additional_config["turboquant"] = True
        k_quant = os.environ.get("VLLM_LMSTUDIO_TURBOQUANT_K_QUANT", "").strip() or "q4_0"
        v_quant = os.environ.get("VLLM_LMSTUDIO_TURBOQUANT_V_QUANT", "").strip()
        if k_quant:
            additional_config["k_quant"] = k_quant
        if v_quant:
            additional_config["v_quant"] = v_quant

    served_names = [model.model_id]
    if model_alias and model_alias not in served_names:
        served_names.append(model_alias)

    # Preserve vLLM-Metal's adaptive KV cache safeguards; never raise gpu_memory_utilization.
    vllm_args = [
        "--model",
        model.model_path,
        "--tokenizer",
        model.model_path,
        "--max-model-len",
        str(max_model_len),
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        *served_names,
        "--uvicorn-log-level",
        uvicorn_log_level,
    ]
    if max_num_seqs is not None:
        vllm_args.extend(["--max-num-seqs", str(max_num_seqs)])
    if max_num_batched_tokens is not None:
        vllm_args.extend(["--max-num-batched-tokens", str(max_num_batched_tokens)])
    if enable_prefix_caching is True:
        vllm_args.append("--enable-prefix-caching")
    elif enable_prefix_caching is False:
        vllm_args.append("--no-enable-prefix-caching")
    if parser_sel.reasoning_parser:
        vllm_args.extend(["--reasoning-parser", parser_sel.reasoning_parser])
    if parser_sel.enable_auto_tool_choice and parser_sel.tool_call_parser:
        vllm_args.extend(
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                parser_sel.tool_call_parser,
            ]
        )

    if os.environ.get("VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS", "1") != "0":
        vllm_args.append("--disable-fastapi-docs")
    if os.environ.get("VLLM_LMSTUDIO_DISABLE_ACCESS_LOG", "1") != "0":
        vllm_args.append("--disable-uvicorn-access-log")
    if additional_config:
        vllm_args.extend(["--additional-config", json.dumps(additional_config)])
    if os.environ.get("VLLM_TRUST_REMOTE_CODE") == "1":
        vllm_args.append("--trust-remote-code")

    return LaunchConfig(
        model=model,
        host=host,
        port=port,
        log_level=uvicorn_log_level,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        context_length_source=context_length_source,
        memory_guard=memory_guard,
        memory_guard_gb=memory_guard_gb,
        vllm_args=vllm_args,
        env_updates=env_updates,
        model_alias=model_alias,
        is_pinned=is_pinned,
        is_default=is_default,
        is_favorite=is_favorite,
        is_hidden=is_hidden,
        max_tokens=max_tokens,
        reasoning_parser=parser_sel.reasoning_parser,
        tool_call_parser=parser_sel.tool_call_parser,
        enable_auto_tool_choice=parser_sel.enable_auto_tool_choice,
        parser_detection_reason=parser_sel.reason,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_prefix_caching=enable_prefix_caching,
        additional_config=additional_config or None,
    )


def get_lms_api_key() -> str:
    api_key = os.environ.get("LMS_OMLX_API_KEY", "")
    if not api_key:
        raise RuntimeError("LMS_OMLX_API_KEY must be set")
    return api_key


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = normalize_omlx_invocation(
        list(sys.argv[1:] if argv is None else argv)
    )
    parser = build_omlx_compat_parser()
    args, unknown_args = parser.parse_known_args(raw_argv)

    if args.command != "serve":
        parser.print_help()
        return 1

    try:
        get_lms_api_key()
        launch_config = translate_serve_args(args, unknown_args)
    except Exception as exc:
        emit_startup_error(str(exc) or type(exc).__name__)
        return 1

    for key, value in launch_config.env_updates.items():
        os.environ[key] = value

    try:
        import sitecustomize as _sitecustomize

        _sitecustomize.install_text_only_import_optimizations()
    except Exception:
        pass

    from .serving import run_vllm_server

    return run_vllm_server(launch_config)

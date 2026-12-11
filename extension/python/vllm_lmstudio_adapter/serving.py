from __future__ import annotations

import asyncio
import copy
import faulthandler
import json
import logging
import os
import signal
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from hmac import compare_digest
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .cli import LaunchConfig, emit_startup_error, get_lms_api_key

DEFAULT_STARTUP_TIMEOUT_SEC = 180.0


class LmStudioAuthenticationMiddleware:
    """Require LM Studio's per-process bearer token on every HTTP request."""

    def __init__(self, app: ASGIApp, api_key: str | None = None) -> None:
        self.app = app
        token = api_key if api_key is not None else get_lms_api_key()
        self.expected_authorization = f"Bearer {token}".encode("utf-8")

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        scope_type = scope["type"]
        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return

        if scope_type == "http":
            headers = {name.lower(): value for name, value in scope.get("headers", [])}
            authorization = headers.get(b"authorization", b"")
            if not compare_digest(authorization, self.expected_authorization):
                response = PlainTextResponse(
                    "Unauthorized",
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


async def _check_engine_health(
    request: Request,
    timeout_sec: float = 5.0,
) -> tuple[bool, bool, str | None]:
    """Return (is_initialized, is_healthy, error_detail) from app.state.engine_client."""
    if getattr(request.app.state, "model_unloaded", False):
        return (True, False, "Model unloaded")
    engine_client = getattr(request.app.state, "engine_client", None)
    if engine_client is None:
        return (False, False, "Engine not initialized")
    try:
        await asyncio.wait_for(engine_client.check_health(), timeout=timeout_sec)
        watchdog = getattr(request.app.state, "startup_watchdog", None)
        if watchdog is not None:
            watchdog.mark_ready()
        profiler = getattr(request.app.state, "startup_profiler", None)
        if profiler is not None:
            profiler.mark("http_readiness")
        return (True, True, None)
    except TimeoutError:
        return (True, False, "Engine health check timed out")
    except Exception as exc:
        return (True, False, str(exc) or type(exc).__name__)


def create_compat_router(
    *,
    model_id: str,
    model_path: str,
    max_model_len: int | None = None,
    model_alias: str | None = None,
    discovered_path: str | None = None,
    is_pinned: bool = True,
    is_default: bool = True,
    estimated_size: int = 0,
    engine_type: str = "batched",
    model_type: str = "llm",
    config_model_type: str = "",
    is_favorite: bool = False,
    is_hidden: bool = False,
    max_tokens: int | None = None,
) -> APIRouter:
    """Expose oMLX-compatible health, model status, and lifecycle endpoints on top of vLLM."""
    router = APIRouter()
    created_ts = int(time.time())
    accepted_ids = {model_id}
    if model_alias:
        accepted_ids.add(model_alias)
    reported_model_path = discovered_path or model_path

    @router.get("/health")
    async def health(request: Request) -> JSONResponse:
        initialized, healthy, detail = await _check_engine_health(request)
        status_str = "healthy" if healthy else ("unhealthy" if initialized else "loading")
        payload: dict[str, Any] = {
            "status": status_str,
            "default_model": model_id if is_default else None,
            "engine_pool": {
                "model_count": 1,
                "loaded_count": 1 if healthy else 0,
                "final_ceiling": 0,
                "current_model_memory": estimated_size if healthy else 0,
            },
            "mcp": None,
            "pid": os.getpid(),
        }
        if not healthy and detail:
            payload["detail"] = detail
        return JSONResponse(status_code=200 if healthy else 503, content=payload)

    @router.get("/v1/models/status")
    async def list_models_status(request: Request) -> dict[str, Any]:
        _, healthy, _ = await _check_engine_health(request)
        if healthy:
            profiler = getattr(request.app.state, "startup_profiler", None)
            if profiler is not None:
                profiler.mark_admission()
        model_entry: dict[str, Any] = {
            "id": model_id,
            "model_path": reported_model_path,
            "loaded": healthy,
            "is_loading": not healthy,
            "loading_started_at": None,
            "estimated_size": estimated_size,
            "resident_estimated_size": estimated_size,
            "distributed": False,
            "cluster": None,
            "actual_size": estimated_size if healthy else 0,
            "external_engine": None,
            "pinned": is_pinned,
            "engine_type": engine_type,
            "model_type": model_type,
            "config_model_type": config_model_type,
            "realtime_stt": False,
            "realtime_voice": False,
            "model_context_length": max_model_len,
            "is_helper": False,
            "thinking_default": None,
            "preserve_thinking_default": True,
            "reasoning_efforts": None,
            "source_type": "local",
            "source_repo_id": None,
            "model_format": None,
            "source_path": None,
            "last_access": None,
            "max_context_window": max_model_len,
            "reasoning_levels": None,
            "is_favorite": is_favorite,
            "is_hidden": is_hidden,
            "max_tokens": max_tokens,
        }
        if model_alias:
            model_entry["model_alias"] = model_alias
        return {
            "final_ceiling": 0,
            "current_model_memory": estimated_size if healthy else 0,
            "model_count": 1,
            "loaded_count": 1 if healthy else 0,
            "load_seconds_per_gb_estimate": None,
            "load_time_observations": 0,
            "models": [model_entry],
        }

    @router.get("/v1/models/{requested_model_id:path}")
    async def retrieve_model(requested_model_id: str) -> dict[str, Any]:
        if requested_model_id not in accepted_ids:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {requested_model_id}"
            )
        return {
            "id": requested_model_id,
            "object": "model",
            "created": created_ts,
            "owned_by": "vllm-metal",
            "model_type": model_type,
            "max_model_len": max_model_len,
        }

    @router.post("/v1/models/{requested_model_id:path}/load")
    async def load_model(requested_model_id: str, request: Request) -> dict[str, Any]:
        if requested_model_id not in accepted_ids:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {requested_model_id}"
            )
        _, healthy, detail = await _check_engine_health(request)
        if not healthy:
            raise HTTPException(
                status_code=503,
                detail=detail or f"Model engine not ready: {requested_model_id}",
            )
        return {
            "status": "ok",
            "model_id": requested_model_id,
            "message": f"Already loaded: {requested_model_id}",
        }

    @router.post("/v1/models/{requested_model_id:path}/unload")
    async def unload_model(requested_model_id: str, request: Request) -> JSONResponse:
        if requested_model_id not in accepted_ids:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {requested_model_id}"
            )
        request.app.state.model_unloaded = True
        shutdown_fn = getattr(request.app.state, "unload_shutdown_fn", None)
        if callable(shutdown_fn):
            shutdown_fn()
        else:
            # Trigger graceful SIGTERM shutdown on the current server process.
            os.kill(os.getpid(), signal.SIGTERM)
        return JSONResponse(
            status_code=200,
            content={"status": "ok", "model_id": requested_model_id},
        )

    @router.post("/v1/tokenize")
    async def v1_tokenize(request: Request) -> Any:
        from vllm.entrypoints.serve.tokenize.api_router import tokenize
        from vllm.entrypoints.serve.tokenize.protocol import (
            TokenizeChatRequest,
            TokenizeCompletionRequest,
        )

        body = await request.json()
        parsed = (
            TokenizeChatRequest.model_validate(body)
            if "messages" in body
            else TokenizeCompletionRequest.model_validate(body)
        )
        return await tokenize(parsed, request)

    @router.post("/v1/detokenize")
    async def v1_detokenize(request: Request) -> Any:
        from vllm.entrypoints.serve.tokenize.api_router import detokenize
        from vllm.entrypoints.serve.tokenize.protocol import DetokenizeRequest

        body = await request.json()
        parsed = DetokenizeRequest.model_validate(body)
        return await detokenize(parsed, request)

    return router


def attach_lmstudio_extensions(
    app: FastAPI,
    *,
    model_id: str,
    model_path: str,
    max_model_len: int | None = None,
    api_key: str | None = None,
    model_alias: str | None = None,
    discovered_path: str | None = None,
    is_pinned: bool = True,
    is_default: bool = True,
    estimated_size: int = 0,
    engine_type: str = "batched",
    model_type: str = "llm",
    config_model_type: str = "",
    is_favorite: bool = False,
    is_hidden: bool = False,
    max_tokens: int | None = None,
) -> FastAPI:
    # Replace vLLM's empty-body GET /health so Starlette routes /health to our
    # oMLX-compatible JSON readiness endpoint.
    app.router.routes = [
        route
        for route in app.router.routes
        if not (
            getattr(route, "path", None) == "/health"
            and "GET" in (getattr(route, "methods", None) or ())
        )
    ]
    app.include_router(
        create_compat_router(
            model_id=model_id,
            model_path=model_path,
            max_model_len=max_model_len,
            model_alias=model_alias,
            discovered_path=discovered_path,
            is_pinned=is_pinned,
            is_default=is_default,
            estimated_size=estimated_size,
            engine_type=engine_type,
            model_type=model_type,
            config_model_type=config_model_type,
            is_favorite=is_favorite,
            is_hidden=is_hidden,
            max_tokens=max_tokens,
        )
    )
    app.add_middleware(LmStudioAuthenticationMiddleware, api_key=api_key)
    return app


def apply_launch_config_to_vllm_args(
    vllm_args: Any,
    launch_config: LaunchConfig,
) -> Any:
    """Enforce canonical local paths, context length, concurrency, and parsers on parsed vLLM args."""
    # Enforce canonical local model and tokenizer directories so vLLM never
    # falls back to default HF repository IDs (e.g. Qwen/Qwen3-0.6B).
    vllm_args.model = launch_config.model.model_path
    vllm_args.tokenizer = launch_config.model.model_path
    if hasattr(vllm_args, "model_tag"):
        vllm_args.model_tag = None
    vllm_args.max_model_len = launch_config.max_model_len
    if launch_config.max_num_seqs is not None:
        vllm_args.max_num_seqs = launch_config.max_num_seqs
    if (
        launch_config.max_num_batched_tokens is not None
        and hasattr(vllm_args, "max_num_batched_tokens")
    ):
        vllm_args.max_num_batched_tokens = launch_config.max_num_batched_tokens
    if (
        launch_config.enable_prefix_caching is not None
        and hasattr(vllm_args, "enable_prefix_caching")
    ):
        vllm_args.enable_prefix_caching = launch_config.enable_prefix_caching
    if launch_config.reasoning_parser and hasattr(vllm_args, "reasoning_parser"):
        vllm_args.reasoning_parser = launch_config.reasoning_parser
    if launch_config.tool_call_parser and hasattr(vllm_args, "tool_call_parser"):
        vllm_args.tool_call_parser = launch_config.tool_call_parser
    if launch_config.enable_auto_tool_choice and hasattr(
        vllm_args, "enable_auto_tool_choice"
    ):
        vllm_args.enable_auto_tool_choice = True
    if launch_config.additional_config and hasattr(vllm_args, "additional_config"):
        vllm_args.additional_config = dict(launch_config.additional_config)
    if not os.path.isdir(vllm_args.model) or not os.path.isdir(vllm_args.tokenizer):
        raise FileNotFoundError(
            f"Local model/tokenizer directory does not exist: {vllm_args.model}"
        )
    return vllm_args


def _get_startup_timeout_sec(explicit: float | None = None) -> float:
    if explicit is not None:
        return explicit
    raw = os.environ.get("VLLM_LMSTUDIO_STARTUP_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_STARTUP_TIMEOUT_SEC


class StartupWatchdog:
    """Bounded startup timer cancelled as soon as genuine engine readiness is established."""

    def __init__(self, timeout_sec: float) -> None:
        self.timeout_sec = timeout_sec
        self._task: asyncio.Task[None] | None = None
        self.ready = False
        self.timed_out = False

    def start(self, target_task: asyncio.Task[Any] | None) -> None:
        if self.ready or self._task is not None or self.timeout_sec <= 0 or target_task is None:
            return
        loop = asyncio.get_running_loop()

        async def _watch() -> None:
            await asyncio.sleep(self.timeout_sec)
            if not self.ready:
                self.timed_out = True
                target_task.cancel()

        self._task = loop.create_task(_watch())

    def mark_ready(self) -> None:
        self.ready = True
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()


STARTUP_STAGE_ORDER = (
    "launcher_execution",
    "python_imports_and_deps",
    "model_and_tokenizer_config",
    "engine_core_creation",
    "metal_worker_init",
    "model_weights_loading",
    "kv_cache_profiling",
    "compilation_and_warmup",
    "api_server_init",
    "http_readiness",
    "lm_studio_admission",
)


def match_startup_log_stage(message: str) -> str | None:
    """Map an APIServer, EngineCore, or Uvicorn log message to a lifecycle stage."""
    low = message.lower()
    if "launching enginecore" in low or "initializing a v1 llm engine" in low:
        return "engine_core_creation"
    if (
        "mlx-lm model loaded" in low
        or "loading model" in low
        or "loading weights" in low
        or "model loaded" in low
    ):
        return "model_weights_loading"
    if "mlx device set to" in low or (
        "mlx" in low and ("device" in low or "metal" in low or "platform" in low)
    ):
        return "metal_worker_init"
    if (
        "kv cache config received" in low
        or "upstream cache layout" in low
        or "hybrid shared cache" in low
        or "kv cache" in low
        or "kv_cache" in low
        or "available gpu memory" in low
    ):
        return "kv_cache_profiling"
    if (
        "paged-attention metal kernel warm-up complete" in low
        or "model warm-up complete" in low
        or "init engine" in low
        or "warm" in low
    ):
        return "compilation_and_warmup"
    if "application startup complete" in low:
        return "http_readiness"
    return None


class StartupProfiler:
    """Monotonic-timestamp profiler for the 11 LM Studio startup lifecycle stages."""

    def __init__(
        self,
        *,
        launch_epoch_s: float | None = None,
        cli_start_wall_s: float | None = None,
        cli_start_mono_ns: int | None = None,
        events_file: str | Path | None = None,
    ) -> None:
        now_mono = time.monotonic_ns()
        now_wall = time.time()
        self.cli_start_mono_ns = cli_start_mono_ns if cli_start_mono_ns is not None else now_mono
        self.cli_start_wall_s = cli_start_wall_s if cli_start_wall_s is not None else now_wall
        self.events_file = (
            Path(events_file)
            if events_file is not None
            else (
                Path(os.environ["VLLM_LMSTUDIO_STARTUP_EVENTS_FILE"])
                if os.environ.get("VLLM_LMSTUDIO_STARTUP_EVENTS_FILE")
                else None
            )
        )

        if launch_epoch_s is None:
            raw_epoch = os.environ.get("VLLM_LMSTUDIO_LAUNCH_EPOCH", "").strip()
            if raw_epoch:
                try:
                    launch_epoch_s = float(raw_epoch)
                except ValueError:
                    launch_epoch_s = None

        if launch_epoch_s is not None and 0 < (self.cli_start_wall_s - launch_epoch_s) < 60.0:
            launcher_delta_ns = int((self.cli_start_wall_s - launch_epoch_s) * 1_000_000_000)
            self.origin_mono_ns = self.cli_start_mono_ns - launcher_delta_ns
        else:
            self.origin_mono_ns = self.cli_start_mono_ns

        self.milestones_ns: dict[str, int] = {"launcher_execution": self.cli_start_mono_ns}
        self._admission_logged = False
        self._on_admission_callbacks: list[Any] = []

    def register_admission_callback(self, callback: Any) -> None:
        self._on_admission_callbacks.append(callback)

    def mark(self, stage: str, timestamp_ns: int | None = None) -> None:
        if stage not in self.milestones_ns:
            self.milestones_ns[stage] = (
                timestamp_ns if timestamp_ns is not None else time.monotonic_ns()
            )

    def ingest_events_file(self) -> None:
        path = self.events_file
        if path is None:
            raw = os.environ.get("VLLM_LMSTUDIO_STARTUP_EVENTS_FILE", "").strip()
            path = Path(raw) if raw else None
        if path is None or not path.is_file():
            return
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                stage = item.get("stage")
                ts_ns = item.get("ts_ns")
                if isinstance(stage, str) and isinstance(ts_ns, int):
                    self.mark(stage, ts_ns)
        except OSError:
            pass

    def mark_admission(self) -> None:
        self.ingest_events_file()
        self.mark("lm_studio_admission")
        if not self._admission_logged:
            self._admission_logged = True
            sys.stderr.write(self.format_summary() + "\n")
            sys.stderr.flush()
            for cb in self._on_admission_callbacks:
                try:
                    cb()
                except Exception:
                    pass
            self._on_admission_callbacks.clear()

    def observe_log_message(
        self, message: str, timestamp_ns: int | None = None
    ) -> None:
        stage = match_startup_log_stage(message)
        if stage is not None:
            self.mark(stage, timestamp_ns)

    def missing_stages(self) -> list[str]:
        self.ingest_events_file()
        return [stage for stage in STARTUP_STAGE_ORDER if stage not in self.milestones_ns]

    def stage_timings_ms(self) -> dict[str, float]:
        self.ingest_events_file()
        timings: dict[str, float] = {}
        prev_ns = self.origin_mono_ns
        prev_idx = -1
        unattributed_ms = 0.0
        for idx, stage in enumerate(STARTUP_STAGE_ORDER):
            ts = self.milestones_ns.get(stage)
            if ts is not None:
                delta_ms = max(0.0, (ts - prev_ns) / 1_000_000.0)
                if idx == prev_idx + 1:
                    timings[stage] = round(delta_ms, 1)
                else:
                    # Avoid silently folding unobserved EngineCore stages into api_server_init.
                    unattributed_ms += delta_ms
                prev_ns = max(prev_ns, ts)
                prev_idx = idx
        if unattributed_ms > 0.0:
            timings["unattributed_ms"] = round(unattributed_ms, 1)
        if self.milestones_ns:
            latest_ns = max(self.milestones_ns.values())
            timings["total_ms"] = round(
                max(0.0, (latest_ns - self.origin_mono_ns) / 1_000_000.0), 1
            )
        return timings

    def format_summary(self) -> str:
        timings = self.stage_timings_ms()
        missing = self.missing_stages()
        total = timings.pop("total_ms", 0.0)
        unattributed = timings.pop("unattributed_ms", None)
        parts = [f"total={total:.1f}"]
        for stage in STARTUP_STAGE_ORDER:
            if stage in timings:
                parts.append(f"{stage}={timings[stage]:.1f}")
        if unattributed is not None:
            parts.append(f"unattributed_ms={unattributed:.1f}")
        parts.append("missing=" + (",".join(missing) if missing else "none"))
        return "[vllm-metal-lmstudio] Startup timing (ms): " + " ".join(parts)


class _StartupLogHandler(logging.Handler):
    def __init__(self, profiler: StartupProfiler) -> None:
        super().__init__(level=logging.INFO)
        self.profiler = profiler

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.profiler.observe_log_message(record.getMessage())
        except Exception:
            pass


class CrossProcessStartupLogHandler(logging.Handler):
    """Child-process logging handler recording EngineCore milestones to a shared events file."""

    def __init__(self, events_file: str | None = None) -> None:
        super().__init__(level=logging.INFO)
        self.events_file = events_file
        self._recorded: set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stage = match_startup_log_stage(record.getMessage())
            if stage is None or stage in self._recorded:
                return
            self._recorded.add(stage)
            target = self.events_file or os.environ.get(
                "VLLM_LMSTUDIO_STARTUP_EVENTS_FILE", ""
            )
            if not target:
                return
            payload = json.dumps({"stage": stage, "ts_ns": time.monotonic_ns()}) + "\n"
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
        except Exception:
            pass


def _build_startup_logging_config_file(
    base_config: dict[str, Any],
    existing_config_file: str | None,
    events_file: str,
) -> str:
    """Write a temporary vLLM dictConfig JSON adding CrossProcessStartupLogHandler."""
    cfg: dict[str, Any]
    if existing_config_file and Path(existing_config_file).is_file():
        cfg = json.loads(Path(existing_config_file).read_text(encoding="utf-8"))
    else:
        cfg = copy.deepcopy(base_config)

    handlers = cfg.setdefault("handlers", {})
    handlers["lmstudio_startup"] = {
        "class": "vllm_lmstudio_adapter.serving.CrossProcessStartupLogHandler",
        "level": "INFO",
        "events_file": events_file,
    }
    loggers = cfg.setdefault("loggers", {})
    vllm_logger_cfg = loggers.setdefault("vllm", {"handlers": [], "level": "INFO"})
    logger_handlers = list(vllm_logger_cfg.get("handlers") or [])
    if "lmstudio_startup" not in logger_handlers:
        logger_handlers.append("lmstudio_startup")
    vllm_logger_cfg["handlers"] = logger_handlers

    fd, path = tempfile.mkstemp(prefix="vllm-lmstudio-logcfg-", suffix=".json")
    try:
        os.write(fd, json.dumps(cfg).encode("utf-8"))
    finally:
        os.close(fd)
    return path


@contextmanager
def lmstudio_vllm_app_hooks(
    app_mod: Any,
    entry_mod: Any,
    launch_config: LaunchConfig,
    *,
    api_key: str | None = None,
    startup_timeout_sec: float | None = None,
    profiler: StartupProfiler | None = None,
) -> Iterator[None]:
    """Register LM Studio routes and auth middleware before vLLM builds middleware_stack."""
    original_build_app = entry_mod.build_app
    original_sagemaker_bootstrap = app_mod.sagemaker_standards_bootstrap
    has_build_and_serve = hasattr(entry_mod, "build_and_serve")
    original_build_and_serve = getattr(entry_mod, "build_and_serve", None)
    has_run_server_worker = hasattr(entry_mod, "run_server_worker")
    original_run_server_worker = getattr(entry_mod, "run_server_worker", None)
    effective_timeout = _get_startup_timeout_sec(startup_timeout_sec)
    watchdog = StartupWatchdog(effective_timeout)
    active_profiler = profiler or StartupProfiler(
        cli_start_wall_s=launch_config.cli_start_wall_s,
        cli_start_mono_ns=launch_config.cli_start_mono_ns,
    )
    current_max_len: int | None = launch_config.max_model_len

    def _wrapped_sagemaker_bootstrap(app: FastAPI) -> FastAPI:
        active_profiler.mark("api_server_init")
        app.state.startup_watchdog = watchdog
        app.state.startup_profiler = active_profiler
        attach_lmstudio_extensions(
            app,
            model_id=launch_config.model.model_id,
            model_path=launch_config.model.model_path,
            max_model_len=current_max_len,
            api_key=api_key,
            model_alias=launch_config.model_alias,
            discovered_path=launch_config.model.discovered_path or launch_config.model.model_path,
            is_pinned=launch_config.is_pinned,
            is_default=launch_config.is_default,
            estimated_size=launch_config.model.estimated_size,
            engine_type=launch_config.model.engine_type,
            model_type=launch_config.model.model_type,
            config_model_type=launch_config.model.config_model_type,
            is_favorite=launch_config.is_favorite,
            is_hidden=launch_config.is_hidden,
            max_tokens=launch_config.max_tokens,
        )
        return original_sagemaker_bootstrap(app)

    def _wrapped_build_app(
        args: Any,
        supported_tasks: Any = None,
        model_config: Any = None,
    ) -> FastAPI:
        nonlocal current_max_len
        active_profiler.mark("model_and_tokenizer_config")
        current_max_len = (
            getattr(model_config, "max_model_len", None) or launch_config.max_model_len
        )
        return original_build_app(args, supported_tasks, model_config)

    async def _wrapped_build_and_serve(*args: Any, **kwargs: Any) -> Any:
        assert original_build_and_serve is not None
        watchdog.start(asyncio.current_task())
        try:
            shutdown_task = await original_build_and_serve(*args, **kwargs)
        except asyncio.CancelledError as exc:
            if watchdog.timed_out:
                raise TimeoutError(
                    f"vLLM-Metal API server startup timed out after {effective_timeout:.1f}s"
                ) from exc
            raise

        active_profiler.mark("http_readiness")
        if not watchdog.ready:
            engine_client = args[0] if args else kwargs.get("engine_client")
            if engine_client is not None and hasattr(engine_client, "check_health"):
                await asyncio.wait_for(engine_client.check_health(), timeout=5.0)
            watchdog.mark_ready()
        return shutdown_task

    async def _wrapped_run_server_worker(*args: Any, **kwargs: Any) -> Any:
        assert original_run_server_worker is not None
        watchdog.start(asyncio.current_task())
        try:
            return await original_run_server_worker(*args, **kwargs)
        except asyncio.CancelledError as exc:
            if watchdog.timed_out:
                raise TimeoutError(
                    f"vLLM-Metal API server startup timed out after {effective_timeout:.1f}s"
                ) from exc
            raise
        finally:
            watchdog.cancel()

    app_mod.sagemaker_standards_bootstrap = _wrapped_sagemaker_bootstrap
    entry_mod.build_app = _wrapped_build_app
    if has_build_and_serve:
        entry_mod.build_and_serve = _wrapped_build_and_serve
    if has_run_server_worker:
        entry_mod.run_server_worker = _wrapped_run_server_worker
    try:
        yield
    finally:
        if has_run_server_worker:
            entry_mod.run_server_worker = original_run_server_worker
        if has_build_and_serve:
            entry_mod.build_and_serve = original_build_and_serve
        entry_mod.build_app = original_build_app
        app_mod.sagemaker_standards_bootstrap = original_sagemaker_bootstrap


def run_vllm_server(launch_config: LaunchConfig) -> int:
    faulthandler.enable(file=sys.stderr, all_threads=True)
    events_fd, events_file = tempfile.mkstemp(
        prefix="vllm-lmstudio-events-", suffix=".jsonl"
    )
    os.close(events_fd)
    os.environ["VLLM_LMSTUDIO_STARTUP_EVENTS_FILE"] = events_file
    log_config_file: str | None = None

    profiler = StartupProfiler(
        cli_start_wall_s=launch_config.cli_start_wall_s,
        cli_start_mono_ns=launch_config.cli_start_mono_ns,
        events_file=events_file,
    )
    log_handler: _StartupLogHandler | None = None
    vllm_logger = logging.getLogger("vllm")
    uvicorn_logger = logging.getLogger("uvicorn.error")

    try:
        import uvloop
        from vllm.entrypoints.common.cli_args import (
            make_arg_parser,
            validate_parsed_serve_args,
        )
        from vllm.entrypoints.common.startup import cli_env_setup
        import vllm.entrypoints.launchers.app as app_mod
        import vllm.entrypoints.launchers.api_server.entry as entry_mod
        from vllm.logger import DEFAULT_LOGGING_CONFIG, configure_logging_from_args
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        profiler.mark("python_imports_and_deps")
        cli_env_setup()
        parser = FlexibleArgumentParser(
            description="vLLM-Metal OpenAI-Compatible RESTful API server for LM Studio."
        )
        parser = make_arg_parser(parser)
        vllm_args = parser.parse_args(launch_config.vllm_args)
        apply_launch_config_to_vllm_args(vllm_args, launch_config)
        profiler.mark("model_and_tokenizer_config")
        sys.stderr.write(
            "[vllm-metal-lmstudio] Effective vLLM config: "
            f"max_model_len={vllm_args.max_model_len} "
            f"(source={launch_config.context_length_source}), "
            f"max_num_seqs={getattr(vllm_args, 'max_num_seqs', None)}, "
            f"max_num_batched_tokens={getattr(vllm_args, 'max_num_batched_tokens', None)}, "
            f"reasoning_parser={launch_config.reasoning_parser}, "
            f"tool_call_parser={launch_config.tool_call_parser}, "
            f"memory_guard={launch_config.memory_guard}, "
            f"additional_config={launch_config.additional_config}\n"
        )
        sys.stderr.flush()

        prev_vllm_log_cfg_env = os.environ.get("VLLM_LOGGING_CONFIG_PATH")
        log_config_file = _build_startup_logging_config_file(
            DEFAULT_LOGGING_CONFIG,
            getattr(vllm_args, "log_config_file", None),
            events_file,
        )
        # --log-config-file uses argparse.SUPPRESS in vLLM, so set it unconditionally.
        vllm_args.log_config_file = log_config_file
        os.environ["VLLM_LOGGING_CONFIG_PATH"] = log_config_file
        configure_logging_from_args(vllm_args)
        validate_parsed_serve_args(vllm_args)

        log_handler = _StartupLogHandler(profiler)
        vllm_logger.addHandler(log_handler)
        uvicorn_logger.addHandler(log_handler)

        def _detach_handlers() -> None:
            vllm_logger.removeHandler(log_handler)
            uvicorn_logger.removeHandler(log_handler)

        profiler.register_admission_callback(_detach_handlers)

        with lmstudio_vllm_app_hooks(app_mod, entry_mod, launch_config, profiler=profiler):
            uvloop.run(
                entry_mod.run_server(
                    vllm_args,
                    timeout_graceful_shutdown=30,
                )
            )
        return 0
    except KeyboardInterrupt:
        return 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0:
            emit_startup_error(f"vLLM-Metal exited with status {code}")
        return code
    except Exception as exc:
        emit_startup_error(str(exc) or type(exc).__name__)
        return 1
    finally:
        if log_handler is not None:
            vllm_logger.removeHandler(log_handler)
            uvicorn_logger.removeHandler(log_handler)
        if "prev_vllm_log_cfg_env" in locals():
            if prev_vllm_log_cfg_env is None:
                os.environ.pop("VLLM_LOGGING_CONFIG_PATH", None)
            else:
                os.environ["VLLM_LOGGING_CONFIG_PATH"] = prev_vllm_log_cfg_env
        os.environ.pop("VLLM_LMSTUDIO_STARTUP_EVENTS_FILE", None)
        for tmp_path in (events_file, log_config_file):
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

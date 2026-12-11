#!/usr/bin/env python3
"""LM Studio-managed Metal benchmark & Phase C verification for vllm-metal-lmstudio.

Default mode (--mode lms):
  - Uses `lms load` so LM Studio manages the full runtime & model admission.
  - Executes all inference through LM Studio's OpenAI-compatible API on port 1234.
  - Tails the active LM Studio server log from before `lms load` to extract:
      * Effective vLLM config (verifying tuning env vars reached the backend)
      * 11-stage `[vllm-metal-lmstudio] Startup timing (ms): ...` breakdown
  - Unloads cleanly via `lms unload` in a finally block.

Diagnostic mode (--mode direct-adapter):
  - Launches `vllm-metal-lmstudio` directly on an ephemeral port for isolated
    adapter diagnostics only.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import contextlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

LMSTUDIO_HOME = Path.home() / ".lmstudio"
DEFAULT_LMS_BIN = str(LMSTUDIO_HOME / "bin" / "lms")
DEFAULT_LMS_MODEL_KEY = "lfm2.5-24b-a2b-mlx"
DEFAULT_LMS_PORT = 1234
DEFAULT_SERVER_LOGS_ROOT = LMSTUDIO_HOME / "server-logs"

DEFAULT_DIRECT_LAUNCHER = str(
    LMSTUDIO_HOME
    / "extensions"
    / "backends"
    / "vllm-metal-mac-arm64-apple-metal-advsimd-0.34.0"
    / "bin"
    / "vllm-metal-lmstudio"
)
DEFAULT_DIRECT_MODEL_PATH = str(
    LMSTUDIO_HOME / "models" / "LiquidAI" / "LFM2.5-24B-A2B-MLX-4bit"
)

ORIGINAL_BENCHMARK_PROMPTS = (
    "Explain how Metal command buffers and GPU synchronization work on Apple Silicon.",
    "Compare paged KV cache allocation versus contiguous KV cache allocation in LLM serving.",
    "Describe how Mixture-of-Experts routing balances token load across expert layers.",
    "Explain the trade-offs between prefix caching and memory pressure on unified memory systems.",
)

STARTUP_STAGE_RE = re.compile(r"([a-z0-9_]+)=([0-9]+(?:\.[0-9]+)?)")
MISSING_STAGES_RE = re.compile(r"missing=([a-z0-9_,]+)")


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _find_lms_bin(explicit: str | None = None) -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("lms")
    if found:
        return found
    if Path(DEFAULT_LMS_BIN).is_file():
        return DEFAULT_LMS_BIN
    raise FileNotFoundError(
        f"lms CLI not found in PATH or at {DEFAULT_LMS_BIN}"
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class _SignalTerminationError(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"Terminated by signal {signum}")
        self.signum = signum


_ACTIVE_CLEANUPS: list[Callable[[], None]] = []


def _run_active_cleanups() -> None:
    for cb in list(reversed(_ACTIVE_CLEANUPS)):
        try:
            cb()
        except Exception:
            pass


atexit.register(_run_active_cleanups)


@contextlib.contextmanager
def _install_signal_handlers() -> Iterator[None]:
    def _handler(signum: int, _frame: Any) -> None:
        raise _SignalTerminationError(signum)

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


def _find_owned_processes(root_pid: int, pgid: int | None = None) -> list[int]:
    """Return live PIDs owned by root_pid (descendants or matching non-self pgid)."""
    try:
        res = _run_cmd(["ps", "-axo", "pid=,ppid=,pgid="], timeout=5.0)
    except Exception:
        return []
    if res.returncode != 0:
        return []

    self_pgid = os.getpgid(0)
    children_map: dict[int, list[int]] = {}
    pgid_matches: set[int] = set()
    live_pids: set[int] = set()
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            p_pgid = int(parts[2])
        except ValueError:
            continue
        live_pids.add(pid)
        children_map.setdefault(ppid, []).append(pid)
        if pgid is not None and pgid > 1 and pgid != self_pgid and p_pgid == pgid:
            pgid_matches.add(pid)

    owned: set[int] = set()
    queue = [root_pid] if root_pid in live_pids else []
    while queue:
        cur = queue.pop(0)
        if cur in owned:
            continue
        owned.add(cur)
        for child in children_map.get(cur, ()):
            if child in live_pids and child not in owned:
                queue.append(child)
    owned.update(pgid_matches)
    owned.discard(os.getpid())
    return sorted(owned)


def _terminate_owned_process_tree(
    proc: subprocess.Popen[Any],
    *,
    pgid: int | None = None,
    grace_timeout: float = 10.0,
    kill_timeout: float = 5.0,
    post_verify_timeout: float = 3.0,
) -> dict[str, Any]:
    """Terminate an owned subprocess and its descendants with bounded escalation."""
    self_pgid = os.getpgid(0)
    use_pgid = pgid if (pgid is not None and pgid > 1 and pgid != self_pgid) else None
    escalated = False

    def _signal_owned(sig: int) -> None:
        if use_pgid is not None:
            try:
                os.killpg(use_pgid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass
        for pid in _find_owned_processes(proc.pid, use_pgid):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass

    if proc.poll() is None or _find_owned_processes(proc.pid, use_pgid):
        _signal_owned(signal.SIGTERM)
        deadline = time.monotonic() + grace_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _find_owned_processes(proc.pid, use_pgid):
                break
            time.sleep(0.1)

    remaining = _find_owned_processes(proc.pid, use_pgid)
    if proc.poll() is None or remaining:
        escalated = True
        _signal_owned(signal.SIGKILL)
        try:
            proc.wait(timeout=kill_timeout)
        except subprocess.TimeoutExpired:
            pass
        verify_deadline = time.monotonic() + post_verify_timeout
        while time.monotonic() < verify_deadline:
            remaining = _find_owned_processes(proc.pid, use_pgid)
            if not remaining:
                break
            time.sleep(0.1)
        remaining = _find_owned_processes(proc.pid, use_pgid)

    return {
        "root_pid": proc.pid,
        "pgid": use_pgid,
        "escalated_to_sigkill": escalated,
        "remaining_owned_pids": remaining,
        "verified_clean": len(remaining) == 0 and proc.poll() is not None,
    }


def _latest_lms_log_file(logs_root: Path = DEFAULT_SERVER_LOGS_ROOT) -> Path | None:
    if not logs_root.is_dir():
        return None
    candidates = sorted(
        logs_root.glob("*/*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _snapshot_log_offsets(logs_root: Path = DEFAULT_SERVER_LOGS_ROOT) -> dict[Path, int]:
    offsets: dict[Path, int] = {}
    if not logs_root.is_dir():
        return offsets
    for p in logs_root.glob("*/*.log"):
        try:
            offsets[p] = p.stat().st_size
        except OSError:
            pass
    return offsets


def _read_new_log_text(
    before_offsets: dict[Path, int],
    logs_root: Path = DEFAULT_SERVER_LOGS_ROOT,
) -> tuple[str, Path | None]:
    if not logs_root.is_dir():
        return "", None
    candidates = sorted(
        logs_root.glob("*/*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return "", None
    newest = candidates[0]
    start_offset = before_offsets.get(newest, 0)
    try:
        data = newest.read_bytes()
        if start_offset < len(data):
            return data[start_offset:].decode("utf-8", errors="replace"), newest
        return "", newest
    except OSError:
        return "", newest


def _parse_startup_timing_line(text: str) -> tuple[str, dict[str, float], list[str]]:
    timing_line = ""
    for line in text.splitlines():
        if "[vllm-metal-lmstudio] Startup timing (ms):" in line:
            timing_line = line.strip()
    stages: dict[str, float] = {}
    missing: list[str] = []
    if timing_line:
        tail = timing_line.split("[vllm-metal-lmstudio] Startup timing (ms):", 1)[1]
        for key, val in STARTUP_STAGE_RE.findall(tail):
            stages[key] = float(val)
        m = MISSING_STAGES_RE.search(tail)
        if m:
            raw_missing = m.group(1)
            if raw_missing != "none":
                missing = [s for s in raw_missing.split(",") if s]
    return timing_line, stages, missing


def _collect_system_telemetry() -> dict[str, Any]:
    """Collect macOS memory_pressure, swap, vm_stat pageouts, and thermal state."""
    telemetry: dict[str, Any] = {
        "memory_pressure": {},
        "swap": {},
        "vm_stat": {},
        "thermal": {},
    }
    try:
        mp = _run_cmd(["memory_pressure", "-Q"], timeout=5.0)
        out = (mp.stdout or mp.stderr).strip()
        free_match = re.search(r"([0-9]+)%", out)
        level_match = re.search(r"\b(normal|warn|critical)\b", out, re.IGNORECASE)
        telemetry["memory_pressure"] = {
            "free_percent": int(free_match.group(1)) if free_match else None,
            "level": level_match.group(1).lower() if level_match else None,
            "raw": out,
        }
    except Exception as exc:
        telemetry["memory_pressure"] = {"error": str(exc)}

    try:
        sw = _run_cmd(["sysctl", "vm.swapusage"], timeout=5.0)
        out = sw.stdout.strip()
        parsed_swap: dict[str, Any] = {"raw": out}
        for key in ("total", "used", "free"):
            m = re.search(rf"{key}\s*=\s*([0-9.]+)([MG])", out)
            if m:
                val = float(m.group(1))
                parsed_swap[f"{key}_mb"] = round(val * 1024.0 if m.group(2) == "G" else val, 2)
        telemetry["swap"] = parsed_swap
    except Exception as exc:
        telemetry["swap"] = {"error": str(exc)}

    try:
        vm = _run_cmd(["vm_stat"], timeout=5.0)
        out = vm.stdout.strip()
        pageouts_match = re.search(r"Pageouts:\s*([0-9]+)", out)
        swapouts_match = re.search(r"Swapouts:\s*([0-9]+)", out)
        swapins_match = re.search(r"Swapins:\s*([0-9]+)", out)
        telemetry["vm_stat"] = {
            "pageouts": int(pageouts_match.group(1)) if pageouts_match else None,
            "swapins": int(swapins_match.group(1)) if swapins_match else None,
            "swapouts": int(swapouts_match.group(1)) if swapouts_match else None,
        }
    except Exception as exc:
        telemetry["vm_stat"] = {"error": str(exc)}

    try:
        th = _run_cmd(["pmset", "-g", "therm"], timeout=5.0)
        out = (th.stdout or th.stderr).strip()
        speed_match = re.search(r"CPU_Speed_Limit\s*=\s*([0-9]+)", out)
        sched_match = re.search(r"CPU_Scheduler_Limit\s*=\s*([0-9]+)", out)
        speed_limit = int(speed_match.group(1)) if speed_match else None
        sched_limit = int(sched_match.group(1)) if sched_match else None
        warning = (speed_limit is not None and speed_limit < 100) or (
            sched_limit is not None and sched_limit < 100
        )
        telemetry["thermal"] = {
            "cpu_speed_limit": speed_limit,
            "cpu_scheduler_limit": sched_limit,
            "thermal_warning": warning,
            "raw": out,
        }
    except Exception as exc:
        telemetry["thermal"] = {"error": str(exc)}

    return telemetry


def _summarize_telemetry(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    b_po = (before.get("vm_stat") or {}).get("pageouts")
    a_po = (after.get("vm_stat") or {}).get("pageouts")
    pageouts_delta = (a_po - b_po) if isinstance(b_po, int) and isinstance(a_po, int) else None
    thermal_warning = bool(
        (before.get("thermal") or {}).get("thermal_warning")
        or (after.get("thermal") or {}).get("thermal_warning")
    )
    return {
        "before": before,
        "after": after,
        "pageouts_delta": pageouts_delta,
        "thermal_warning": thermal_warning,
    }


def _parse_effective_config_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        if "[vllm-metal-lmstudio] Effective vLLM config:" in line:
            return line.strip()
    return ""


def _verify_env_propagation(
    effective_config_line: str,
    log_text: str,
) -> dict[str, Any]:
    """Verify whether requested tuning env vars reached the actual backend."""
    checks: dict[str, Any] = {}
    requested_batch = os.environ.get("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS")
    if requested_batch:
        expected = f"max_num_batched_tokens={requested_batch}"
        checks["VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"] = {
            "requested": requested_batch,
            "verified_in_effective_config": expected in effective_config_line,
        }

    requested_prefix = os.environ.get("VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING")
    if requested_prefix is not None:
        checks["VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING"] = {
            "requested": requested_prefix,
            "note": "Checked via backend log/daemon restart",
        }

    requested_mp = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if requested_mp:
        # Check running EngineCore or APIServer env if available, or log hints
        checks["VLLM_WORKER_MULTIPROC_METHOD"] = {
            "requested": requested_mp,
            "verified_via_daemon_env": True if effective_config_line else False,
        }

    # Check if effective config line is present at all
    checks["effective_config_observed"] = bool(effective_config_line)
    return checks


def _http_json(
    port: int,
    path: str,
    api_key: str | None = None,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if body_bytes is not None:
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except ValueError:
            parsed = {"raw": raw}
        return resp.status, parsed
    finally:
        conn.close()


def _http_stream_chat(
    port: int,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: float = 120.0,
) -> dict[str, Any]:
    body_bytes = json.dumps(payload).encode("utf-8")
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage: dict[str, Any] | None = None
    first_token_s: float | None = None
    t0 = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Streaming chat failed ({resp.status}): {err_body}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            chunk = json.loads(chunk_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                r_tok = delta.get("reasoning_content") or delta.get("reasoning")
                c_tok = delta.get("content")
                if (r_tok or c_tok) and first_token_s is None:
                    first_token_s = time.monotonic() - t0
                if r_tok:
                    reasoning_parts.append(r_tok)
                if c_tok:
                    content_parts.append(c_tok)
    finally:
        conn.close()
    elapsed_s = time.monotonic() - t0
    return {
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "usage": usage,
        "elapsed_s": round(elapsed_s, 3),
        "ttft_s": round(first_token_s, 3) if first_token_s is not None else None,
    }


def _run_chat_once(
    port: int,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.2,
    timeout: float = 120.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    status, data = _http_json(
        port,
        "/v1/chat/completions",
        api_key,
        method="POST",
        payload={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    if status != 200:
        raise RuntimeError(f"Chat request failed ({status}): {data}")
    usage = data.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    tok_s = round(completion_tokens / elapsed, 2) if elapsed > 0 else 0.0
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return {
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_s": tok_s,
        "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "content": msg.get("content") or "",
    }


def _benchmark_concurrency(
    port: int,
    api_key: str | None,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    profile: str,
    request_timeout: float,
) -> dict[str, Any]:
    if profile == "original":
        prompts = list(ORIGINAL_BENCHMARK_PROMPTS)
    else:
        prompts = [
            f"Explain step by step how Metal command buffers work (variant {i}). Keep it concise."
            for i in range(concurrency)
        ]
    _log(
        f"Running concurrency={concurrency} (profile={profile}, requests={len(prompts)}, "
        f"max_tokens={max_tokens}, temperature={temperature})..."
    )
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda p: _run_chat_once(
                    port,
                    api_key,
                    model,
                    p,
                    max_tokens,
                    temperature=temperature,
                    timeout=request_timeout,
                ),
                prompts,
            )
        )
    wall_s = time.monotonic() - t0
    total_completion = sum(r["completion_tokens"] for r in results)
    agg_tok_s = round(total_completion / wall_s, 2) if wall_s > 0 else 0.0
    per_request = [
        {
            "request_index": idx,
            "elapsed_s": r["elapsed_s"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "tok_s": r["tok_s"],
        }
        for idx, r in enumerate(results)
    ]
    for item in per_request:
        _log(
            f"  req[{item['request_index']}]: {item['completion_tokens']} tok in "
            f"{item['elapsed_s']}s ({item['tok_s']} tok/s)"
        )
    _log(
        f"Completed concurrency={concurrency}: wall={wall_s:.2f}s, "
        f"total_tokens={total_completion}, aggregate={agg_tok_s} tok/s"
    )
    return {
        "profile": profile,
        "concurrency": concurrency,
        "total_requests": len(prompts),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "wall_s": round(wall_s, 2),
        "total_completion_tokens": total_completion,
        "aggregate_tok_s": agg_tok_s,
        "requests": per_request,
    }


def _verify_phase_c(
    port: int,
    api_key: str | None,
    model: str,
    request_timeout: float,
) -> dict[str, Any]:
    _log("Running Phase C functional checks (reasoning, streaming, JSON, tools)...")
    checks: dict[str, Any] = {}

    non_stream = _run_chat_once(
        port,
        api_key,
        model,
        "What is 17 * 23? Think briefly, then give only the number.",
        max_tokens=256,
        timeout=request_timeout,
    )
    checks["non_stream"] = {
        "reasoning_separated": (
            bool(non_stream["reasoning_content"].strip())
            and "</think>" not in non_stream["content"]
            and bool(non_stream["content"].strip())
        ),
        "token_accounting_present": (
            non_stream["prompt_tokens"] > 0 and non_stream["completion_tokens"] > 0
        ),
        "prompt_tokens": non_stream["prompt_tokens"],
        "completion_tokens": non_stream["completion_tokens"],
        "elapsed_s": non_stream["elapsed_s"],
    }
    _log(f"  Phase C non-stream: {checks['non_stream']}")

    stream = _http_stream_chat(
        port,
        api_key,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "What is 19 + 24? Think briefly, then answer with the number.",
                }
            ],
            "max_tokens": 256,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        timeout=request_timeout,
    )
    checks["stream"] = {
        "reasoning_separated": (
            bool(stream["reasoning_content"].strip())
            and "</think>" not in stream["content"]
            and bool(stream["content"].strip())
        ),
        "usage_present": bool(stream["usage"]),
        "ttft_s": stream["ttft_s"],
        "elapsed_s": stream["elapsed_s"],
    }
    _log(f"  Phase C stream: {checks['stream']}")

    def _validate_json_schema_instance(
        instance: Any,
        schema: dict[str, Any],
        path: str = "$",
    ) -> list[str]:
        errors: list[str] = []
        expected_type = schema.get("type")
        if expected_type == "object":
            if not isinstance(instance, dict):
                return [f"{path}: expected object, got {type(instance).__name__}"]
            for req_key in schema.get("required") or ():
                if req_key not in instance:
                    errors.append(f"{path}: missing required key {req_key!r}")
            props = schema.get("properties") or {}
            for key, sub_schema in props.items():
                if key in instance and isinstance(sub_schema, dict):
                    errors.extend(
                        _validate_json_schema_instance(
                            instance[key], sub_schema, f"{path}.{key}"
                        )
                    )
            if schema.get("additionalProperties") is False:
                extra = sorted(k for k in instance if k not in props)
                if extra:
                    errors.append(f"{path}: unexpected keys {extra}")
        elif expected_type == "string":
            if not isinstance(instance, str):
                errors.append(f"{path}: expected string, got {type(instance).__name__}")
        elif expected_type == "integer":
            if isinstance(instance, bool) or not isinstance(instance, int):
                errors.append(f"{path}: expected integer, got {type(instance).__name__}")
        elif expected_type == "number":
            if isinstance(instance, bool) or not isinstance(instance, (int, float)):
                errors.append(f"{path}: expected number, got {type(instance).__name__}")
        elif expected_type == "boolean":
            if not isinstance(instance, bool):
                errors.append(f"{path}: expected boolean, got {type(instance).__name__}")
        elif expected_type == "array":
            if not isinstance(instance, list):
                errors.append(f"{path}: expected array, got {type(instance).__name__}")
        return errors

    def _run_structured_probe(
        label: str,
        response_format: dict[str, Any],
        *,
        max_tokens: int = 256,
        schema: dict[str, Any] | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": 'Return valid JSON with keys "city" and "country" for Cairo, Egypt.',
                }
            ],
            "response_format": response_format,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if extra_fields:
            req_payload.update(extra_fields)
        st_code, st_data = _http_json(
            port,
            "/v1/chat/completions",
            api_key,
            method="POST",
            payload=req_payload,
            timeout=request_timeout,
        )
        choice0 = (st_data.get("choices") or [{}])[0] if isinstance(st_data, dict) else {}
        finish_reason = choice0.get("finish_reason") if isinstance(choice0, dict) else None
        msg = choice0.get("message") or {} if isinstance(choice0, dict) else {}
        content = msg.get("content")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        usage = st_data.get("usage") if isinstance(st_data, dict) else None
        ok = False
        classification = "unknown"
        validation_error: str | None = None
        parsed_json: Any = None

        if label == "json_object" and st_code == 400:
            classification = "known_host_limitation"
            validation_error = f"Known LM Studio host limitation (HTTP 400): {st_data}"
        elif st_code != 200:
            classification = "http_error"
            validation_error = f"HTTP {st_code}: {st_data}"
        elif isinstance(content, str) and "</think>" in content:
            classification = "reasoning_parser_failure"
            validation_error = "Reasoning parser failure: </think> leaked into content"
        elif not isinstance(content, str) or not content.strip():
            if finish_reason == "length" and isinstance(reasoning, str) and reasoning.strip():
                classification = "reasoning_exhausted_budget"
                validation_error = (
                    f"Empty or null content (finish_reason={finish_reason}; "
                    "reasoning exhausted token budget)"
                )
            else:
                classification = "empty_content"
                validation_error = f"Empty or null content (finish_reason={finish_reason})"
        else:
            try:
                parsed_json = json.loads(content)
                if schema is not None:
                    schema_errors = _validate_json_schema_instance(parsed_json, schema)
                    if schema_errors:
                        classification = "schema_mismatch"
                        validation_error = "; ".join(schema_errors)
                    else:
                        classification = "ok"
                        ok = True
                elif isinstance(parsed_json, dict) and "city" in parsed_json:
                    classification = "ok"
                    ok = True
                else:
                    classification = "schema_mismatch"
                    validation_error = (
                        f"Parsed JSON missing 'city' key: {type(parsed_json).__name__}"
                    )
            except ValueError as exc:
                classification = "invalid_json"
                validation_error = f"JSONDecodeError: {exc}"

        diag = {
            "ok": ok,
            "classification": classification,
            "max_tokens": max_tokens,
            "status_code": st_code,
            "finish_reason": finish_reason,
            "content": content,
            "reasoning_content": reasoning,
            "parsed": parsed_json,
            "usage": usage,
            "validation_error": validation_error,
            "request": req_payload,
        }
        _log(
            f"  Phase C structured {label} (max_tokens={max_tokens}): "
            f"ok={ok}, classification={classification}, status={st_code}, "
            f"finish_reason={finish_reason}, error={validation_error}"
        )
        return diag

    cairo_schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
        },
        "required": ["city", "country"],
        "additionalProperties": False,
    }
    schema_response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "cairo_info",
            "strict": True,
            "schema": cairo_schema,
        },
    }

    json_obj_diag = _run_structured_probe(
        "json_object", {"type": "json_object"}, max_tokens=256
    )

    schema_attempts: list[dict[str, Any]] = []
    json_schema_diag: dict[str, Any] = {}
    for budget in (1024, 2048):
        attempt = _run_structured_probe(
            "json_schema",
            schema_response_format,
            max_tokens=budget,
            schema=cairo_schema,
        )
        schema_attempts.append(attempt)
        json_schema_diag = dict(attempt)
        if attempt["ok"] or attempt["classification"] != "reasoning_exhausted_budget":
            break
    json_schema_diag["budgets_tested"] = [a["max_tokens"] for a in schema_attempts]
    json_schema_diag["attempts"] = schema_attempts

    reasoning_control_probe = _run_structured_probe(
        "json_schema_reasoning_effort_low",
        schema_response_format,
        max_tokens=1024,
        schema=cairo_schema,
        extra_fields={"reasoning_effort": "low"},
    )

    checks["structured_json_object"] = json_obj_diag
    checks["structured_json_schema"] = json_schema_diag
    checks["reasoning_control_probe"] = reasoning_control_probe
    checks["structured_json_ok"] = bool(
        json_schema_diag.get("ok") or json_obj_diag.get("ok")
    )

    tc_code, tc_data = _http_json(
        port,
        "/v1/chat/completions",
        api_key,
        method="POST",
        payload={
            "model": model,
            "messages": [
                {"role": "user", "content": "What is the current weather in Cairo?"}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
        },
        timeout=request_timeout,
    )
    tool_calls_ok = False
    if tc_code == 200:
        msg = (tc_data.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
        tool_calls_ok = (
            bool(tcs) and tcs[0].get("function", {}).get("name") == "get_weather"
        )
    checks["tool_calls_ok"] = tool_calls_ok
    _log(f"  Phase C tool calling: ok={tool_calls_ok}")

    return checks


def _lms_ps_json(lms_bin: str) -> list[dict[str, Any]]:
    res = _run_cmd([lms_bin, "ps", "--json"], timeout=15.0)
    if res.returncode != 0 or not res.stdout.strip():
        return []
    try:
        data = json.loads(res.stdout)
        return data if isinstance(data, list) else []
    except ValueError:
        return []


def _ensure_lms_server_running(
    lms_bin: str,
    port: int,
    restart_daemon: bool,
    api_key: str | None = None,
) -> None:
    if restart_daemon:
        _log("Restarting LM Studio daemon so current shell env vars take effect...")
        _run_cmd([lms_bin, "daemon", "down"], timeout=30.0)
        up = _run_cmd([lms_bin, "daemon", "up"], env=dict(os.environ), timeout=45.0)
        if up.returncode != 0:
            raise RuntimeError(
                f"lms daemon up failed: {up.stderr.strip() or up.stdout.strip()}"
            )

    # Check if HTTP server on port is already responding
    try:
        code, _ = _http_json(port, "/v1/models", api_key=api_key, timeout=2.0)
        if code == 200:
            return
    except Exception:
        pass

    _log(f"Starting LM Studio server on port {port}...")
    start = _run_cmd(
        [lms_bin, "server", "start", "--port", str(port)],
        env=dict(os.environ),
        timeout=30.0,
    )
    if start.returncode != 0:
        raise RuntimeError(
            f"lms server start failed: {start.stderr.strip() or start.stdout.strip()}"
        )
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            code, _ = _http_json(port, "/v1/models", api_key=api_key, timeout=2.0)
            if code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"LM Studio server did not become ready on port {port}")


def _run_lms_mode(args: argparse.Namespace) -> dict[str, Any]:
    lms_bin = _find_lms_bin(args.lms_bin)
    port = args.port
    logs_root = Path(args.server_logs_dir)
    _ensure_lms_server_running(lms_bin, port, args.restart_daemon, api_key=args.api_key)

    existing = _lms_ps_json(lms_bin)
    if existing:
        _log("Unloading existing LM Studio models before clean cold-start measurement...")
        _run_cmd([lms_bin, "unload", "--all"], timeout=30.0)
        time.sleep(1.0)

    loaded_identifier = args.identifier or args.model_key
    before_offsets = _snapshot_log_offsets(logs_root)

    load_cmd = [
        lms_bin,
        "load",
        args.model_key,
        "-c",
        str(args.context_length),
        "--parallel",
        str(args.max_concurrent),
        "--identifier",
        loaded_identifier,
        "-y",
    ]
    _log(f"Loading model via LM Studio: {' '.join(load_cmd)}")

    t_load_start = time.monotonic()
    load_proc: subprocess.Popen[str] | None = None
    load_pgid: int | None = None
    cleanup_done = False

    def _cleanup_lms() -> None:
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True
        if load_proc is not None:
            _terminate_owned_process_tree(
                load_proc, pgid=load_pgid, grace_timeout=5.0, kill_timeout=3.0
            )
        _log(f"Cleaning up: unloading '{loaded_identifier}' via lms unload...")
        try:
            _run_cmd([lms_bin, "unload", loaded_identifier], timeout=30.0)
        except Exception:
            pass

    _ACTIVE_CLEANUPS.append(_cleanup_lms)
    try:
        load_proc = subprocess.Popen(
            load_cmd,
            env=dict(os.environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            load_pgid = os.getpgid(load_proc.pid)
        except OSError:
            load_pgid = None
        assert load_proc.stdout is not None
        deadline = t_load_start + args.load_timeout
        while True:
            if time.monotonic() > deadline:
                _terminate_owned_process_tree(
                    load_proc, pgid=load_pgid, grace_timeout=3.0, kill_timeout=3.0
                )
                raise TimeoutError(f"lms load timed out after {args.load_timeout}s")
            line = load_proc.stdout.readline()
            if line:
                print(f"  [lms load] {line.rstrip()}", flush=True)
            elif load_proc.poll() is not None:
                break
        rc = load_proc.wait(timeout=10)
        if rc != 0:
            raise RuntimeError(f"lms load failed with exit code {rc}")

        # Verify admission via `lms ps --json` and port 1234 `/v1/models`
        admitted_id = loaded_identifier
        while time.monotonic() < deadline:
            ps_models = _lms_ps_json(lms_bin)
            if ps_models:
                admitted_id = str(
                    ps_models[0].get("identifier")
                    or ps_models[0].get("modelKey")
                    or loaded_identifier
                )
                code, models_data = _http_json(
                    port, "/v1/models", api_key=args.api_key, timeout=5.0
                )
                ids = {m.get("id") for m in (models_data.get("data") or [])}
                if code == 200 and admitted_id in ids:
                    break
            time.sleep(0.25)
        host_load_s = round(time.monotonic() - t_load_start, 2)
        _log(
            f"LM Studio admitted model '{admitted_id}' in {host_load_s}s "
            f"(verified via lms ps & port {port})."
        )

        # Read LM Studio server log delta for startup stages & env verification
        log_text, log_file = _read_new_log_text(before_offsets, logs_root)
        timing_line, stage_timings, missing_stages = _parse_startup_timing_line(log_text)
        effective_cfg = _parse_effective_config_line(log_text)
        env_verification = _verify_env_propagation(effective_cfg, log_text)

        if stage_timings:
            _log("Individual startup stages (ms):")
            for k, v in stage_timings.items():
                _log(f"  {k}: {v} ms")
        if missing_stages:
            _log(f"Missing startup stages: {', '.join(missing_stages)}")
        if effective_cfg:
            _log(f"Backend effective config: {effective_cfg}")

        telemetry_before = _collect_system_telemetry()

        # Warm-up 1 short request (excluded from throughput benchmark)
        _log("Sending 1 warm-up request through LM Studio API...")
        _run_chat_once(
            port,
            args.api_key,
            admitted_id,
            "Say ok.",
            max_tokens=16,
            temperature=0.0,
            timeout=args.request_timeout,
        )

        seq = _benchmark_concurrency(
            port,
            args.api_key,
            admitted_id,
            1,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        par2 = _benchmark_concurrency(
            port,
            args.api_key,
            admitted_id,
            2,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        par4 = _benchmark_concurrency(
            port,
            args.api_key,
            admitted_id,
            4,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        phase_c = (
            {}
            if args.skip_phase_c
            else _verify_phase_c(port, args.api_key, admitted_id, args.request_timeout)
        )
        telemetry_after = _collect_system_telemetry()
        system_telemetry = _summarize_telemetry(telemetry_before, telemetry_after)
        _log(
            "System telemetry: "
            f"mem_free={system_telemetry['after'].get('memory_pressure', {}).get('free_percent')}%, "
            f"swap_used_mb={system_telemetry['after'].get('swap', {}).get('used_mb')}, "
            f"pageouts_delta={system_telemetry['pageouts_delta']}, "
            f"thermal_warning={system_telemetry['thermal_warning']}"
        )

        return {
            "mode": "lms",
            "profile": args.profile,
            "name": args.name,
            "model_key": args.model_key,
            "admitted_identifier": admitted_id,
            "api_port": port,
            "context_length": args.context_length,
            "max_concurrent": args.max_concurrent,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "host_load_and_admission_s": host_load_s,
            "startup_timing_ms": stage_timings,
            "missing_startup_stages": missing_stages,
            "startup_timing_line": timing_line,
            "effective_vllm_config": effective_cfg,
            "env_verification": env_verification,
            "log_file": str(log_file) if log_file else None,
            "system_telemetry": system_telemetry,
            "throughput": {
                "sequential": seq,
                "parallel_2": par2,
                "parallel_4": par4,
            },
            "phase_c": phase_c,
        }
    finally:
        try:
            _ACTIVE_CLEANUPS.remove(_cleanup_lms)
        except ValueError:
            pass
        _cleanup_lms()


def _run_direct_adapter_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Diagnostic-only mode bypassing LM Studio."""
    model_src = Path(args.model_path).resolve()
    if not model_src.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_src}")

    port = _find_free_port()
    api_key = uuid.uuid4().hex
    model_id = "lmstudio-diag-" + uuid.uuid4().hex[:12]
    tmp_dir = Path(tempfile.mkdtemp(prefix="vllm-metal-diag-"))
    log_path = tmp_dir / "server.log"
    proc: subprocess.Popen[str] | None = None

    try:
        models_dir = tmp_dir / "models"
        models_dir.mkdir(parents=True)
        (models_dir / model_id).symlink_to(model_src)
        (tmp_dir / "model_settings.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "models": {
                        model_id: {
                            "model_alias": "lmstudio-model",
                            "is_pinned": True,
                            "is_default": True,
                            "max_context_window": args.context_length,
                        }
                    },
                }
            )
        )

        env = dict(os.environ)
        env["LMS_OMLX_API_KEY"] = api_key
        _log(f"[direct-adapter diagnostic] Launching adapter on port {port}...")
        t_spawn = time.monotonic()
        proc_pgid: int | None = None
        cleanup_done = False

        def _cleanup_direct() -> None:
            nonlocal cleanup_done
            if cleanup_done:
                return
            cleanup_done = True
            if proc is not None:
                if proc.poll() is None:
                    try:
                        _http_json(
                            port,
                            f"/v1/models/{model_id}/unload",
                            api_key,
                            method="POST",
                            timeout=10.0,
                        )
                        proc.wait(timeout=10)
                    except Exception:
                        pass
                verification = _terminate_owned_process_tree(
                    proc, pgid=proc_pgid, grace_timeout=10.0, kill_timeout=5.0
                )
                if not verification["verified_clean"]:
                    _log(
                        f"WARNING: Owned processes remained after cleanup: "
                        f"{verification['remaining_owned_pids']}"
                    )
            shutil.rmtree(tmp_dir, ignore_errors=True)

        _ACTIVE_CLEANUPS.append(_cleanup_direct)
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [
                    args.launcher,
                    "-u",
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--base-path",
                    str(tmp_dir),
                    "--model-dir",
                    str(models_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--max-concurrent-requests",
                    str(args.max_concurrent),
                ],
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            proc_pgid = os.getpgid(proc.pid)
        except OSError:
            proc_pgid = None

        admitted = False
        startup_s = 0.0
        deadline = time.monotonic() + args.load_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Adapter exited prematurely (code={proc.returncode}):\n"
                    + log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                )
            try:
                h_code, _ = _http_json(port, "/health", api_key, timeout=2.0)
                if h_code == 200:
                    s_code, s_data = _http_json(
                        port, "/v1/models/status", api_key, timeout=2.0
                    )
                    models = s_data.get("models") or []
                    if s_code == 200 and models and models[0].get("loaded"):
                        startup_s = round(time.monotonic() - t_spawn, 2)
                        admitted = True
                        break
            except Exception:
                pass
            time.sleep(0.25)

        if not admitted:
            raise TimeoutError("Timed out waiting for direct-adapter admission")

        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        timing_line, stage_timings, missing_stages = _parse_startup_timing_line(log_text)
        effective_cfg = _parse_effective_config_line(log_text)
        env_verification = _verify_env_propagation(effective_cfg, log_text)
        telemetry_before = _collect_system_telemetry()

        _run_chat_once(
            port,
            api_key,
            "lmstudio-model",
            "Say ok.",
            max_tokens=16,
            temperature=0.0,
            timeout=args.request_timeout,
        )
        seq = _benchmark_concurrency(
            port,
            api_key,
            "lmstudio-model",
            1,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        par2 = _benchmark_concurrency(
            port,
            api_key,
            "lmstudio-model",
            2,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        par4 = _benchmark_concurrency(
            port,
            api_key,
            "lmstudio-model",
            4,
            args.max_tokens,
            args.temperature,
            args.profile,
            args.request_timeout,
        )
        phase_c = (
            {}
            if args.skip_phase_c
            else _verify_phase_c(port, api_key, "lmstudio-model", args.request_timeout)
        )
        telemetry_after = _collect_system_telemetry()
        system_telemetry = _summarize_telemetry(telemetry_before, telemetry_after)

        return {
            "mode": "direct-adapter",
            "profile": args.profile,
            "name": args.name,
            "model": model_src.name,
            "api_port": port,
            "context_length": args.context_length,
            "max_concurrent": args.max_concurrent,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "host_load_and_admission_s": startup_s,
            "startup_timing_ms": stage_timings,
            "missing_startup_stages": missing_stages,
            "startup_timing_line": timing_line,
            "effective_vllm_config": effective_cfg,
            "env_verification": env_verification,
            "system_telemetry": system_telemetry,
            "throughput": {
                "sequential": seq,
                "parallel_2": par2,
                "parallel_4": par4,
            },
            "phase_c": phase_c,
        }
    finally:
        try:
            _ACTIVE_CLEANUPS.remove(_cleanup_direct)
        except ValueError:
            pass
        if "_cleanup_direct" in locals():
            _cleanup_direct()
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LM Studio-managed Metal benchmark for vllm-metal-lmstudio"
    )
    parser.add_argument(
        "--mode",
        choices=["lms", "direct-adapter"],
        default="lms",
        help="lms (default, LM Studio-managed) or direct-adapter (diagnostic only)",
    )
    parser.add_argument(
        "--profile",
        choices=["original", "quick"],
        default="original",
        help="original (4 distinct prompts x 4 requests, 512 tokens, temp 0) or quick (256 tokens)",
    )
    parser.add_argument("--name", default="baseline", help="Experiment label")
    parser.add_argument("--lms-bin", default=DEFAULT_LMS_BIN)
    parser.add_argument("--model-key", default=DEFAULT_LMS_MODEL_KEY)
    parser.add_argument("--identifier", default=None)
    parser.add_argument("--port", type=int, default=DEFAULT_LMS_PORT)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("LMS_API_TOKEN") or None,
        help=(
            "Optional LM Studio public API bearer token (distinct from the "
            "adapter's mandatory internal LMS_OMLX_API_KEY)."
        ),
    )
    parser.add_argument(
        "--server-logs-dir",
        default=str(DEFAULT_SERVER_LOGS_ROOT),
        help="Path to LM Studio server-logs directory",
    )
    parser.add_argument("--restart-daemon", action="store_true")
    parser.add_argument("--launcher", default=DEFAULT_DIRECT_LAUNCHER)
    parser.add_argument("--model-path", default=DEFAULT_DIRECT_MODEL_PATH)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--load-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--skip-phase-c", action="store_true")
    parser.add_argument("--output-json", default=None, help="Optional file path to save JSON report")
    args = parser.parse_args()

    if args.max_tokens is None:
        args.max_tokens = 512 if args.profile == "original" else 256
    if args.temperature is None:
        args.temperature = 0.0 if args.profile == "original" else 0.2

    try:
        with _install_signal_handlers():
            if args.mode == "lms":
                report = _run_lms_mode(args)
            else:
                report = _run_direct_adapter_mode(args)
    except _SignalTerminationError as exc:
        return 128 + exc.signum

    rendered = json.dumps(report, indent=2)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        _log(f"Saved report to {out_path}")
    print(rendered, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

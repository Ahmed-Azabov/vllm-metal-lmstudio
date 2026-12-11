from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BENCH_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_live.py"
)


class _MockLmsApiHandler(BaseHTTPRequestHandler):
    expected_api_key: str | None = None
    model_id: str = "lfm2.5-24b-a2b-mlx"
    fail_chat: bool = False

    def log_message(self, format: str, *args: object) -> None:
        return

    def _authorized(self) -> bool:
        if not self.expected_api_key:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {self.expected_api_key}"

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": self.model_id, "object": "model"}],
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "Not found"})
            return
        if self.fail_chat:
            self._send_json(500, {"error": "Simulated inference failure"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "Let me calculate 19 + 24."}}]},
                {"choices": [{"delta": {"content": "43"}}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
                },
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if req.get("tools"):
            self._send_json(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "Cairo"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
                },
            )
            return

        rf_type = (req.get("response_format") or {}).get("type")
        if rf_type in ("json_object", "json_schema"):
            if rf_type == "json_object" and getattr(self, "fail_json_object", False):
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "Still thinking without closing tag...",
                                    "content": None,
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 256, "total_tokens": 276},
                    },
                )
                return
            self._send_json(
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"city": "Cairo", "country": "Egypt"}',
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
            return

        self._send_json(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "17 * 23 = 391.",
                            "content": "391",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 16, "completion_tokens": 24, "total_tokens": 40},
            },
        )


def _write_mock_lms(
    path: Path,
    *,
    calls_log: Path,
    server_log_file: Path,
) -> None:
    script = f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

calls_log = Path({str(calls_log)!r})
server_log = Path({str(server_log_file)!r})
args = sys.argv[1:]
with calls_log.open("a", encoding="utf-8") as f:
    f.write(json.dumps({{
        "args": args,
        "batched": os.environ.get("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"),
    }}) + "\\n")

cmd = args[0] if args else ""
if cmd == "ps":
    print(json.dumps([{{"identifier": "lfm2.5-24b-a2b-mlx", "modelKey": "lfm2.5-24b-a2b-mlx"}}]))
elif cmd == "load":
    batched = os.environ.get("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS", "2048")
    with server_log.open("a", encoding="utf-8") as lf:
        lf.write(
            f"[vllm-metal-lmstudio] Effective vLLM config: max_model_len=8192 (source=base_path:model_settings.json), "
            f"max_num_seqs=4, max_num_batched_tokens={{batched}}, reasoning_parser=deepseek_r1, tool_call_parser=lfm2\\n"
        )
        lf.write(
            "[vllm-metal-lmstudio] Startup timing (ms): total=1250.0 launcher_execution=40.0 "
            "python_imports_and_deps=200.0 model_and_tokenizer_config=30.0 "
            "engine_core_creation=150.0 metal_worker_init=120.0 model_weights_loading=350.0 "
            "kv_cache_profiling=110.0 compilation_and_warmup=90.0 api_server_init=80.0 "
            "http_readiness=60.0 lm_studio_admission=20.0\\n"
        )
    print("Model loaded successfully.")
elif cmd in ("daemon", "server", "unload"):
    print("ok")
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class BenchmarkHarnessExecutableTests(unittest.TestCase):
    def test_lms_mode_full_flow_with_optional_api_key_and_11_stages(self) -> None:
        class Handler(_MockLmsApiHandler):
            expected_api_key = "public-lms-token-123"
            fail_chat = False

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                logs_dir = root / "server-logs" / "2026-12"
                logs_dir.mkdir(parents=True)
                log_file = logs_dir / "2026-12-11.1.log"
                log_file.write_text("initial log\n", encoding="utf-8")

                calls_log = root / "lms_calls.jsonl"
                mock_lms = root / "lms"
                _write_mock_lms(mock_lms, calls_log=calls_log, server_log_file=log_file)
                out_json = root / "report.json"

                env = dict(os.environ)
                env["VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"] = "4096"

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(BENCH_SCRIPT),
                        "--mode",
                        "lms",
                        "--name",
                        "test_lms_baseline",
                        "--lms-bin",
                        str(mock_lms),
                        "--port",
                        str(port),
                        "--api-key",
                        "public-lms-token-123",
                        "--server-logs-dir",
                        str(root / "server-logs"),
                        "--restart-daemon",
                        "--max-tokens",
                        "32",
                        "--output-json",
                        str(out_json),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + "\n" + proc.stdout)
                report = json.loads(out_json.read_text(encoding="utf-8"))

                self.assertEqual(report["mode"], "lms")
                self.assertEqual(report["api_port"], port)
                self.assertEqual(report["admitted_identifier"], "lfm2.5-24b-a2b-mlx")
                self.assertEqual(len(report["startup_timing_ms"]), 12)  # total + 11 stages
                self.assertGreater(report["startup_timing_ms"]["lm_studio_admission"], 0.0)
                self.assertTrue(
                    report["env_verification"]["VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"][
                        "verified_in_effective_config"
                    ]
                )

                # Throughput & Phase C recorded separately
                self.assertIn("sequential", report["throughput"])
                self.assertIn("parallel_2", report["throughput"])
                self.assertIn("parallel_4", report["throughput"])
                self.assertTrue(report["phase_c"]["non_stream"]["reasoning_separated"])
                self.assertTrue(report["phase_c"]["non_stream"]["token_accounting_present"])
                self.assertTrue(report["phase_c"]["stream"]["reasoning_separated"])
                self.assertTrue(report["phase_c"]["stream"]["usage_present"])
                self.assertTrue(report["phase_c"]["structured_json_ok"])
                self.assertTrue(report["phase_c"]["tool_calls_ok"])

                # Verify unload cleanup ran
                recorded = [
                    json.loads(line)["args"]
                    for line in calls_log.read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(any(c[0] == "unload" for c in recorded))
        finally:
            server.shutdown()
            server.server_close()

    def test_lms_mode_unloads_on_inference_failure(self) -> None:
        class FailingHandler(_MockLmsApiHandler):
            expected_api_key = None
            fail_chat = True

        server = ThreadingHTTPServer(("127.0.0.1", 0), FailingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                logs_dir = root / "server-logs" / "2026-12"
                logs_dir.mkdir(parents=True)
                log_file = logs_dir / "2026-12-11.1.log"
                log_file.write_text("", encoding="utf-8")

                calls_log = root / "lms_calls.jsonl"
                mock_lms = root / "lms"
                _write_mock_lms(mock_lms, calls_log=calls_log, server_log_file=log_file)

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(BENCH_SCRIPT),
                        "--mode",
                        "lms",
                        "--lms-bin",
                        str(mock_lms),
                        "--port",
                        str(port),
                        "--server-logs-dir",
                        str(root / "server-logs"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(proc.returncode, 0)
                recorded = [
                    json.loads(line)["args"]
                    for line in calls_log.read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(
                    any(c[0] == "unload" for c in recorded),
                    "Cleanup unload must run even when inference fails",
                )
        finally:
            server.shutdown()
            server.server_close()


    def test_lms_mode_original_profile_telemetry_and_p1_diagnostics(self) -> None:
        captured_requests: list[dict] = []

        class DiagnosticHandler(_MockLmsApiHandler):
            expected_api_key = None
            fail_chat = False
            fail_json_object = True

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                captured_requests.append(req)
                # Re-wrap rfile for parent handler
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        server = ThreadingHTTPServer(("127.0.0.1", 0), DiagnosticHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                logs_dir = root / "server-logs" / "2026-12"
                logs_dir.mkdir(parents=True)
                log_file = logs_dir / "2026-12-11.1.log"
                log_file.write_text("initial log\n", encoding="utf-8")

                calls_log = root / "lms_calls.jsonl"
                mock_lms = root / "lms"
                _write_mock_lms(mock_lms, calls_log=calls_log, server_log_file=log_file)
                out_json = root / "report_original.json"

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(BENCH_SCRIPT),
                        "--mode",
                        "lms",
                        "--profile",
                        "original",
                        "--name",
                        "test_original",
                        "--lms-bin",
                        str(mock_lms),
                        "--port",
                        str(port),
                        "--server-logs-dir",
                        str(root / "server-logs"),
                        "--output-json",
                        str(out_json),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + "\n" + proc.stdout)
                report = json.loads(out_json.read_text(encoding="utf-8"))

                self.assertEqual(report["profile"], "original")
                self.assertEqual(report["max_tokens"], 512)
                self.assertEqual(report["temperature"], 0.0)
                self.assertEqual(report["missing_startup_stages"], [])

                # Verify original profile runs 4 requests for each concurrency (1, 2, 4)
                for key in ("sequential", "parallel_2", "parallel_4"):
                    block = report["throughput"][key]
                    self.assertEqual(block["total_requests"], 4)
                    self.assertEqual(len(block["requests"]), 4)
                    self.assertEqual(block["max_tokens"], 512)
                    self.assertEqual(block["temperature"], 0.0)

                # Verify 4 distinct prompts were sent
                bench_prompts = {
                    r["messages"][0]["content"]
                    for r in captured_requests
                    if r.get("max_tokens") == 512
                }
                self.assertEqual(len(bench_prompts), 4)

                # Verify macOS system telemetry structure
                tel = report["system_telemetry"]
                for sub in ("memory_pressure", "swap", "vm_stat", "thermal"):
                    self.assertIn(sub, tel["before"])
                    self.assertIn(sub, tel["after"])
                self.assertIn("pageouts_delta", tel)
                self.assertIn("thermal_warning", tel)

                # Verify P1 structured JSON diagnostics capture finish_reason, content, reasoning, error
                obj_diag = report["phase_c"]["structured_json_object"]
                schema_diag = report["phase_c"]["structured_json_schema"]
                self.assertFalse(obj_diag["ok"])
                self.assertEqual(obj_diag["finish_reason"], "length")
                self.assertIsNone(obj_diag["content"])
                self.assertIn("Empty or null content", obj_diag["validation_error"])
                self.assertTrue(schema_diag["ok"])
                self.assertEqual(schema_diag["finish_reason"], "stop")
        finally:
            server.shutdown()
            server.server_close()


    def test_p1_direct_adapter_cleans_up_owned_process_tree_on_sigterm(self) -> None:
        import signal
        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "lfm2_moe"}')

            pid_file = root / "pids.json"
            mock_launcher = root / "mock_launcher.py"
            mock_launcher.write_text(
                f"""#!{sys.executable}
import json, os, subprocess, sys, time
from pathlib import Path

child = subprocess.Popen([{sys.executable!r}, "-c", "import time; time.sleep(60)"])
Path({str(pid_file)!r}).write_text(json.dumps({{"parent": os.getpid(), "child": child.pid}}))
while True:
    time.sleep(0.5)
""",
                encoding="utf-8",
            )
            mock_launcher.chmod(mock_launcher.stat().st_mode | stat.S_IEXEC)

            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(BENCH_SCRIPT),
                    "--mode",
                    "direct-adapter",
                    "--launcher",
                    str(mock_launcher),
                    "--model-path",
                    str(model_dir),
                    "--load-timeout",
                    "30",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not pid_file.exists():
                    time.sleep(0.05)
                self.assertTrue(pid_file.exists(), "Mock launcher did not start child")
                pids = json.loads(pid_file.read_text(encoding="utf-8"))

                proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=15)
                self.assertEqual(rc, 128 + signal.SIGTERM)

                # Verify both parent mock launcher and its child were terminated
                for role, pid in pids.items():
                    with self.assertRaises(ProcessLookupError, msg=f"{role} pid={pid} still alive"):
                        os.kill(pid, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

    def test_p2_structured_json_host_limitation_and_budget_escalation(self) -> None:
        class P2Handler(_MockLmsApiHandler):
            expected_api_key = None
            fail_chat = False

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    super().do_POST()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                rf = req.get("response_format") or {}
                rf_type = rf.get("type")
                if rf_type == "json_object":
                    self._send_json(
                        400,
                        {"error": "'response_format.type' must be 'json_schema' or 'text'"},
                    )
                    return
                if rf_type == "json_schema":
                    max_tok = req.get("max_tokens")
                    if max_tok == 1024 and not req.get("reasoning_effort"):
                        self._send_json(
                            200,
                            {
                                "choices": [
                                    {
                                        "finish_reason": "length",
                                        "message": {
                                            "role": "assistant",
                                            "reasoning_content": "Thinking deeply without closing tag...",
                                            "content": None,
                                        },
                                    }
                                ],
                                "usage": {"prompt_tokens": 20, "completion_tokens": 1024, "total_tokens": 1044},
                            },
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Done.",
                                        "content": '{"city": "Cairo", "country": "Egypt"}',
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 60, "total_tokens": 80},
                        },
                    )
                    return
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        server = ThreadingHTTPServer(("127.0.0.1", 0), P2Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                logs_dir = root / "server-logs" / "2026-12"
                logs_dir.mkdir(parents=True)
                log_file = logs_dir / "2026-12-11.1.log"
                log_file.write_text("", encoding="utf-8")
                calls_log = root / "lms_calls.jsonl"
                mock_lms = root / "lms"
                _write_mock_lms(mock_lms, calls_log=calls_log, server_log_file=log_file)
                out_json = root / "report_p2.json"

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(BENCH_SCRIPT),
                        "--mode",
                        "lms",
                        "--lms-bin",
                        str(mock_lms),
                        "--port",
                        str(port),
                        "--server-logs-dir",
                        str(root / "server-logs"),
                        "--max-tokens",
                        "32",
                        "--output-json",
                        str(out_json),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + "\n" + proc.stdout)
                report = json.loads(out_json.read_text(encoding="utf-8"))
                pc = report["phase_c"]
                self.assertEqual(
                    pc["structured_json_object"]["classification"],
                    "known_host_limitation",
                )
                self.assertTrue(pc["structured_json_schema"]["ok"])
                self.assertEqual(
                    pc["structured_json_schema"]["budgets_tested"],
                    [1024, 2048],
                )
                self.assertEqual(
                    pc["structured_json_schema"]["attempts"][0]["classification"],
                    "reasoning_exhausted_budget",
                )
                self.assertTrue(pc["structured_json_ok"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ADAPTER_PYTHON_DIR = (
    Path(__file__).resolve().parents[1] / "extension" / "python"
)
if str(ADAPTER_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTER_PYTHON_DIR))

from vllm_lmstudio_adapter.cli import (  # noqa: E402
    DEFAULT_CONTEXT_LENGTH,
    build_omlx_compat_parser,
    discover_model_in_dir,
    format_startup_error,
    translate_serve_args,
)
from vllm_lmstudio_adapter.model_parsers import detect_model_parsers  # noqa: E402
from vllm_lmstudio_adapter.serving import (  # noqa: E402
    STARTUP_STAGE_ORDER,
    CrossProcessStartupLogHandler,
    StartupProfiler,
    _build_startup_logging_config_file,
    apply_launch_config_to_vllm_args,
    attach_lmstudio_extensions,
    lmstudio_vllm_app_hooks,
)


class AdapterTests(unittest.TestCase):
    def test_symlink_model_discovery_reuses_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_weights = root / "real_models" / "Qwen3-0.6B-MLX"
            real_weights.mkdir(parents=True)
            (real_weights / "config.json").write_text('{"model_type": "qwen3"}')
            (real_weights / "model.safetensors").write_bytes(b"weights")

            temp_model_dir = root / "lmstudio-omlx-abc" / "models"
            temp_model_dir.mkdir(parents=True)
            symlink_path = temp_model_dir / "lmstudio-deadbeef"
            symlink_path.symlink_to(real_weights)

            discovered = discover_model_in_dir(temp_model_dir)
            self.assertEqual(discovered.model_id, "lmstudio-deadbeef")
            self.assertEqual(Path(discovered.model_path), real_weights.resolve())

    def test_translate_omlx_serve_args_to_vllm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-1234"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "59735",
                    "--log-level",
                    "trace",
                    "--max-concurrent-requests",
                    "4",
                    "--paged-ssd-cache-dir",
                    "/tmp/cache",
                    "--no-hf-cache",
                    "--headless",
                ]
            )
            cfg = translate_serve_args(args, unknown)
            self.assertEqual(cfg.host, "127.0.0.1")
            self.assertEqual(cfg.port, 59735)
            self.assertEqual(cfg.max_num_seqs, 4)
            self.assertEqual(cfg.env_updates["VLLM_LOGGING_LEVEL"], "DEBUG")
            self.assertIn("--served-model-name", cfg.vllm_args)
            self.assertIn("lmstudio-1234", cfg.vllm_args)
            self.assertIn("--max-num-seqs", cfg.vllm_args)
            self.assertIn("4", cfg.vllm_args)

    def test_startup_error_format(self) -> None:
        line = format_startup_error("Model failed to load")
        self.assertTrue(line.startswith("LMSTUDIO_STARTUP_ERROR:"))
        payload = json.loads(line.split("LMSTUDIO_STARTUP_ERROR:", 1)[1])
        self.assertEqual(payload["schemaVersion"], 1)
        self.assertEqual(payload["code"], "model_load_failed")
        self.assertEqual(payload["message"], "Model failed to load")

    def test_auth_middleware_and_compat_routes(self) -> None:
        app = FastAPI()

        @app.get("/health", response_class=Response)
        async def health():
            return Response(status_code=200)

        @app.get("/v1/models")
        async def list_models():
            return {"object": "list", "data": [{"id": "lmstudio-1234"}]}

        attach_lmstudio_extensions(
            app,
            model_id="lmstudio-1234",
            model_path="/tmp/models/test",
            max_model_len=32768,
            api_key="secret-token-xyz",
        )

        client = TestClient(app)

        # Unauthenticated requests must be rejected on all routes including /health
        self.assertEqual(client.get("/health").status_code, 401)
        self.assertEqual(client.get("/v1/models").status_code, 401)
        self.assertEqual(client.get("/v1/models/status").status_code, 401)

        # Wrong bearer token must be rejected
        self.assertEqual(
            client.get(
                "/health", headers={"Authorization": "Bearer wrong-token"}
            ).status_code,
            401,
        )

        headers = {"Authorization": "Bearer secret-token-xyz"}
        # Before engine_client is initialized, /health must report 503 loading
        loading_resp = client.get("/health", headers=headers)
        self.assertEqual(loading_resp.status_code, 503)
        self.assertEqual(loading_resp.json()["status"], "loading")
        self.assertEqual(loading_resp.json()["engine_pool"]["loaded_count"], 0)

        # Once engine_client is attached and healthy, /health returns oMLX JSON 200
        async def _healthy():
            return None

        app.state.engine_client = SimpleNamespace(check_health=_healthy)
        health_resp = client.get("/health", headers=headers)
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "healthy")
        self.assertEqual(health_resp.json()["default_model"], "lmstudio-1234")
        self.assertEqual(health_resp.json()["engine_pool"]["loaded_count"], 1)

        status_resp = client.get("/v1/models/status", headers=headers)
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json()["loaded_count"], 1)
        self.assertEqual(status_resp.json()["models"][0]["id"], "lmstudio-1234")
        self.assertTrue(status_resp.json()["models"][0]["loaded"])
        self.assertEqual(
            status_resp.json()["models"][0]["max_context_window"], 32768
        )

        retrieve_resp = client.get("/v1/models/lmstudio-1234", headers=headers)
        self.assertEqual(retrieve_resp.status_code, 200)
        self.assertEqual(retrieve_resp.json()["owned_by"], "vllm-metal")

        load_resp = client.post("/v1/models/lmstudio-1234/load", headers=headers)
        self.assertEqual(load_resp.status_code, 200)
        self.assertEqual(load_resp.json()["status"], "ok")

    def test_launcher_rejects_missing_api_key_with_startup_error(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            (model_dir / "lmstudio-abc").mkdir(parents=True)
            env = dict(os.environ)
            env.pop("LMS_OMLX_API_KEY", None)
            proc = subprocess.run(
                [
                    str(launcher),
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(model_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LMSTUDIO_STARTUP_ERROR:", proc.stderr)
            self.assertIn("LMS_OMLX_API_KEY must be set", proc.stderr)

    def test_launcher_rejects_empty_model_dir_with_startup_error(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir(parents=True)
            env = dict(os.environ)
            env["LMS_OMLX_API_KEY"] = "test-key"
            proc = subprocess.run(
                [
                    str(launcher),
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(empty_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LMSTUDIO_STARTUP_ERROR:", proc.stderr)
            self.assertIn("No model directories found", proc.stderr)

    def test_launcher_consumes_unbuffered_python_prefix_with_omlx_engine(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir(parents=True)
            env = dict(os.environ)
            env["LMS_OMLX_API_KEY"] = "super-secret-bearer-token"
            # Reproduces LM Studio's `-u -m omlx_engine serve ...` invocation
            proc = subprocess.run(
                [
                    str(launcher),
                    "-u",
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(empty_dir),
                    "--port",
                    "59735",
                    "--host",
                    "127.0.0.1",
                    "--max-concurrent-requests",
                    "1",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            # Must NOT fail with "invalid choice: 'omlx_engine'"; must reach serve & model discovery
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("invalid choice: 'omlx_engine'", proc.stderr)
            self.assertIn("LMSTUDIO_STARTUP_ERROR:", proc.stderr)
            self.assertIn("No model directories found", proc.stderr)
            self.assertNotIn("super-secret-bearer-token", proc.stderr)
            self.assertNotIn("super-secret-bearer-token", proc.stdout)

    def test_launcher_consumes_combined_python_prefix_flags(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        proc = subprocess.run(
            [str(launcher), "-Bu", "-m", "omlx_engine", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--model-dir", proc.stdout)

    def test_launcher_rejects_invalid_subcommand_strictly(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        proc = subprocess.run(
            [str(launcher), "-u", "-m", "omlx_engine", "invalid_subcommand"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("invalid choice: 'invalid_subcommand'", proc.stderr)

    def test_launcher_redacts_api_key_in_unknown_flag_warnings(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir(parents=True)
            env = dict(os.environ)
            env["LMS_OMLX_API_KEY"] = "lms-bearer-secret"
            proc = subprocess.run(
                [
                    str(launcher),
                    "-u",
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(empty_dir),
                    "--unknown-secret-flag",
                    "--hf-token=hf_secret_123",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--hf-token=<redacted>", proc.stderr)
            self.assertNotIn("hf_secret_123", proc.stderr)
            self.assertNotIn("lms-bearer-secret", proc.stderr)

    def test_lfm_symlink_layout_sets_local_model_and_tokenizer_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_model = root / "models" / "LiquidAI" / "LFM2.5-24B-A2B-MLX-4bit"
            real_model.mkdir(parents=True)
            (real_model / "config.json").write_text('{"model_type": "lfm2_moe"}')
            (real_model / "tokenizer.json").write_text('{"version": "1.0"}')
            (real_model / "tokenizer_config.json").write_text(
                '{"tokenizer_class": "PreTrainedTokenizerFast"}'
            )
            (real_model / "chat_template.jinja").write_text("{{ messages }}")

            temp_model_dir = (
                root / ".internal" / "temp" / "lmstudio-omlx-abc123" / "models"
            )
            temp_model_dir.mkdir(parents=True)
            model_id = (
                "lmstudio-3fa01476c32d62135bfe4a14e25a27825170187e0638cfb36a82f0b70d86b3fe"
            )
            symlink_path = temp_model_dir / model_id
            symlink_path.symlink_to(real_model)

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--model-dir",
                    str(temp_model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "53939",
                    "--max-concurrent-requests",
                    "4",
                ]
            )
            cfg = translate_serve_args(args, unknown)

            expected_path = str(real_model.resolve())
            self.assertEqual(cfg.model.model_id, model_id)
            self.assertEqual(cfg.model.model_path, expected_path)
            self.assertEqual(cfg.env_updates.get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(cfg.env_updates.get("TRANSFORMERS_OFFLINE"), "1")

            # Must pass explicit --model and --tokenizer flags (not positional model_tag)
            # so vllm.entrypoints.launchers.api_server.entry.run_server does not fall back
            # to the default "Qwen/Qwen3-0.6B" HF repo ID.
            model_idx = cfg.vllm_args.index("--model")
            tokenizer_idx = cfg.vllm_args.index("--tokenizer")
            self.assertEqual(cfg.vllm_args[model_idx + 1], expected_path)
            self.assertEqual(cfg.vllm_args[tokenizer_idx + 1], expected_path)
            self.assertNotEqual(cfg.vllm_args[0], expected_path)

    def test_broken_model_symlink_rejected_with_startup_error(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_model_dir = root / "lmstudio-omlx-broken" / "models"
            temp_model_dir.mkdir(parents=True)
            (temp_model_dir / "lmstudio-broken").symlink_to(root / "nonexistent-model")

            env = dict(os.environ)
            env["LMS_OMLX_API_KEY"] = "test-key"
            proc = subprocess.run(
                [
                    str(launcher),
                    "-u",
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(temp_model_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LMSTUDIO_STARTUP_ERROR:", proc.stderr)

    def test_managed_model_settings_context_length_and_variable_values(self) -> None:
        for ctx in (4096, 8192, 16384, 32768):
            with self.subTest(ctx=ctx), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                real_model = root / "models" / "LiquidAI" / "LFM2.5-24B-A2B-MLX-4bit"
                real_model.mkdir(parents=True)
                (real_model / "config.json").write_text('{"model_type": "lfm2_moe"}')

                base_path = root / "lmstudio-omlx-xyz"
                temp_model_dir = base_path / "models"
                temp_model_dir.mkdir(parents=True)
                model_id = "lmstudio-3fa01476"
                (temp_model_dir / model_id).symlink_to(real_model)

                (base_path / "model_settings.json").write_text(
                    json.dumps(
                        {
                            "version": 3,
                            "models": {model_id: {"max_context_window": ctx}},
                        }
                    )
                )

                parser = build_omlx_compat_parser()
                args, unknown = parser.parse_known_args(
                    [
                        "serve",
                        "--base-path",
                        str(base_path),
                        "--model-dir",
                        str(temp_model_dir),
                        "--max-concurrent-requests",
                        "4",
                    ]
                )
                cfg = translate_serve_args(args, unknown)
                self.assertEqual(cfg.max_model_len, ctx)
                self.assertEqual(
                    cfg.context_length_source, "base_path:model_settings.json"
                )
                idx = cfg.vllm_args.index("--max-model-len")
                self.assertEqual(cfg.vllm_args[idx + 1], str(ctx))
                self.assertNotIn("--gpu-memory-utilization", cfg.vllm_args)

    def test_cli_context_length_overrides_managed_settings_for_variable_lengths(self) -> None:
        for ctx in (4096, 16384, 32768):
            with self.subTest(ctx=ctx), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                base_path = root / "lmstudio-omlx-override"
                model_dir = base_path / "models"
                model_sub = model_dir / "lmstudio-1234"
                model_sub.mkdir(parents=True)
                (model_sub / "config.json").write_text("{}")
                (base_path / "model_settings.json").write_text(
                    json.dumps(
                        {
                            "version": 3,
                            "models": {"lmstudio-1234": {"max_context_window": 8192}},
                        }
                    )
                )

                parser = build_omlx_compat_parser()
                args, unknown = parser.parse_known_args(
                    [
                        "serve",
                        "--base-path",
                        str(base_path),
                        "--model-dir",
                        str(model_dir),
                        "--context-length",
                        str(ctx),
                    ]
                )
                cfg = translate_serve_args(args, unknown)
                self.assertEqual(cfg.max_model_len, ctx)
                self.assertEqual(cfg.context_length_source, "cli:--context-length")
                idx = cfg.vllm_args.index("--max-model-len")
                self.assertEqual(cfg.vllm_args[idx + 1], str(ctx))

    def test_settings_json_fallback_for_context_concurrency_and_memory_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "lmstudio-omlx-global"
            model_dir = base_path / "models"
            model_sub = model_dir / "lmstudio-global"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")
            (base_path / "settings.json").write_text(
                json.dumps(
                    {
                        "sampling": {"max_context_window": 12288},
                        "scheduler": {"max_concurrent_requests": 2},
                        "memory": {
                            "memory_guard_tier": "strict",
                            "memory_guard_custom_ceiling_gb": 24.0,
                        },
                    }
                )
            )

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--base-path",
                    str(base_path),
                    "--model-dir",
                    str(model_dir),
                ]
            )
            cfg = translate_serve_args(args, unknown)
            self.assertEqual(cfg.max_model_len, 12288)
            self.assertEqual(cfg.context_length_source, "base_path:settings.json")
            self.assertEqual(cfg.max_num_seqs, 2)
            self.assertEqual(cfg.memory_guard, "strict")
            self.assertEqual(cfg.memory_guard_gb, 24.0)
            seqs_idx = cfg.vllm_args.index("--max-num-seqs")
            self.assertEqual(cfg.vllm_args[seqs_idx + 1], "2")

    def test_conservative_8192_fallback_when_no_context_supplied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-fallback"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                ["serve", "--model-dir", str(model_dir)]
            )
            cfg = translate_serve_args(args, unknown)
            self.assertEqual(DEFAULT_CONTEXT_LENGTH, 8192)
            self.assertEqual(cfg.max_model_len, 8192)
            self.assertEqual(cfg.context_length_source, "default_fallback")
            idx = cfg.vllm_args.index("--max-model-len")
            self.assertEqual(cfg.vllm_args[idx + 1], "8192")
            self.assertNotIn("--gpu-memory-utilization", cfg.vllm_args)

    def test_launcher_rejects_non_positive_context_length(self) -> None:
        launcher = (
            Path(__file__).resolve().parents[1]
            / "extension"
            / "bin"
            / "vllm-metal-lmstudio"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-badctx"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            env = dict(os.environ)
            env["LMS_OMLX_API_KEY"] = "test-key"
            proc = subprocess.run(
                [
                    str(launcher),
                    "-u",
                    "-m",
                    "omlx_engine",
                    "serve",
                    "--model-dir",
                    str(model_dir),
                    "--context-length",
                    "0",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("LMSTUDIO_STARTUP_ERROR:", proc.stderr)
            self.assertIn("--context-length must be a positive integer", proc.stderr)

    def test_apply_launch_config_to_vllm_args_preserves_context_and_local_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-apply"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--model-dir",
                    str(model_dir),
                    "--context-length",
                    "16384",
                    "--max-concurrent-requests",
                    "4",
                ]
            )
            cfg = translate_serve_args(args, unknown)
            vllm_args = SimpleNamespace(
                model="Qwen/Qwen3-0.6B",
                tokenizer="Qwen/Qwen3-0.6B",
                model_tag="Qwen/Qwen3-0.6B",
                max_model_len=131072,
                max_num_seqs=1,
            )
            apply_launch_config_to_vllm_args(vllm_args, cfg)
            self.assertEqual(vllm_args.max_model_len, 16384)
            self.assertEqual(vllm_args.max_num_seqs, 4)
            self.assertEqual(vllm_args.model, cfg.model.model_path)
            self.assertEqual(vllm_args.tokenizer, cfg.model.model_path)
            self.assertIsNone(vllm_args.model_tag)

    def test_sagemaker_bootstrap_reproduces_post_start_middleware_error(self) -> None:
        import model_hosting_container_standards.sagemaker as sagemaker_standards

        app = FastAPI()
        app.add_middleware(CORSMiddleware, allow_origins=["*"])
        app = sagemaker_standards.bootstrap(app)
        self.assertIsNotNone(app.middleware_stack)

        with self.assertRaisesRegex(
            RuntimeError, "Cannot add middleware after an application has started"
        ):
            attach_lmstudio_extensions(
                app,
                model_id="lmstudio-1234",
                model_path="/tmp/models/test",
                max_model_len=8192,
                api_key="secret-token-xyz",
            )

    def test_lmstudio_vllm_app_hooks_with_vllm_build_sequence_and_lifespan(self) -> None:
        import model_hosting_container_standards.sagemaker as sagemaker_standards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-lfm"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text('{"model_type": "lfm2_moe"}')

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--model-dir",
                    str(model_dir),
                    "--context-length",
                    "8192",
                ]
            )
            cfg = translate_serve_args(args, unknown)

            lifespan_events: list[str] = []

            @asynccontextmanager
            async def lifespan(app_instance: FastAPI):
                lifespan_events.append("startup")
                app_instance.state.lifespan_ready = True
                yield
                lifespan_events.append("shutdown")

            app_mod = SimpleNamespace(
                sagemaker_standards_bootstrap=sagemaker_standards.bootstrap
            )

            def real_like_build_app(
                vllm_args: SimpleNamespace,
                supported_tasks: tuple[str, ...] | None = None,
                model_config: SimpleNamespace | None = None,
            ) -> FastAPI:
                fastapi_app = FastAPI(lifespan=lifespan)
                fastapi_app.state.args = vllm_args

                # Mirrors vLLM's native empty-body /health route
                @fastapi_app.get("/health", response_class=Response)
                async def health():
                    return Response(status_code=200)

                @fastapi_app.get("/v1/models")
                async def list_models():
                    return {"object": "list", "data": [{"id": "lmstudio-lfm"}]}

                @fastapi_app.websocket("/ws")
                async def ws_endpoint(websocket: WebSocket):
                    await websocket.accept()
                    await websocket.close()

                # Mirrors vllm.entrypoints.launchers.app.build_app middleware + bootstrap order
                fastapi_app.add_middleware(CORSMiddleware, allow_origins=["*"])
                return app_mod.sagemaker_standards_bootstrap(fastapi_app)

            entry_mod = SimpleNamespace(build_app=real_like_build_app)
            vllm_args = SimpleNamespace(model=cfg.model.model_path)
            model_config = SimpleNamespace(max_model_len=8192)

            with lmstudio_vllm_app_hooks(
                app_mod, entry_mod, cfg, api_key="vllm-secret-token"
            ):
                app = entry_mod.build_app(vllm_args, ("generate",), model_config)

            # Hooks must be cleanly restored after exiting context manager
            self.assertIs(app_mod.sagemaker_standards_bootstrap, sagemaker_standards.bootstrap)
            self.assertIs(entry_mod.build_app, real_like_build_app)
            self.assertIs(app.state.args, vllm_args)
            self.assertIsNotNone(app.middleware_stack)

            with TestClient(app) as client:
                self.assertEqual(lifespan_events, ["startup"])
                self.assertTrue(app.state.lifespan_ready)

                # Unauthenticated HTTP requests must fail with 401 + Bearer challenge
                for method, path in (
                    ("GET", "/health"),
                    ("GET", "/ping"),
                    ("GET", "/v1/models"),
                    ("GET", "/v1/models/status"),
                    ("GET", "/v1/models/lmstudio-lfm"),
                    ("POST", "/v1/models/lmstudio-lfm/load"),
                    ("POST", "/v1/tokenize"),
                    ("POST", "/v1/detokenize"),
                ):
                    resp = client.request(method, path)
                    self.assertEqual(resp.status_code, 401, f"{method} {path} must require auth")
                    self.assertEqual(resp.headers.get("www-authenticate"), "Bearer")

                # Incorrectly authenticated requests must fail with 401
                bad_headers = {"Authorization": "Bearer wrong-secret"}
                for method, path in (
                    ("GET", "/health"),
                    ("GET", "/ping"),
                    ("GET", "/v1/models"),
                    ("GET", "/v1/models/status"),
                ):
                    resp = client.request(method, path, headers=bad_headers)
                    self.assertEqual(resp.status_code, 401, f"{method} {path} must reject bad token")

                # WebSocket connections must be rejected with policy violation 1008
                with self.assertRaises(WebSocketDisconnect) as ws_exc:
                    with client.websocket_connect("/ws"):
                        pass
                self.assertEqual(ws_exc.exception.code, 1008)

                good_headers = {"Authorization": "Bearer vllm-secret-token"}

                # Phase 1: engine_client not yet initialized -> /health must return 503 loading
                pre_health = client.get("/health", headers=good_headers)
                self.assertEqual(pre_health.status_code, 503)
                self.assertEqual(pre_health.json()["status"], "loading")
                self.assertEqual(pre_health.json()["engine_pool"]["loaded_count"], 0)
                self.assertEqual(client.post("/v1/models/lmstudio-lfm/load", headers=good_headers).status_code, 503)

                # Phase 2: engine_client initialized and healthy -> /health returns oMLX JSON 200
                async def _healthy():
                    return None

                app.state.engine_client = SimpleNamespace(check_health=_healthy)
                health_resp = client.get("/health", headers=good_headers)
                self.assertEqual(health_resp.status_code, 200)
                health_data = health_resp.json()
                self.assertEqual(health_data["status"], "healthy")
                self.assertEqual(health_data["default_model"], "lmstudio-lfm")
                self.assertEqual(health_data["engine_pool"]["model_count"], 1)
                self.assertEqual(health_data["engine_pool"]["loaded_count"], 1)
                self.assertIsInstance(health_data["pid"], int)

                self.assertEqual(client.get("/v1/models", headers=good_headers).status_code, 200)

                status_resp = client.get("/v1/models/status", headers=good_headers)
                self.assertEqual(status_resp.status_code, 200)
                status_data = status_resp.json()
                self.assertEqual(status_data["loaded_count"], 1)
                self.assertTrue(status_data["models"][0]["loaded"])
                self.assertFalse(status_data["models"][0]["is_loading"])
                self.assertTrue(status_data["models"][0]["pinned"])
                self.assertEqual(status_data["models"][0]["max_context_window"], 8192)
                self.assertEqual(status_data["models"][0]["model_context_length"], 8192)

                model_resp = client.get("/v1/models/lmstudio-lfm", headers=good_headers)
                self.assertEqual(model_resp.status_code, 200)
                self.assertEqual(model_resp.json()["max_model_len"], 8192)

                load_resp = client.post("/v1/models/lmstudio-lfm/load", headers=good_headers)
                self.assertEqual(load_resp.status_code, 200)

                # Phase 3: engine_client fails health check -> /health must report 503 unhealthy
                async def _dead():
                    raise RuntimeError("EngineDeadError")

                app.state.engine_client = SimpleNamespace(check_health=_dead)
                dead_health = client.get("/health", headers=good_headers)
                self.assertEqual(dead_health.status_code, 503)
                self.assertEqual(dead_health.json()["status"], "unhealthy")
                self.assertEqual(dead_health.json()["engine_pool"]["loaded_count"], 0)
                self.assertIn("EngineDeadError", dead_health.json()["detail"])
                self.assertFalse(client.get("/v1/models/status", headers=good_headers).json()["models"][0]["loaded"])
                self.assertEqual(client.post("/v1/models/lmstudio-lfm/load", headers=good_headers).status_code, 503)

                # Phase 4: unload reflects unloaded state and triggers shutdown hook
                app.state.engine_client = SimpleNamespace(check_health=_healthy)
                unload_called: list[bool] = []
                app.state.unload_shutdown_fn = lambda: unload_called.append(True)
                unload_resp = client.post("/v1/models/lmstudio-lfm/unload", headers=good_headers)
                self.assertEqual(unload_resp.status_code, 200)
                self.assertEqual(unload_resp.json()["status"], "ok")
                self.assertEqual(unload_called, [True])
                self.assertTrue(app.state.model_unloaded)

                unloaded_health = client.get("/health", headers=good_headers)
                self.assertEqual(unloaded_health.status_code, 503)
                self.assertEqual(unloaded_health.json()["status"], "unhealthy")
                self.assertEqual(unloaded_health.json()["engine_pool"]["loaded_count"], 0)
                self.assertEqual(unloaded_health.json()["detail"], "Model unloaded")
                unloaded_status = client.get("/v1/models/status", headers=good_headers).json()
                self.assertEqual(unloaded_status["loaded_count"], 0)
                self.assertFalse(unloaded_status["models"][0]["loaded"])
                self.assertEqual(client.post("/v1/models/lmstudio-lfm/load", headers=good_headers).status_code, 503)

            self.assertEqual(lifespan_events, ["startup", "shutdown"])

    def test_bounded_startup_timeout_in_app_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-timeout"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(["serve", "--model-dir", str(model_dir)])
            cfg = translate_serve_args(args, unknown)

            async def _hanging_build_and_serve(*_args, **_kwargs):
                await asyncio.sleep(5)

            app_mod = SimpleNamespace(sagemaker_standards_bootstrap=lambda a: a)
            entry_mod = SimpleNamespace(
                build_app=lambda *a, **kw: FastAPI(),
                build_and_serve=_hanging_build_and_serve,
            )

            with lmstudio_vllm_app_hooks(
                app_mod,
                entry_mod,
                cfg,
                api_key="timeout-key",
                startup_timeout_sec=0.05,
            ):
                with self.assertRaisesRegex(
                    TimeoutError, "startup timed out after 0.1s"
                ):
                    asyncio.run(entry_mod.build_and_serve())

            self.assertIs(entry_mod.build_and_serve, _hanging_build_and_serve)

    def test_healthy_server_survives_past_startup_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-longlive"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(["serve", "--model-dir", str(model_dir)])
            cfg = translate_serve_args(args, unknown)

            health_checked = False
            serving_completed = False

            async def _healthy():
                nonlocal health_checked
                health_checked = True

            engine_client = SimpleNamespace(check_health=_healthy)

            async def _fast_build_and_serve(_engine_client, *_args, **_kwargs):
                await asyncio.sleep(0.01)

                async def _shutdown_wait():
                    nonlocal serving_completed
                    # Survives 3x longer than startup_timeout_sec=0.05
                    await asyncio.sleep(0.15)
                    serving_completed = True

                return asyncio.create_task(_shutdown_wait())

            async def _run_server_worker(*_args, **_kwargs):
                shutdown_task = await entry_mod.build_and_serve(engine_client)
                await shutdown_task
                return "served"

            app_mod = SimpleNamespace(sagemaker_standards_bootstrap=lambda a: a)
            entry_mod = SimpleNamespace(
                build_app=lambda *a, **kw: FastAPI(),
                build_and_serve=_fast_build_and_serve,
                run_server_worker=_run_server_worker,
            )

            with lmstudio_vllm_app_hooks(
                app_mod,
                entry_mod,
                cfg,
                api_key="longlive-key",
                startup_timeout_sec=0.05,
            ):
                result = asyncio.run(entry_mod.run_server_worker())

            self.assertEqual(result, "served")
            self.assertTrue(health_checked)
            self.assertTrue(serving_completed)
            self.assertIs(entry_mod.run_server_worker, _run_server_worker)
            self.assertIs(entry_mod.build_and_serve, _fast_build_and_serve)

    def test_stalled_run_server_worker_times_out_within_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-stalled-worker"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(["serve", "--model-dir", str(model_dir)])
            cfg = translate_serve_args(args, unknown)

            async def _stalled_worker(*_args, **_kwargs):
                await asyncio.sleep(5)

            async def _unused_build_and_serve(*_args, **_kwargs):
                return None

            app_mod = SimpleNamespace(sagemaker_standards_bootstrap=lambda a: a)
            entry_mod = SimpleNamespace(
                build_app=lambda *a, **kw: FastAPI(),
                build_and_serve=_unused_build_and_serve,
                run_server_worker=_stalled_worker,
            )

            with lmstudio_vllm_app_hooks(
                app_mod,
                entry_mod,
                cfg,
                api_key="stalled-key",
                startup_timeout_sec=0.05,
            ):
                with self.assertRaisesRegex(
                    TimeoutError, "startup timed out after 0.1s"
                ):
                    asyncio.run(entry_mod.run_server_worker())

            self.assertIs(entry_mod.run_server_worker, _stalled_worker)
            self.assertIs(entry_mod.build_and_serve, _unused_build_and_serve)


    def test_omlx_pinned_model_admission_contract(self) -> None:
        import model_hosting_container_standards.sagemaker as sagemaker_standards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_model = root / "models" / "LiquidAI" / "LFM2.5-24B-A2B-MLX-4bit"
            real_model.mkdir(parents=True)
            (real_model / "config.json").write_text('{"model_type": "lfm2_moe"}')
            (real_model / "model.safetensors").write_bytes(b"0" * 1024)

            base_path = root / "lmstudio-omlx-contract"
            model_dir = base_path / "models"
            model_dir.mkdir(parents=True)
            model_id = "lmstudio-3fa01476c32d62135bfe4a14e25a27825170187e0638cfb36a82f0b70d86b3fe"
            symlink_path = model_dir / model_id
            symlink_path.symlink_to(real_model)

            # Exact model_settings.json written by OmlxEngineProtocolDriver.buildSpawnCommand
            (base_path / "model_settings.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "models": {
                            model_id: {
                                "model_alias": "lmstudio-model",
                                "is_pinned": True,
                                "is_default": True,
                                "ttl_seconds": None,
                                "max_context_window": 8192,
                            }
                        },
                    }
                )
            )

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                [
                    "serve",
                    "--base-path",
                    str(base_path),
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "55324",
                    "--max-concurrent-requests",
                    "4",
                ]
            )
            cfg = translate_serve_args(args, unknown)

            self.assertEqual(cfg.model_alias, "lmstudio-model")
            self.assertTrue(cfg.is_pinned)
            self.assertTrue(cfg.is_default)
            self.assertEqual(cfg.model.discovered_path, str(symlink_path))
            self.assertGreater(cfg.model.estimated_size, 1024)
            self.assertEqual(cfg.model.config_model_type, "lfm2_moe")
            self.assertEqual(cfg.model.engine_type, "batched")
            self.assertEqual(cfg.model.model_type, "llm")

            # --served-model-name must include both lmstudio-<hash> and lmstudio-model
            served_idx = cfg.vllm_args.index("--served-model-name")
            self.assertEqual(
                cfg.vllm_args[served_idx + 1 : served_idx + 3],
                [model_id, "lmstudio-model"],
            )

            app_mod = SimpleNamespace(
                sagemaker_standards_bootstrap=sagemaker_standards.bootstrap
            )

            def _build_app(vllm_args, supported_tasks=None, model_config=None):
                fastapi_app = FastAPI()

                @fastapi_app.get("/health", response_class=Response)
                async def _native_health():
                    return Response(status_code=200)

                fastapi_app.add_middleware(CORSMiddleware, allow_origins=["*"])
                return app_mod.sagemaker_standards_bootstrap(fastapi_app)

            entry_mod = SimpleNamespace(build_app=_build_app)
            with lmstudio_vllm_app_hooks(
                app_mod, entry_mod, cfg, api_key="contract-secret"
            ):
                app = entry_mod.build_app(
                    SimpleNamespace(model=cfg.model.model_path),
                    ("generate",),
                    SimpleNamespace(max_model_len=8192),
                )

            async def _healthy():
                return None

            app.state.engine_client = SimpleNamespace(check_health=_healthy)

            with TestClient(app) as client:
                headers = {"Authorization": "Bearer contract-secret"}
                # 1. healthCheck -> GET /health
                health_resp = client.get("/health", headers=headers)
                self.assertEqual(health_resp.status_code, 200)
                self.assertEqual(health_resp.json()["status"], "healthy")
                self.assertEqual(health_resp.json()["default_model"], model_id)

                # 2. readLoadedModel -> GET /v1/models/status
                status_resp = client.get("/v1/models/status", headers=headers)
                self.assertEqual(status_resp.status_code, 200)
                status_json = status_resp.json()
                models = status_json["models"]
                self.assertEqual(len(models), 1)
                m = models[0]
                self.assertEqual(m["id"], model_id)
                self.assertEqual(m["model_alias"], "lmstudio-model")
                self.assertIs(m["loaded"], True)
                self.assertIs(m["pinned"], True)
                self.assertEqual(m["max_context_window"], 8192)
                self.assertEqual(m["model_path"], str(symlink_path))
                self.assertEqual(m["engine_type"], "batched")
                self.assertEqual(m["model_type"], "llm")
                self.assertEqual(m["config_model_type"], "lfm2_moe")
                self.assertEqual(m["actual_size"], cfg.model.estimated_size)
                self.assertIn("load_seconds_per_gb_estimate", status_json)
                self.assertIn("load_time_observations", status_json)

                # 3. healthCheck -> unauthenticated GET /v1/models/status must return 401
                self.assertEqual(client.get("/v1/models/status").status_code, 401)

                # 4. Individual model endpoints accept both model_id and model_alias
                self.assertEqual(
                    client.get("/v1/models/lmstudio-model", headers=headers).status_code,
                    200,
                )
                self.assertEqual(
                    client.post(
                        "/v1/models/lmstudio-model/load", headers=headers
                    ).status_code,
                    200,
                )

    def test_build_and_serve_skips_post_shutdown_health_check_when_already_ready(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-shutdown"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text("{}")

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                ["serve", "--model-dir", str(model_dir)]
            )
            cfg = translate_serve_args(args, unknown)

            check_calls = 0

            async def _dead_on_shutdown():
                nonlocal check_calls
                check_calls += 1
                raise RuntimeError("EngineDeadError")

            engine_client = SimpleNamespace(check_health=_dead_on_shutdown)

            async def _build_and_serve_marking_ready(_ec, *_args, **_kwargs):
                # Simulate /health marking the watchdog ready before shutdown returns.
                app.state.startup_watchdog.mark_ready()
                return "shutdown_complete"

            app_mod = SimpleNamespace(sagemaker_standards_bootstrap=lambda a: a)
            entry_mod = SimpleNamespace(
                build_app=lambda *a, **kw: FastAPI(),
                build_and_serve=_build_and_serve_marking_ready,
            )

            with lmstudio_vllm_app_hooks(
                app_mod, entry_mod, cfg, api_key="shutdown-key"
            ):
                app = entry_mod.build_app(SimpleNamespace(model=cfg.model.model_path))
                app_mod.sagemaker_standards_bootstrap(app)
                result = asyncio.run(entry_mod.build_and_serve(engine_client))

            self.assertEqual(result, "shutdown_complete")
            self.assertEqual(check_calls, 0)

    def test_model_aware_parser_selection_across_architectures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. LFM2.5 MoE with <think> and <|tool_call_start|>
            lfm_dir = root / "lfm25"
            lfm_dir.mkdir()
            (lfm_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "lfm2_moe",
                        "architectures": ["Lfm2MoeForCausalLM"],
                    }
                )
            )
            (lfm_dir / "chat_template.jinja").write_text(
                "{{ '<|im_start|>assistant\n<think>' }}{{ '<|tool_call_start|>[foo]<|tool_call_end|>' }}"
            )
            lfm_sel = detect_model_parsers(lfm_dir)
            self.assertEqual(lfm_sel.reasoning_parser, "deepseek_r1")
            self.assertEqual(lfm_sel.tool_call_parser, "lfm2")
            self.assertTrue(lfm_sel.enable_auto_tool_choice)

            # 2. Qwen3 with <think> and <tool_call>
            qwen_dir = root / "qwen3"
            qwen_dir.mkdir()
            (qwen_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
            )
            (qwen_dir / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "<think></think><tool_call></tool_call>"})
            )
            qwen_sel = detect_model_parsers(qwen_dir)
            self.assertEqual(qwen_sel.reasoning_parser, "qwen3")
            self.assertEqual(qwen_sel.tool_call_parser, "hermes")
            self.assertTrue(qwen_sel.enable_auto_tool_choice)

            # 3. Qwen3-Coder XML tool format
            qwen_coder_dir = root / "qwen3_coder"
            qwen_coder_dir.mkdir()
            (qwen_coder_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_moe"})
            )
            (qwen_coder_dir / "chat_template.jinja").write_text(
                "<think></think><tool_call><function=test></function></tool_call>"
            )
            coder_sel = detect_model_parsers(qwen_coder_dir)
            self.assertEqual(coder_sel.reasoning_parser, "qwen3")
            self.assertEqual(coder_sel.tool_call_parser, "qwen3_coder")

            # 4. GPT-OSS
            gptoss_dir = root / "gptoss"
            gptoss_dir.mkdir()
            (gptoss_dir / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}))
            gptoss_sel = detect_model_parsers(gptoss_dir)
            self.assertEqual(gptoss_sel.reasoning_parser, "openai_gptoss")
            self.assertEqual(gptoss_sel.tool_call_parser, "openai")

            # 5. Plain non-thinking model (must NOT force LFM/reasoning parser)
            plain_dir = root / "llama_plain"
            plain_dir.mkdir()
            (plain_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
            (plain_dir / "chat_template.jinja").write_text("{{ messages }}")
            plain_sel = detect_model_parsers(plain_dir)
            self.assertIsNone(plain_sel.reasoning_parser)
            self.assertIsNone(plain_sel.tool_call_parser)
            self.assertFalse(plain_sel.enable_auto_tool_choice)

    def test_model_parser_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lfm_dir = Path(tmp) / "lfm"
            lfm_dir.mkdir()
            (lfm_dir / "config.json").write_text(json.dumps({"model_type": "lfm2_moe"}))
            (lfm_dir / "chat_template.jinja").write_text("<think></think><|tool_call_start|>")

            old_r = os.environ.get("VLLM_LMSTUDIO_REASONING_PARSER")
            old_t = os.environ.get("VLLM_LMSTUDIO_TOOL_CALL_PARSER")
            try:
                os.environ["VLLM_LMSTUDIO_REASONING_PARSER"] = "none"
                os.environ["VLLM_LMSTUDIO_TOOL_CALL_PARSER"] = "hermes"
                sel = detect_model_parsers(lfm_dir)
                self.assertIsNone(sel.reasoning_parser)
                self.assertEqual(sel.tool_call_parser, "hermes")
                self.assertTrue(sel.enable_auto_tool_choice)
            finally:
                if old_r is None:
                    os.environ.pop("VLLM_LMSTUDIO_REASONING_PARSER", None)
                else:
                    os.environ["VLLM_LMSTUDIO_REASONING_PARSER"] = old_r
                if old_t is None:
                    os.environ.pop("VLLM_LMSTUDIO_TOOL_CALL_PARSER", None)
                else:
                    os.environ["VLLM_LMSTUDIO_TOOL_CALL_PARSER"] = old_t

    def test_cli_propagates_startup_env_tuning_and_model_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            lfm_sub = model_dir / "lmstudio-lfm"
            lfm_sub.mkdir(parents=True)
            (lfm_sub / "config.json").write_text(json.dumps({"model_type": "lfm2_moe"}))
            (lfm_sub / "chat_template.jinja").write_text(
                "<think></think><|tool_call_start|>"
            )

            old_batch = os.environ.get("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS")
            old_prefix = os.environ.get("VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING")
            try:
                os.environ["VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"] = "4096"
                os.environ["VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING"] = "1"
                parser = build_omlx_compat_parser()
                args, unknown = parser.parse_known_args(
                    ["serve", "--model-dir", str(model_dir), "--context-length", "8192"]
                )
                cfg = translate_serve_args(args, unknown)

                self.assertEqual(cfg.env_updates.get("VLLM_NO_USAGE_STATS"), "1")
                self.assertEqual(cfg.env_updates.get("VLLM_DO_NOT_TRACK"), "1")
                self.assertEqual(
                    cfg.env_updates.get("VLLM_METAL_MULTIMODAL_MODE"), "text-only"
                )
                self.assertEqual(cfg.reasoning_parser, "deepseek_r1")
                self.assertEqual(cfg.tool_call_parser, "lfm2")
                self.assertTrue(cfg.enable_auto_tool_choice)
                self.assertEqual(cfg.max_num_batched_tokens, 4096)
                self.assertIs(cfg.enable_prefix_caching, True)

                self.assertIn("--reasoning-parser", cfg.vllm_args)
                self.assertIn("deepseek_r1", cfg.vllm_args)
                self.assertIn("--enable-auto-tool-choice", cfg.vllm_args)
                self.assertIn("--tool-call-parser", cfg.vllm_args)
                self.assertIn("lfm2", cfg.vllm_args)
                self.assertIn("--max-num-batched-tokens", cfg.vllm_args)
                self.assertIn("4096", cfg.vllm_args)
                self.assertIn("--enable-prefix-caching", cfg.vllm_args)

                vllm_args = SimpleNamespace(
                    model="",
                    tokenizer="",
                    model_tag="x",
                    max_model_len=0,
                    max_num_seqs=1,
                    max_num_batched_tokens=2048,
                    enable_prefix_caching=False,
                    reasoning_parser=None,
                    tool_call_parser=None,
                    enable_auto_tool_choice=False,
                )
                apply_launch_config_to_vllm_args(vllm_args, cfg)
                self.assertEqual(vllm_args.max_num_batched_tokens, 4096)
                self.assertTrue(vllm_args.enable_prefix_caching)
                self.assertEqual(vllm_args.reasoning_parser, "deepseek_r1")
                self.assertEqual(vllm_args.tool_call_parser, "lfm2")
                self.assertTrue(vllm_args.enable_auto_tool_choice)
            finally:
                if old_batch is None:
                    os.environ.pop("VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS", None)
                else:
                    os.environ["VLLM_LMSTUDIO_MAX_NUM_BATCHED_TOKENS"] = old_batch
                if old_prefix is None:
                    os.environ.pop("VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING", None)
                else:
                    os.environ["VLLM_LMSTUDIO_ENABLE_PREFIX_CACHING"] = old_prefix

    def test_startup_profiler_11_stages_and_log_observation(self) -> None:
        base_ns = 1_000_000_000_000
        profiler = StartupProfiler(
            launch_epoch_s=1000.0,
            cli_start_wall_s=1000.1,
            cli_start_mono_ns=base_ns,
        )
        # 100ms launcher execution
        profiler.mark("python_imports_and_deps", base_ns + 200_000_000)
        profiler.mark("model_and_tokenizer_config", base_ns + 350_000_000)
        profiler.observe_log_message(
            "Initializing a V1 LLM engine (v0.34.0) with config",
            base_ns + 500_000_000,
        )
        profiler.observe_log_message(
            "MLX device set to: Device(gpu, 0)", base_ns + 600_000_000
        )
        profiler.observe_log_message(
            "MLX-LM model loaded in 7.65s: /path/to/model", base_ns + 700_000_000
        )
        profiler.observe_log_message(
            "KV cache config received: 2598 grouped blocks", base_ns + 800_000_000
        )
        profiler.observe_log_message(
            "Paged-attention Metal kernel warm-up complete", base_ns + 900_000_000
        )
        profiler.mark("api_server_init", base_ns + 950_000_000)
        profiler.observe_log_message(
            "Application startup complete.", base_ns + 980_000_000
        )
        profiler.mark("lm_studio_admission", base_ns + 1_000_000_000)

        timings = profiler.stage_timings_ms()
        for stage in STARTUP_STAGE_ORDER:
            self.assertIn(stage, timings)
        self.assertAlmostEqual(timings["launcher_execution"], 100.0, places=1)
        self.assertAlmostEqual(timings["api_server_init"], 50.0, places=1)
        self.assertAlmostEqual(timings["lm_studio_admission"], 20.0, places=1)
        self.assertAlmostEqual(timings["total_ms"], 1100.0, places=1)
        summary = profiler.format_summary()
        self.assertTrue(
            summary.startswith("[vllm-metal-lmstudio] Startup timing (ms): total=1100.0")
        )

    def test_cross_process_startup_handler_and_logging_config(self) -> None:
        import logging

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            events_file = tmp_dir / "events.jsonl"
            cfg_path = _build_startup_logging_config_file(
                {
                    "version": 1,
                    "handlers": {"vllm": {"class": "logging.NullHandler"}},
                    "loggers": {"vllm": {"handlers": ["vllm"], "level": "INFO"}},
                },
                None,
                str(events_file),
            )
            try:
                cfg_data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                self.assertIn("lmstudio_startup", cfg_data["handlers"])
                self.assertIn(
                    "lmstudio_startup", cfg_data["loggers"]["vllm"]["handlers"]
                )
            finally:
                Path(cfg_path).unlink(missing_ok=True)

            handler = CrossProcessStartupLogHandler(str(events_file))
            for msg in (
                "Initializing a V1 LLM engine (v0.34.0)",
                "MLX device set to: Device(gpu, 0)",
                "MLX-LM model loaded in 2.15s: /tmp/model",
                "KV cache config received: 2598 grouped blocks",
                "Paged-attention Metal kernel warm-up complete",
            ):
                rec = logging.LogRecord(
                    name="vllm.engine",
                    level=logging.INFO,
                    pathname=__file__,
                    lineno=1,
                    msg=msg,
                    args=(),
                    exc_info=None,
                )
                handler.emit(rec)

            profiler = StartupProfiler(events_file=events_file)
            timings = profiler.stage_timings_ms()
            for stage in (
                "engine_core_creation",
                "metal_worker_init",
                "model_weights_loading",
                "kv_cache_profiling",
                "compilation_and_warmup",
            ):
                self.assertIn(stage, profiler.milestones_ns)
            for stage in (
                "metal_worker_init",
                "model_weights_loading",
                "kv_cache_profiling",
                "compilation_and_warmup",
            ):
                self.assertIn(stage, timings)


    def test_startup_profiler_reports_missing_stages_and_unattributed_ms(self) -> None:
        from vllm_lmstudio_adapter.serving import match_startup_log_stage

        # Generic "mlx" / "metal" path must not shadow "MLX-LM model loaded"
        self.assertEqual(
            match_startup_log_stage(
                "MLX-LM model loaded in 2.16s: /Users/test/mlx/metal/model"
            ),
            "model_weights_loading",
        )

        base_ns = 2_000_000_000_000
        profiler = StartupProfiler(
            launch_epoch_s=2000.0,
            cli_start_wall_s=2000.05,
            cli_start_mono_ns=base_ns,
        )
        profiler.mark("python_imports_and_deps", base_ns + 100_000_000)
        profiler.mark("model_and_tokenizer_config", base_ns + 150_000_000)
        # Skip the 5 EngineCore stages and mark api_server_init + http_readiness + admission
        profiler.mark("api_server_init", base_ns + 10_150_000_000)
        profiler.mark("http_readiness", base_ns + 10_250_000_000)
        profiler.mark("lm_studio_admission", base_ns + 10_300_000_000)

        timings = profiler.stage_timings_ms()
        self.assertNotIn("api_server_init", timings)
        self.assertAlmostEqual(timings["unattributed_ms"], 10000.0, places=1)
        self.assertAlmostEqual(timings["http_readiness"], 100.0, places=1)
        self.assertAlmostEqual(timings["lm_studio_admission"], 50.0, places=1)

        missing = profiler.missing_stages()
        self.assertEqual(
            missing,
            [
                "engine_core_creation",
                "metal_worker_init",
                "model_weights_loading",
                "kv_cache_profiling",
                "compilation_and_warmup",
            ],
        )
        summary = profiler.format_summary()
        self.assertIn("unattributed_ms=10000.0", summary)
        self.assertIn(
            "missing=engine_core_creation,metal_worker_init,model_weights_loading,"
            "kv_cache_profiling,compilation_and_warmup",
            summary,
        )

    def test_run_vllm_server_sets_suppressed_log_config_file_and_env(self) -> None:
        import types
        from unittest import mock

        from vllm_lmstudio_adapter.serving import run_vllm_server

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-logcfg"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text('{"model_type": "lfm2_moe"}')

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                ["serve", "--model-dir", str(model_dir), "--context-length", "8192"]
            )
            cfg = translate_serve_args(args, unknown)

            observed: dict[str, object] = {}

            class _FakeParser:
                def __init__(self, description: str = "") -> None:
                    pass

                def parse_args(self, argv):
                    # Emulate argparse.SUPPRESS: no log_config_file attribute initially
                    return SimpleNamespace(
                        model="",
                        tokenizer="",
                        max_model_len=0,
                        max_num_seqs=4,
                    )

            fake_uvloop = types.ModuleType("uvloop")

            def _fake_uvloop_run(coro):
                coro.close()
                return None

            fake_uvloop.run = _fake_uvloop_run

            fake_cli_args = types.ModuleType("vllm.entrypoints.common.cli_args")
            fake_cli_args.make_arg_parser = lambda p: p
            fake_cli_args.validate_parsed_serve_args = lambda a: None

            fake_startup = types.ModuleType("vllm.entrypoints.common.startup")
            fake_startup.cli_env_setup = lambda: None

            fake_app_mod = types.ModuleType("vllm.entrypoints.launchers.app")
            fake_app_mod.sagemaker_standards_bootstrap = lambda app: app

            fake_entry_mod = types.ModuleType("vllm.entrypoints.launchers.api_server.entry")
            fake_entry_mod.build_app = lambda *a, **kw: FastAPI()

            async def _fake_run_server(vllm_args, **_kw):
                return None

            fake_entry_mod.run_server = _fake_run_server

            fake_logger_mod = types.ModuleType("vllm.logger")
            fake_logger_mod.DEFAULT_LOGGING_CONFIG = {
                "version": 1,
                "handlers": {"vllm": {"class": "logging.NullHandler"}},
                "loggers": {"vllm": {"handlers": ["vllm"], "level": "INFO"}},
            }

            def _fake_configure_logging(vllm_args):
                observed["has_attr"] = hasattr(vllm_args, "log_config_file")
                observed["log_config_file"] = getattr(vllm_args, "log_config_file", None)
                observed["env_path"] = os.environ.get("VLLM_LOGGING_CONFIG_PATH")
                observed["events_env"] = os.environ.get("VLLM_LMSTUDIO_STARTUP_EVENTS_FILE")
                if observed["log_config_file"]:
                    observed["cfg_json"] = json.loads(
                        Path(str(observed["log_config_file"])).read_text(encoding="utf-8")
                    )

            fake_logger_mod.configure_logging_from_args = _fake_configure_logging

            fake_argparse_utils = types.ModuleType("vllm.utils.argparse_utils")
            fake_argparse_utils.FlexibleArgumentParser = _FakeParser

            fake_modules = {
                "uvloop": fake_uvloop,
                "vllm": types.ModuleType("vllm"),
                "vllm.entrypoints": types.ModuleType("vllm.entrypoints"),
                "vllm.entrypoints.common": types.ModuleType("vllm.entrypoints.common"),
                "vllm.entrypoints.common.cli_args": fake_cli_args,
                "vllm.entrypoints.common.startup": fake_startup,
                "vllm.entrypoints.launchers": types.ModuleType("vllm.entrypoints.launchers"),
                "vllm.entrypoints.launchers.app": fake_app_mod,
                "vllm.entrypoints.launchers.api_server": types.ModuleType(
                    "vllm.entrypoints.launchers.api_server"
                ),
                "vllm.entrypoints.launchers.api_server.entry": fake_entry_mod,
                "vllm.logger": fake_logger_mod,
                "vllm.utils": types.ModuleType("vllm.utils"),
                "vllm.utils.argparse_utils": fake_argparse_utils,
            }
            with mock.patch.dict(sys.modules, fake_modules):
                rc = run_vllm_server(cfg)

            self.assertEqual(rc, 0)
            self.assertTrue(observed.get("has_attr"))
            self.assertIsNotNone(observed.get("log_config_file"))
            self.assertEqual(observed.get("env_path"), observed.get("log_config_file"))
            self.assertIsNotNone(observed.get("events_env"))
            self.assertIn(
                "lmstudio_startup",
                observed["cfg_json"]["handlers"],  # type: ignore[index]
            )
            self.assertNotIn("VLLM_LOGGING_CONFIG_PATH", os.environ)
            self.assertNotIn("VLLM_LMSTUDIO_STARTUP_EVENTS_FILE", os.environ)


    def test_p0_cli_sets_skip_torchvision_and_fast_flags_with_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            model_sub = model_dir / "lmstudio-p0"
            model_sub.mkdir(parents=True)
            (model_sub / "config.json").write_text('{"model_type": "lfm2_moe"}')

            parser = build_omlx_compat_parser()
            args, unknown = parser.parse_known_args(
                ["serve", "--model-dir", str(model_dir), "--context-length", "8192"]
            )

            old_skip = os.environ.pop("VLLM_LMSTUDIO_SKIP_TORCHVISION", None)
            old_docs = os.environ.pop("VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS", None)
            old_acc = os.environ.pop("VLLM_LMSTUDIO_DISABLE_ACCESS_LOG", None)
            try:
                cfg = translate_serve_args(args, unknown)
                self.assertEqual(cfg.env_updates.get("VLLM_LMSTUDIO_SKIP_TORCHVISION"), "1")
                self.assertIn("--disable-fastapi-docs", cfg.vllm_args)
                self.assertIn("--disable-uvicorn-access-log", cfg.vllm_args)

                os.environ["VLLM_LMSTUDIO_SKIP_TORCHVISION"] = "0"
                os.environ["VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS"] = "0"
                os.environ["VLLM_LMSTUDIO_DISABLE_ACCESS_LOG"] = "0"
                cfg_off = translate_serve_args(args, unknown)
                self.assertEqual(
                    cfg_off.env_updates.get("VLLM_LMSTUDIO_SKIP_TORCHVISION"), "0"
                )
                self.assertNotIn("--disable-fastapi-docs", cfg_off.vllm_args)
                self.assertNotIn("--disable-uvicorn-access-log", cfg_off.vllm_args)
            finally:
                for k, v in (
                    ("VLLM_LMSTUDIO_SKIP_TORCHVISION", old_skip),
                    ("VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS", old_docs),
                    ("VLLM_LMSTUDIO_DISABLE_ACCESS_LOG", old_acc),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_p0_sitecustomize_skips_torchvision_when_enabled(self) -> None:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{ADAPTER_PYTHON_DIR}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(ADAPTER_PYTHON_DIR)
        )
        env["VLLM_LMSTUDIO_SKIP_TORCHVISION"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, transformers.utils.import_utils as iu; "
                    "assert iu.is_torchvision_available() is False; "
                    "assert iu.is_torchvision_v2_available() is False; "
                    "assert 'torchvision' not in sys.modules"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + "\n" + proc.stdout)


    def test_turboquant_high_context_without_moe_offload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            lfm_sub = model_dir / "lmstudio-lfm"
            lfm_sub.mkdir(parents=True)
            (lfm_sub / "config.json").write_text(json.dumps({"model_type": "lfm2_moe"}))

            old_tq = os.environ.pop("VLLM_LMSTUDIO_TURBOQUANT", None)
            old_kq = os.environ.pop("VLLM_LMSTUDIO_TURBOQUANT_K_QUANT", None)
            try:
                parser = build_omlx_compat_parser()

                args_8k, unk_8k = parser.parse_known_args(
                    ["serve", "--model-dir", str(model_dir), "--context-length", "8192"]
                )
                cfg_8k = translate_serve_args(args_8k, unk_8k)
                self.assertIsNone(cfg_8k.additional_config)

                args_48k, unk_48k = parser.parse_known_args(
                    ["serve", "--model-dir", str(model_dir), "--context-length", "49152"]
                )
                cfg_48k = translate_serve_args(args_48k, unk_48k)
                self.assertIsNone(cfg_48k.additional_config)

                args_128k, unk_128k = parser.parse_known_args(
                    ["serve", "--model-dir", str(model_dir), "--context-length", "131072"]
                )
                cfg_128k = translate_serve_args(args_128k, unk_128k)
                self.assertIsNone(cfg_128k.additional_config)

                os.environ["VLLM_LMSTUDIO_TURBOQUANT"] = "1"
                cfg_tq_on = translate_serve_args(args_128k, unk_128k)
                self.assertEqual(
                    cfg_tq_on.additional_config,
                    {"turboquant": True, "k_quant": "q4_0"},
                )
                self.assertNotIn("moe_expert_offload", cfg_tq_on.additional_config)

                vllm_args = SimpleNamespace(
                    model="",
                    tokenizer="",
                    model_tag="x",
                    max_model_len=0,
                    additional_config=None,
                )
                apply_launch_config_to_vllm_args(vllm_args, cfg_tq_on)
                self.assertEqual(
                    vllm_args.additional_config,
                    {"turboquant": True, "k_quant": "q4_0"},
                )

                os.environ["VLLM_LMSTUDIO_TURBOQUANT"] = "0"
                cfg_off = translate_serve_args(args_128k, unk_128k)
                self.assertIsNone(cfg_off.additional_config)
            finally:
                for k, v in (
                    ("VLLM_LMSTUDIO_TURBOQUANT", old_tq),
                    ("VLLM_LMSTUDIO_TURBOQUANT_K_QUANT", old_kq),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

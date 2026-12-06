#!/usr/bin/env python3
"""Unified API runner supporting debug mode and standard (non-debug) mode."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
CPU_LAUNCH_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "OPENCV_OPENCL_DEVICE": "disabled",
    "ENABLE_GPU": "false",
    "ONNX_PROVIDERS": "CPUExecutionProvider",
}


def resolve_python_executable() -> str:
    """Prefer the project's .venv interpreter when invoked with system Python."""
    if sys.prefix == sys.base_prefix and VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def build_launch_spec(
    *,
    debug: bool,
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool | None = None,
    app_env: str | None = None,
    log_level: str | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the uvicorn command and environment variables for debug or non-debug execution."""
    if debug and app_env == "production":
        raise ValueError("Debug mode cannot be combined with --app-env production.")

    env = dict(os.environ if base_env is None else base_env)
    env.update(CPU_LAUNCH_ENV)
    src_path = str(ROOT / "src")
    existing_py_path = env.get("PYTHONPATH", "")
    if src_path not in existing_py_path.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_py_path}" if existing_py_path else src_path

    use_reload = debug if reload is None else reload
    if debug:
        env["DEBUG"] = "true"
        env["APP_ENV"] = app_env or "development"
        env["LOG_LEVEL"] = log_level or env.get("LOG_LEVEL") or "DEBUG"
    else:
        env["DEBUG"] = "false"
        if app_env:
            env["APP_ENV"] = app_env
        if log_level:
            env["LOG_LEVEL"] = log_level

    cmd = [
        resolve_python_executable(),
        "-m",
        "uvicorn",
        "id_verification.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if use_reload:
        cmd.extend(["--reload", "--reload-dir", str(ROOT / "src")])

    return cmd, env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse runner CLI options."""
    parser = argparse.ArgumentParser(
        description="Run the Iranian National ID Verification API in debug or non-debug mode."
    )
    parser.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable debug mode (auto-fills Swagger x-api-key, authorization, x-request-id and enables reload).",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--reload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable uvicorn auto-reload (defaults to enabled in --debug, disabled otherwise).",
    )
    parser.add_argument(
        "--app-env",
        choices=["development", "staging", "production"],
        default=None,
        help="Override APP_ENV for the server process.",
    )
    parser.add_argument("--log-level", default=None, help="Override LOG_LEVEL (e.g. DEBUG, INFO).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Launch uvicorn with the requested debug/non-debug profile."""
    args = parse_args(argv)
    try:
        cmd, env = build_launch_spec(
            debug=args.debug,
            host=args.host,
            port=args.port,
            reload=args.reload,
            app_env=args.app_env,
            log_level=args.log_level,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    display_host = "localhost" if args.host in {"0.0.0.0", "::"} else args.host
    effective_env = env.get("APP_ENV", "development")
    mode_label = "DEBUG" if args.debug else "WITHOUT DEBUG"
    print(f"Starting API server [{mode_label}] on http://{args.host}:{args.port} (APP_ENV={effective_env})")
    if effective_env != "production":
        print(f"Swagger UI: http://{display_host}:{args.port}/docs")
        if args.debug:
            print("Swagger debug auto-fill: ENABLED (x-api-key, authorization, x-request-id)")
        else:
            print("Swagger debug auto-fill: DISABLED")

    try:
        completed = subprocess.run(cmd, env=env, cwd=ROOT, check=False)
        return completed.returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())


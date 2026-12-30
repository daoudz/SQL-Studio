"""Verify and publish the MicroSQL-LM Gradio Demo Space to Hugging Face Hub.

Prepares & validates ``deploy/hf_space/`` for ``daoud88/microsql-lm-demo``
(Gradio SDK, CPU Basic, pure-NumPy ``MicroSQLClient.from_hub`` hybrid runtime).

Usage:
    # Local verification only (no network / no Hub upload)
    python scripts/publish_hf_space.py --verify-only

    # Publish Space once approved (requires Hugging Face write token)
    py -3.12 scripts/publish_hf_space.py --repo-id daoud88/microsql-lm-demo
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from micro_llm.sdk import MicroSQLClient  # noqa: E402

DEFAULT_SPACE_REPO_ID = "daoud88/microsql-lm-demo"
DEFAULT_SPACE_DIR = REPO_ROOT / "deploy" / "hf_space"
DEFAULT_MODEL_DIR = REPO_ROOT / "models"
REQUIRED_SPACE_FILES = ("README.md", "requirements.txt", "app.py")
REQUIRED_PACKAGES = ("gradio", "numpy", "huggingface_hub")
FORBIDDEN_PACKAGES = ("torch", "fastapi", "uvicorn")


def _parse_req_names(req_text: str) -> list[str]:
    names: list[str] = []
    for raw in req_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if m:
            names.append(m.group(1).lower().replace("-", "_"))
    return names


def _load_space_module(app_path: Path) -> Any:
    prev = os.environ.get("MICROSQL_SPACE_NO_AUTO_INIT")
    prev_bytecode = sys.dont_write_bytecode
    os.environ["MICROSQL_SPACE_NO_AUTO_INIT"] = "1"
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("microsql_hf_space_app", app_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {app_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev_bytecode
        if prev is None:
            os.environ.pop("MICROSQL_SPACE_NO_AUTO_INIT", None)
        else:
            os.environ["MICROSQL_SPACE_NO_AUTO_INIT"] = prev


def verify_hf_space(
    space_dir: Path = DEFAULT_SPACE_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Validate Space files, YAML frontmatter, requirements, and local SQL smoke run."""
    errors: list[str] = []
    smoke: dict[str, Any] = {}

    if not space_dir.is_dir():
        return {
            "valid": False,
            "space_dir": str(space_dir),
            "errors": [f"Space directory does not exist: {space_dir}"],
        }

    for fname in REQUIRED_SPACE_FILES:
        if not (space_dir / fname).is_file():
            errors.append(f"Missing required Space file: {fname}")

    # 1. Validate Space README YAML frontmatter
    readme_path = space_dir / "README.md"
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8")
        if "MicroSQl-LLM" in readme_text:
            errors.append("Space README.md still contains legacy typo 'MicroSQl-LLM'.")
        if not readme_text.startswith("---\n") or "\n---\n" not in readme_text[4:]:
            errors.append("Space README.md missing YAML frontmatter delimiters.")
        else:
            fm_raw = readme_text[4:].split("\n---\n", 1)[0]
            try:
                import yaml

                fm = yaml.safe_load(fm_raw)
                if not isinstance(fm, dict):
                    errors.append("Space README.md YAML frontmatter did not parse to a mapping.")
                else:
                    if fm.get("sdk") != "gradio":
                        errors.append(f"Space README.md must declare sdk: gradio (got {fm.get('sdk')!r}).")
                    if fm.get("app_file") != "app.py":
                        errors.append(f"Space README.md must declare app_file: app.py (got {fm.get('app_file')!r}).")
                    if fm.get("license") != "apache-2.0":
                        errors.append(f"Space README.md must declare license: apache-2.0 (got {fm.get('license')!r}).")
                    if fm.get("suggested_hardware") != "cpu-basic":
                        errors.append("Space README.md should declare suggested_hardware: cpu-basic.")
                    models = fm.get("models") or []
                    if "daoud88/MicroSQL-LLM" not in models:
                        errors.append("Space README.md frontmatter 'models' must include 'daoud88/MicroSQL-LLM'.")
                    short_desc = str(fm.get("short_description") or "")
                    if len(short_desc) > 60:
                        errors.append(f"Space short_description exceeds 60 chars ({len(short_desc)} chars).")
            except Exception as exc:
                errors.append(f"Space README.md YAML parse failed: {exc}")

    # 2. Validate requirements.txt
    req_path = space_dir / "requirements.txt"
    parsed_pkgs: list[str] = []
    if req_path.is_file():
        parsed_pkgs = _parse_req_names(req_path.read_text(encoding="utf-8"))
        for req in REQUIRED_PACKAGES:
            if req not in parsed_pkgs:
                errors.append(f"Space requirements.txt missing required package: {req}")
        for bad in FORBIDDEN_PACKAGES:
            if bad in parsed_pkgs:
                errors.append(f"Space requirements.txt must not require heavy package: {bad}")

    # 3. Validate forbidden files
    file_count = 0
    for f in space_dir.rglob("*"):
        if not f.is_file():
            continue
        file_count += 1
        if f.suffix in (".pyc", ".pyo", ".db") or "__pycache__" in f.parts or f.name == ".vault.key":
            errors.append(f"Forbidden file in Space directory: {f}")

    # 4. Syntax check & local hybrid smoke execution of app.py
    app_path = space_dir / "app.py"
    if app_path.is_file():
        src = app_path.read_text(encoding="utf-8")
        try:
            ast.parse(src, filename=str(app_path))
        except SyntaxError as exc:
            errors.append(f"Syntax error in app.py: {exc}")
        if "MicroSQLClient.from_hub" not in src:
            errors.append("app.py must load MicroSQLClient.from_hub(...).")
        if "snapshot_download" not in src:
            errors.append("app.py must bootstrap micro_llm/sql_engine via snapshot_download for standalone HF Spaces.")
        if "MicroSQl-LLM" in src:
            errors.append("app.py still contains legacy typo 'MicroSQl-LLM'.")

        if not errors:
            try:
                mod = _load_space_module(app_path)
                local_client = MicroSQLClient(model_dir=model_dir, mode="hybrid")
                sql_out, validity_out, latency_out = mod.run_task(
                    dialect="mssql",
                    task="generate",
                    prompt="Top 5 completed orders by total amount, highest first",
                    schema_text="orders(order_id,customer_id,status,total_amount,order_date)",
                    client=local_client,
                )
                smoke = {
                    "sql": sql_out,
                    "validity": validity_out,
                    "latency": latency_out,
                }
                if not sql_out.upper().startswith(("SELECT", "WITH")):
                    errors.append(f"Space smoke run did not return SQL: {sql_out!r}")
                if "Status: VALID" not in validity_out:
                    errors.append(f"Space smoke run validity check failed: {validity_out!r}")
                if "ms" not in latency_out:
                    errors.append(f"Space smoke run missing latency output: {latency_out!r}")
            except Exception as exc:
                errors.append(f"Space smoke execution failed: {exc}")

    return {
        "valid": len(errors) == 0,
        "space_dir": str(space_dir),
        "file_count": file_count,
        "requirements": parsed_pkgs,
        "smoke": smoke,
        "errors": errors,
    }


def upload_space_to_hub(
    repo_id: str,
    space_dir: Path,
    token: str | None,
    *,
    private: bool = False,
) -> int:
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        print("ERROR: huggingface_hub is not installed in this Python interpreter.", file=sys.stderr)
        print("Run with: py -3.12 scripts/publish_hf_space.py --repo-id " + repo_id, file=sys.stderr)
        return 1

    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    if not resolved_token:
        print(
            "AUTH_REQUIRED: No Hugging Face token found.\n"
            "Authenticate using a Write token from https://huggingface.co/settings/tokens:\n"
            "  py -3.12 -m huggingface_hub.commands.huggingface_cli login\n"
            "Or pass HF_TOKEN in the environment:\n"
            f'  $env:HF_TOKEN="hf_..."; py -3.12 scripts/publish_hf_space.py --repo-id {repo_id}',
            file=sys.stderr,
        )
        return 2

    api = HfApi(token=resolved_token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(space_dir),
        repo_type="space",
        ignore_patterns=["**/__pycache__/**", "*.pyc", "*.pyo"],
        commit_message="Publish MicroSQL-LM-4.0M-INT8-v2 Gradio demo Space",
    )
    info = api.space_info(repo_id=repo_id)
    print(
        json.dumps(
            {
                "uploaded": True,
                "repo_id": info.id,
                "sha": info.sha,
                "private": info.private,
                "url": f"https://huggingface.co/spaces/{info.id}",
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and publish the MicroSQL-LM Gradio Space.")
    parser.add_argument("--repo-id", default=DEFAULT_SPACE_REPO_ID, help="Hugging Face Space repo ID")
    parser.add_argument("--space-dir", default=str(DEFAULT_SPACE_DIR), help="Local Space directory")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Local model directory for smoke test")
    parser.add_argument("--verify-only", action="store_true", help="Verify Space locally without uploading")
    parser.add_argument("--private", action="store_true", help="Create Space as private on Hub")
    parser.add_argument("--token", default=None, help="Explicit Hugging Face write token (optional)")
    args = parser.parse_args(argv)

    space_dir = Path(args.space_dir)
    report = verify_hf_space(space_dir=space_dir, model_dir=Path(args.model_dir))
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        return 1
    if args.verify_only:
        return 0
    return upload_space_to_hub(args.repo_id, space_dir, args.token, private=args.private)


if __name__ == "__main__":
    raise SystemExit(main())

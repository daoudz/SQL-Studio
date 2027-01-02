"""Standalone Pure-NumPy Python SDK and CLI for MicroSQL-LM.

Zero PyTorch and zero FastAPI required. External Python projects can load
``models/`` directly and run SQL generation, understanding, review,
optimization, dialect translation, validation, and neural telemetry analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from micro_llm.hard_mining import HardExampleLogger
from micro_llm.inference import MicroSQLInferenceEngine

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _format_schema_hint(schema_tables: dict[str, list[str]] | None, max_tables: int = 3, max_cols: int = 6) -> str:
    if not schema_tables:
        return ""
    parts: list[str] = []
    for tbl, cols in list(schema_tables.items())[:max_tables]:
        short = tbl.split(".")[-1]
        parts.append(f"{short}({','.join(cols[:max_cols])})")
    return ";".join(parts)


class MicroSQLClient:
    """Standalone client for MicroSQL-LM backed by pure-NumPy INT8 inference.

    Args:
        model_dir: Directory containing ``config.json``, ``tokenizer.json``,
            and ``micro_sql_llm.npz``. Defaults to the repository ``models/`` dir.
        mode: ``"hybrid"`` (default) combines neural inference with the
            deterministic SQL AST engine when ``sql_engine`` is available;
            ``"neural"`` uses only the pure-NumPy Transformer weights with zero
            dependencies beyond ``numpy``.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        mode: str = "hybrid",
        hard_mining_log: str | Path | None = None,
    ) -> None:
        if mode not in ("hybrid", "neural"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'hybrid' or 'neural'.")
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self._service: Any | None = None
        self.hard_miner = HardExampleLogger(hard_mining_log)

        if mode == "hybrid":
            try:
                from micro_llm.service import MicroSQLLLMService

                self._service = MicroSQLLLMService(model_dir=self.model_dir, hard_mining_log=hard_mining_log)
                self.engine = self._service.engine
                self.mode = "hybrid"
                return
            except ImportError:
                pass

        self.engine = MicroSQLInferenceEngine.load(self.model_dir)
        self.mode = "neural"

    def log_correction(
        self,
        *,
        question: str,
        dialect: str,
        schema_tables: dict[str, list[str]] | None,
        failed_sql: str,
        corrected_sql: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Record an explicit user SQL correction when opt-in local hard mining is enabled."""
        if self._service is not None:
            return self._service.log_correction(
                question=question,
                dialect=dialect,
                schema_tables=schema_tables,
                failed_sql=failed_sql,
                corrected_sql=corrected_sql,
                metadata=metadata,
            )
        return self.hard_miner.log_user_correction(
            dialect=dialect,
            question=question,
            schema_tables=schema_tables,
            failed_sql=failed_sql,
            corrected_sql=corrected_sql,
            metadata=metadata,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path | None = None, mode: str = "hybrid") -> MicroSQLClient:
        """Convenience alias matching standard ML SDK conventions."""
        return cls(model_dir=model_dir, mode=mode)

    @classmethod
    def from_hub(
        cls,
        repo_id: str = "daoud88/MicroSQL-LLM",
        mode: str = "hybrid",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
    ) -> MicroSQLClient:
        """Download MicroSQL-LM weights from Hugging Face Hub and load in pure NumPy."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for from_hub(). Install it via: pip install huggingface_hub"
            ) from exc

        local_dir = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "micro_sql_llm.npz",
                "training_metrics.json",
                "models/*",
            ],
        )
        return cls(model_dir=local_dir, mode=mode)

    def model_info(self) -> dict[str, Any]:
        """Return model architecture, quantization footprint, and runtime metadata."""
        info = self.engine.model_info()
        info["sdk_mode"] = self.mode
        return info

    def analyze(self, sql: str) -> dict[str, Any]:
        """Run neural forward pass for dialect, risk flags, validity, and perplexity (with deterministic AST override in hybrid mode)."""
        if self._service is not None:
            res = self._service.analyze(sql.strip())
            res["sdk_mode"] = self.mode
            return res
        return self.engine.analyze_sequence(sql.strip())

    def complete(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run raw autoregressive KV-cached generation directly on the neural model."""
        return self.engine.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def generate(
        self,
        prompt: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int | None = None,
        catalog: Any | None = None,
        confidence_threshold: float = 0.55,
        allow_abstain: bool = True,
        max_repair_rounds: int = 2,
        constrained_decoding: bool | None = None,
    ) -> dict[str, Any]:
        """Generate dialect-specific SQL from a natural-language prompt."""
        if self._service is not None and temperature <= 1e-5:
            use_constrained = True if constrained_decoding is None else bool(constrained_decoding)
            result = self._service.generate(
                prompt=prompt,
                dialect=dialect,
                schema_tables=schema_tables,
                catalog=catalog,
                confidence_threshold=confidence_threshold,
                allow_abstain=allow_abstain,
                max_repair_rounds=max_repair_rounds,
                constrained_decoding=use_constrained,
            )
            result["sdk_mode"] = self.mode
            return result

        use_constrained = False if constrained_decoding is None else bool(constrained_decoding)
        decoder = None
        if use_constrained:
            from micro_llm.constrained_decoding import SQLConstrainedDecoder

            decoder = SQLConstrainedDecoder(
                self.engine.tokenizer,
                dialect=dialect,
                schema_tables=schema_tables,
            )
        schema_hint = _format_schema_hint(schema_tables)
        formatted = self.engine.tokenizer.format_prompt("generate", dialect, prompt.strip(), schema_hint=schema_hint)
        gen = self.engine.generate(
            formatted,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            constrained_decoder=decoder,
        )
        return {
            "dialect": dialect.lower(),
            "sql": gen["text"],
            "neural_candidate_sql": gen["text"],
            "used_neural_direct": True,
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": gen["dialect_probabilities"],
                "latency_ms": gen["latency_ms"],
                "generated_tokens": gen["generated_tokens"],
                "constrained_decoding": use_constrained,
                "constrained_steps": int(gen.get("constrained_steps", 0)),
            },
        }

    def understand(self, sql: str, dialect: str | None = None, max_new_tokens: int = 64) -> dict[str, Any]:
        """Explain a SQL query's structure, tables, clauses, and dialect."""
        if self._service is not None:
            result = self._service.understand(sql=sql, dialect=dialect)
            result["sdk_mode"] = self.mode
            return result

        analysis = self.engine.analyze_sequence(sql.strip())
        target_dialect = (dialect or analysis["predicted_dialect"]).lower()
        formatted = self.engine.tokenizer.format_prompt("understand", target_dialect, sql.strip())
        gen = self.engine.generate(formatted, max_new_tokens=max_new_tokens, temperature=0.0)
        return {
            "dialect": target_dialect,
            "summary": gen["text"],
            "neural_explanation": gen["text"],
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "predicted_dialect": analysis["predicted_dialect"],
                "dialect_probabilities": analysis["dialect_probabilities"],
                "perplexity": analysis["perplexity"],
                "latency_ms": round(analysis["latency_ms"] + gen["latency_ms"], 2),
                "generated_tokens": gen["generated_tokens"],
            },
        }

    def review(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        max_new_tokens: int = 56,
    ) -> dict[str, Any]:
        """Review SQL for anti-patterns, dialect risks, and validity signals."""
        if self._service is not None:
            result = self._service.review(sql=sql, dialect=dialect, schema_tables=schema_tables)
            result["sdk_mode"] = self.mode
            return result

        schema_hint = _format_schema_hint(schema_tables)
        analysis = self.engine.analyze_sequence(sql.strip())
        val_prompt = self.engine.tokenizer.format_prompt("validate", dialect, sql.strip(), schema_hint=schema_hint)
        val_analysis = self.engine.analyze_sequence(val_prompt)
        prompt = self.engine.tokenizer.format_prompt("review", dialect, sql.strip())
        gen = self.engine.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        return {
            "dialect": dialect.lower(),
            "neural_review_summary": gen["text"],
            "neural_risk_signals": analysis["issue_probabilities"],
            "neural_flagged_risks": analysis["flagged_issues"],
            "neural_validity_score": val_analysis["validity_probability"],
            "neural_predicted_valid": val_analysis["predicted_valid"],
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "predicted_dialect": analysis["predicted_dialect"],
                "dialect_probabilities": analysis["dialect_probabilities"],
                "perplexity": analysis["perplexity"],
                "latency_ms": round(analysis["latency_ms"] + val_analysis["latency_ms"] + gen["latency_ms"], 2),
                "generated_tokens": gen["generated_tokens"],
            },
        }

    def optimize(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        add_teradata_access_lock: bool = False,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        """Rewrite SQL into a cleaner, SARGable, dialect-idiomatic form."""
        if self._service is not None:
            result = self._service.optimize(
                sql=sql,
                dialect=dialect,
                schema_tables=schema_tables,
                add_teradata_access_lock=add_teradata_access_lock,
            )
            result["sdk_mode"] = self.mode
            return result

        schema_hint = _format_schema_hint(schema_tables)
        prompt = self.engine.tokenizer.format_prompt("optimize", dialect, sql.strip(), schema_hint=schema_hint)
        gen = self.engine.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        return {
            "dialect": dialect.lower(),
            "original_sql": sql,
            "optimized_sql": gen["text"],
            "neural_candidate_sql": gen["text"],
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": gen["dialect_probabilities"],
                "issue_probabilities": gen["issue_probabilities"],
                "latency_ms": gen["latency_ms"],
                "generated_tokens": gen["generated_tokens"],
            },
        }

    def translate(
        self,
        sql: str,
        source_dialect: str,
        target_dialect: str,
        max_new_tokens: int = 96,
    ) -> dict[str, Any]:
        """Translate SQL from ``source_dialect`` to ``target_dialect``."""
        if self._service is not None:
            result = self._service.translate(
                sql=sql,
                source_dialect=source_dialect,
                target_dialect=target_dialect,
            )
            result["sdk_mode"] = self.mode
            return result

        prompt = self.engine.tokenizer.format_prompt(
            "translate",
            target_dialect,
            f"[{source_dialect.lower()}->{target_dialect.lower()}] {sql.strip()}",
        )
        gen = self.engine.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        return {
            "source_dialect": source_dialect.lower(),
            "target_dialect": target_dialect.lower(),
            "translated_sql": gen["text"],
            "neural_candidate_sql": gen["text"],
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "dialect_probabilities": gen["dialect_probabilities"],
                "latency_ms": gen["latency_ms"],
                "generated_tokens": gen["generated_tokens"],
            },
        }

    def validate(
        self,
        sql: str,
        dialect: str = "mssql",
        schema_tables: dict[str, list[str]] | None = None,
        strict_schema: bool = False,
    ) -> dict[str, Any]:
        """Validate SQL syntax, dialect compatibility, and neural validity score."""
        if self._service is not None:
            result = self._service.validate(
                sql=sql,
                dialect=dialect,
                schema_tables=schema_tables,
                strict_schema=strict_schema,
            )
            result["sdk_mode"] = self.mode
            return result

        schema_hint = _format_schema_hint(schema_tables)
        val_prompt = self.engine.tokenizer.format_prompt("validate", dialect, sql.strip(), schema_hint=schema_hint)
        val_analysis = self.engine.analyze_sequence(val_prompt)
        return {
            "dialect": dialect.lower(),
            "valid": val_analysis["predicted_valid"],
            "neural_validity_score": val_analysis["validity_probability"],
            "neural_predicted_valid": val_analysis["predicted_valid"],
            "sdk_mode": self.mode,
            "neural_telemetry": {
                "model_name": self.engine.cfg.model_name,
                "validity_probability": val_analysis["validity_probability"],
                "predicted_valid": val_analysis["predicted_valid"],
                "latency_ms": val_analysis["latency_ms"],
            },
        }


def _parse_schema_arg(raw_schema: str | None) -> dict[str, list[str]] | None:
    if not raw_schema:
        return None
    text = raw_schema.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        return {str(k): [str(c) for c in v] for k, v in parsed.items()}
    # Compact form: "orders(order_id,total_amount,status);customers(customer_id,region)"
    schema: dict[str, list[str]] = {}
    for entry in text.split(";"):
        entry = entry.strip()
        if not entry or "(" not in entry or not entry.endswith(")"):
            continue
        tbl, cols_str = entry.split("(", 1)
        cols = [c.strip() for c in cols_str[:-1].split(",") if c.strip()]
        if tbl.strip() and cols:
            schema[tbl.strip()] = cols
    return schema or None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.sdk",
        description="Standalone Pure-NumPy CLI for MicroSQL-LM (generate, understand, review, optimize, translate, validate, analyze).",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Path to models/ directory")
    parser.add_argument("--hub", default=None, help="Hugging Face Hub repo ID (e.g. daoud88/MicroSQL-LLM)")
    parser.add_argument("--mode", choices=["hybrid", "neural"], default="hybrid", help="Inference mode (hybrid or pure neural)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print model architecture and quantization metadata")

    p_analyze = sub.add_parser("analyze", help="Classify SQL dialect, anti-pattern risks, validity, and perplexity")
    p_analyze.add_argument("--sql", required=True, help="SQL query to analyze")

    p_gen = sub.add_parser("generate", help="Generate SQL from natural language")
    p_gen.add_argument("--prompt", required=True, help="Natural language request")
    p_gen.add_argument("--dialect", default="mssql", help="Target dialect (oracle, teradata, mssql, mysql, sqlite)")
    p_gen.add_argument("--schema", default=None, help="Schema JSON or compact 'tbl(c1,c2);tbl2(c3)'")
    p_gen.add_argument("--max-tokens", type=int, default=96)
    p_gen.add_argument("--temperature", type=float, default=0.0)

    p_und = sub.add_parser("understand", help="Explain a SQL query")
    p_und.add_argument("--sql", required=True)
    p_und.add_argument("--dialect", default=None)

    p_rev = sub.add_parser("review", help="Review a SQL query for risks and anti-patterns")
    p_rev.add_argument("--sql", required=True)
    p_rev.add_argument("--dialect", default="mssql")
    p_rev.add_argument("--schema", default=None)

    p_opt = sub.add_parser("optimize", help="Optimize a SQL query")
    p_opt.add_argument("--sql", required=True)
    p_opt.add_argument("--dialect", default="mssql")
    p_opt.add_argument("--schema", default=None)
    p_opt.add_argument("--teradata-access-lock", action="store_true")

    p_tr = sub.add_parser("translate", help="Translate SQL between dialects")
    p_tr.add_argument("--sql", required=True)
    p_tr.add_argument("--source", required=True, help="Source dialect")
    p_tr.add_argument("--target", required=True, help="Target dialect")

    p_val = sub.add_parser("validate", help="Validate SQL against dialect rules and neural validity head")
    p_val.add_argument("--sql", required=True)
    p_val.add_argument("--dialect", default="mssql")
    p_val.add_argument("--schema", default=None)

    p_comp = sub.add_parser("complete", help="Raw neural completion for a custom prompt")
    p_comp.add_argument("--prompt", required=True)
    p_comp.add_argument("--max-tokens", type=int, default=96)
    p_comp.add_argument("--temperature", type=float, default=0.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.hub:
        client = MicroSQLClient.from_hub(args.hub, mode=args.mode)
    else:
        client = MicroSQLClient(model_dir=args.model_dir, mode=args.mode)

    if args.command == "info":
        result = client.model_info()
    elif args.command == "analyze":
        result = client.analyze(args.sql)
    elif args.command == "generate":
        result = client.generate(
            prompt=args.prompt,
            dialect=args.dialect,
            schema_tables=_parse_schema_arg(args.schema),
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
        )
    elif args.command == "understand":
        result = client.understand(sql=args.sql, dialect=args.dialect)
    elif args.command == "review":
        result = client.review(sql=args.sql, dialect=args.dialect, schema_tables=_parse_schema_arg(args.schema))
    elif args.command == "optimize":
        result = client.optimize(
            sql=args.sql,
            dialect=args.dialect,
            schema_tables=_parse_schema_arg(args.schema),
            add_teradata_access_lock=args.teradata_access_lock,
        )
    elif args.command == "translate":
        result = client.translate(sql=args.sql, source_dialect=args.source, target_dialect=args.target)
    elif args.command == "validate":
        result = client.validate(sql=args.sql, dialect=args.dialect, schema_tables=_parse_schema_arg(args.schema))
    elif args.command == "complete":
        result = client.complete(prompt=args.prompt, max_new_tokens=args.max_tokens, temperature=args.temperature)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        if args.command == "generate":
            print(result["sql"])
        elif args.command == "optimize":
            print(result["optimized_sql"])
        elif args.command == "translate":
            print(result["translated_sql"])
        elif args.command == "complete":
            print(result["text"])
        else:
            print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

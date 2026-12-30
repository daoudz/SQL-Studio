"""Unit and integration tests for torch-free micro_llm.evaluate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from micro_llm.evaluate import (
    _binary_macro_f1,
    _slice_cv_stratified,
    evaluate_baseline_checkpoint,
    evaluate_heldout_benchmark,
    evaluate_model,
    load_benchmark,
    main as evaluate_main,
)
from micro_llm.inference import MicroSQLInferenceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
FROZEN_EVAL_PATH = REPO_ROOT / "data" / "hf_cache" / "frozen_eval.json"
TRAINING_METRICS_PATH = MODELS_DIR / "training_metrics.json"


def test_evaluate_module_imports_and_runs_without_torch_or_fastapi() -> None:
    """Verify micro_llm.evaluate imports and executes CLI evaluation when torch and fastapi are blocked."""
    code = f"""
import io
import json
import sys
from contextlib import redirect_stdout

class _BlockDeps:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in {{"torch", "fastapi", "uvicorn", "pydantic"}}:
            raise ModuleNotFoundError(f"Blocked optional dependency: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockDeps())

import micro_llm.evaluate as ev
assert "torch" not in sys.modules
assert "fastapi" not in sys.modules
assert callable(ev.evaluate_model)
assert callable(ev.evaluate_heldout_benchmark)
assert callable(ev.evaluate_baseline_checkpoint)

buf = io.StringIO()
with redirect_stdout(buf):
    rc = ev.main([
        "--bench", {str(FROZEN_EVAL_PATH)!r},
        "--model-dir", {str(MODELS_DIR)!r},
        "--limit", "1",
    ])
assert rc == 0
parsed = json.loads(buf.getvalue())
assert parsed["generate_eval_count"] == 1
assert parsed["classify_validate_eval_count"] == 1
assert "torch" not in sys.modules
assert "fastapi" not in sys.modules
print("TORCH_FREE_EXEC_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TORCH_FREE_EXEC_OK" in proc.stdout


def test_train_reexports_evaluate_functions() -> None:
    """Verify micro_llm.train re-exports the exact functions moved to micro_llm.evaluate."""
    import ast
    import importlib.util

    tree = ast.parse((REPO_ROOT / "micro_llm" / "train.py").read_text(encoding="utf-8"))
    imported_from_evaluate: set[str] = set()
    defined_locally: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "micro_llm.evaluate":
            imported_from_evaluate.update(alias.name for alias in node.names)
        elif isinstance(node, ast.FunctionDef):
            defined_locally.add(node.name)

    required = {"evaluate_model", "evaluate_heldout_benchmark", "evaluate_baseline_checkpoint"}
    assert required <= imported_from_evaluate
    assert required.isdisjoint(defined_locally)

    if importlib.util.find_spec("torch") is not None:
        import micro_llm.train as train_mod

        assert train_mod.evaluate_model is evaluate_model
        assert train_mod.evaluate_heldout_benchmark is evaluate_heldout_benchmark
        assert train_mod.evaluate_baseline_checkpoint is evaluate_baseline_checkpoint


def test_binary_macro_f1_edge_cases() -> None:
    assert _binary_macro_f1([], []) == 0.0
    assert _binary_macro_f1([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0
    assert _binary_macro_f1([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0
    # Majority-class predictor on balanced binary labels gets 0.3333...
    assert round(_binary_macro_f1([0, 0, 1, 1], [1, 1, 1, 1]), 4) == 0.3333


def test_load_benchmark_error_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_benchmark(tmp_path / "missing.json")

    bad_obj = tmp_path / "bad_obj.json"
    bad_obj.write_text(json.dumps({"only_one": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="generate_samples"):
        load_benchmark(bad_obj)

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_benchmark(bad_json)

    bad_types = tmp_path / "bad_types.json"
    bad_types.write_text(
        json.dumps({"generate_samples": {}, "classify_validate_samples": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be lists"):
        load_benchmark(bad_types)


def test_slice_cv_stratified_edge_cases() -> None:
    cv = (
        [{"kind": "raw_dialect_issue", "i": i} for i in range(5)]
        + [{"kind": "raw_validity", "i": i} for i in range(5)]
        + [{"kind": "conditioned_validate", "i": i} for i in range(5)]
    )
    # Limit larger than length returns full list
    assert len(_slice_cv_stratified(cv, 20)) == 15
    # Limit == 1 returns first sample
    assert _slice_cv_stratified(cv, 1) == [{"kind": "raw_dialect_issue", "i": 0}]
    # Limit == 7 distributes 3, 2, 2 across the 3 kinds deterministically
    sliced = _slice_cv_stratified(cv, 7)
    assert len(sliced) == 7
    kinds = [s["kind"] for s in sliced]
    assert kinds.count("raw_dialect_issue") == 3
    assert kinds.count("raw_validity") == 2
    assert kinds.count("conditioned_validate") == 2


def test_evaluate_heldout_benchmark_empty_and_invalid_limit() -> None:
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    empty_bench = {"generate_samples": [], "classify_validate_samples": []}
    res = evaluate_heldout_benchmark(engine, empty_bench)
    assert res["generate_eval_count"] == 0
    assert res["classify_validate_eval_count"] == 0
    assert res["validity_accuracy"] is None
    assert res["raw_validity_accuracy"] is None
    assert res["conditioned_validate_accuracy"] is None

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_heldout_benchmark(engine, empty_bench, limit=0)
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_heldout_benchmark(engine, empty_bench, limit=-5)
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_heldout_benchmark(engine, empty_bench, limit=True)


def test_evaluate_heldout_benchmark_keys_match_training_metrics() -> None:
    bench = load_benchmark(FROZEN_EVAL_PATH)
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    res = evaluate_heldout_benchmark(engine, bench, limit=6)

    expected_keys = list(json.loads(TRAINING_METRICS_PATH.read_text(encoding="utf-8"))["heldout_benchmark"].keys())
    assert list(res.keys()) == expected_keys
    assert res["model_name"] == "MicroSQL-LM-4.0M-INT8-v2"
    assert res["generate_eval_count"] == 6
    assert res["classify_validate_eval_count"] == 6
    assert res["validity_head_present"] is True
    assert res["validity_accuracy"] is not None
    assert res["raw_validity_accuracy"] is not None
    assert res["conditioned_validate_accuracy"] is not None


def test_evaluate_heldout_benchmark_partial_validity_and_no_validity_head() -> None:
    bench = load_benchmark(FROZEN_EVAL_PATH)
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)

    # Partial validity slice: raw_validity present, conditioned_validate absent
    raw_only_cv = [s for s in bench["classify_validate_samples"] if s["kind"] == "raw_validity"][:2]
    res_partial = evaluate_heldout_benchmark(
        engine,
        {"generate_samples": [], "classify_validate_samples": raw_only_cv},
    )
    assert res_partial["raw_validity_accuracy"] is not None
    assert res_partial["conditioned_validate_accuracy"] is None

    # Model without validity head -> all validity metrics None
    orig_w = engine.w.pop("validity_head.weight")
    orig_b = engine.w.pop("validity_head.bias")
    try:
        res_no_head = evaluate_heldout_benchmark(
            engine,
            {"generate_samples": [], "classify_validate_samples": raw_only_cv},
        )
        assert res_no_head["validity_head_present"] is False
        assert res_no_head["validity_accuracy"] is None
        assert res_no_head["validity_f1"] is None
        assert res_no_head["raw_validity_accuracy"] is None
        assert res_no_head["conditioned_validate_accuracy"] is None
    finally:
        engine.w["validity_head.weight"] = orig_w
        engine.w["validity_head.bias"] = orig_b


def test_evaluate_baseline_checkpoint_uses_frozen_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = load_benchmark(FROZEN_EVAL_PATH)
    mini_bench = {
        "generate_samples": bench["generate_samples"][:2],
        "classify_validate_samples": _slice_cv_stratified(bench["classify_validate_samples"], 3),
    }
    (tmp_path / "frozen_eval.json").write_text(json.dumps(mini_bench), encoding="utf-8")
    out_file = tmp_path / "nested" / "out_eval.json"

    res = evaluate_baseline_checkpoint(model_dir=MODELS_DIR, cache_dir=tmp_path, output_path=out_file)
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved == res
    assert saved["generate_eval_count"] == 2
    assert saved["classify_validate_eval_count"] == 3

    # Fallback path when frozen_eval.json does not exist in cache_dir
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    called_with: list[Path] = []

    def _fake_builder(cache_dir: str | Path) -> dict[str, object]:
        called_with.append(Path(cache_dir))
        return mini_bench

    import micro_llm.public_datasets as pub_ds

    monkeypatch.setattr(pub_ds, "build_frozen_heldout_benchmark", _fake_builder)
    fallback_out = tmp_path / "fallback" / "baseline_eval.json"
    res_fb = evaluate_baseline_checkpoint(model_dir=MODELS_DIR, cache_dir=empty_cache, output_path=fallback_out)
    assert called_with == [empty_cache]
    assert fallback_out.is_file()
    assert json.loads(fallback_out.read_text(encoding="utf-8")) == res_fb


def test_evaluate_cli_with_limit_and_output(tmp_path: Path) -> None:
    out_file = tmp_path / "cli_eval.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "micro_llm.evaluate",
            "--bench",
            str(FROZEN_EVAL_PATH),
            "--model-dir",
            str(MODELS_DIR),
            "--limit",
            "3",
            "--output",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    expected_keys = list(json.loads(TRAINING_METRICS_PATH.read_text(encoding="utf-8"))["heldout_benchmark"].keys())
    assert list(parsed.keys()) == expected_keys
    assert parsed["generate_eval_count"] == 3
    assert parsed["classify_validate_eval_count"] == 3
    assert json.loads(out_file.read_text(encoding="utf-8")) == parsed

    # --limit 1 and --limit 2 handle absent validity sub-splits cleanly as None
    for lim, expect_raw_none, expect_cond_none in ((1, True, True), (2, False, True)):
        p_lim = subprocess.run(
            [
                sys.executable,
                "-m",
                "micro_llm.evaluate",
                "--bench",
                str(FROZEN_EVAL_PATH),
                "--model-dir",
                str(MODELS_DIR),
                "--limit",
                str(lim),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        d_lim = json.loads(p_lim.stdout)
        assert (d_lim["raw_validity_accuracy"] is None) is expect_raw_none
        assert (d_lim["conditioned_validate_accuracy"] is None) is expect_cond_none

    # Default --bench and --model-dir resolve from package root even when CWD is elsewhere
    p_default = subprocess.run(
        [sys.executable, "-m", "micro_llm.evaluate", "--limit", "1"],
        cwd=str(tmp_path),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_default.stdout)["generate_eval_count"] == 1

    # Missing model dir raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        evaluate_main(["--bench", str(FROZEN_EVAL_PATH), "--model-dir", str(tmp_path / "no_such_model")])

    # Invalid --limit exits with argparse error code 2
    with pytest.raises(SystemExit) as exc_info:
        evaluate_main(["--bench", str(FROZEN_EVAL_PATH), "--model-dir", str(MODELS_DIR), "--limit", "0"])
    assert exc_info.value.code == 2


def test_evaluate_model_with_torch_training_objects() -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    from micro_llm.config import ISSUE_LABELS, MicroSQLConfig
    from micro_llm.dataset import SQLTrainingSample
    from micro_llm.model_torch import MicroSQLTransformerTorch
    from micro_llm.tokenizer import MicroSQLTokenizer
    from micro_llm.train import SQLTorchDataset, _make_collate_fn

    tokenizer = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")
    cfg = MicroSQLConfig(
        model_name="tiny-eval-test",
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        has_validity_head=True,
    )
    model = MicroSQLTransformerTorch(cfg)
    samples = [
        SQLTrainingSample(
            task="generate",
            dialect="sqlite",
            prompt_text=tokenizer.format_prompt("generate", "sqlite", "list orders", schema_hint="orders(id,amt)"),
            target_text="SELECT id, amt FROM orders",
            dialect_id=4,
            issue_labels=[0.0] * len(ISSUE_LABELS),
            source_sql="SELECT id, amt FROM orders",
            supervise_dialect_issue=False,
            validity_label=None,
        ),
        SQLTrainingSample(
            task="classify",
            dialect="oracle",
            prompt_text="SELECT * FROM orders WHERE ROWNUM <= 5",
            target_text="",
            dialect_id=0,
            issue_labels=[1.0] + [0.0] * (len(ISSUE_LABELS) - 1),
            source_sql="SELECT * FROM orders WHERE ROWNUM <= 5",
            supervise_dialect_issue=True,
            validity_label=1.0,
        ),
    ]
    ds = SQLTorchDataset(samples, tokenizer, max_seq_len=cfg.max_seq_len)
    loader = DataLoader(ds, batch_size=2, collate_fn=_make_collate_fn(tokenizer.pad_id))
    stats = evaluate_model(model, loader, torch.device("cpu"))
    assert "val_lm_loss" in stats
    assert "val_generate_completion_perplexity" in stats
    assert "val_validity_accuracy" in stats
    assert 0.0 <= stats["val_raw_dialect_accuracy"] <= 1.0

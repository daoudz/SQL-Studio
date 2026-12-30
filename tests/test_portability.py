"""Tests for MicroSQL-LM Portability: Standalone SDK, CLI, OpenAI-Compatible API, and GGUF v3 Export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.routes.openai_compat import create_openai_app
from micro_llm.config import MicroSQLConfig
from micro_llm.export_gguf import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    GGUF_MAGIC,
    GGUF_VERSION,
    dequantize_q8_0,
    export_to_gguf,
    inspect_gguf,
    permute_rope_qk_weight,
    quantize_q8_0,
    verify_gguf,
    write_ollama_modelfile,
)
from micro_llm.inference import _apply_rope, _precompute_rope
from micro_llm.sdk import MicroSQLClient
from micro_llm.sdk import main as sdk_main

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
DEPLOY_MODELFILE = REPO_ROOT / "deploy" / "Modelfile"


def test_sdk_hybrid_and_neural_modes() -> None:
    hybrid = MicroSQLClient(model_dir=MODELS_DIR, mode="hybrid")
    info = hybrid.model_info()
    assert info["sdk_mode"] == "hybrid"
    assert info["parameters"] > 0
    assert info["inference_runtime"].startswith("Pure NumPy")

    # Hybrid operations across dialects
    gen_ora = hybrid.generate("top 5 completed orders in 2025", dialect="oracle")
    assert gen_ora["dialect"] == "oracle"
    assert "FETCH FIRST 5 ROWS ONLY" in gen_ora["sql"].upper()
    assert gen_ora["validation"]["valid"] is True

    gen_td = hybrid.generate("top 3 orders by total_amount", dialect="teradata")
    assert gen_td["dialect"] == "teradata"
    assert "TOP 3" in gen_td["sql"].upper()

    und = hybrid.understand("SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED'", dialect="mssql")
    assert und["statement_type"] == "SELECT"
    assert "neural_explanation" in und

    rev = hybrid.review("SELECT * FROM orders WHERE YEAR(order_date) = 2025", dialect="mssql")
    assert rev["finding_count"] >= 2
    assert "neural_risk_signals" in rev

    opt = hybrid.optimize("SELECT * FROM orders WHERE YEAR(order_date) = 2025", dialect="mssql")
    assert "2025-01-01" in opt["optimized_sql"]

    tr = hybrid.translate("SELECT TOP (5) order_id FROM orders", source_dialect="mssql", target_dialect="oracle")
    assert "FETCH FIRST 5 ROWS ONLY" in tr["translated_sql"].upper()

    val_ok = hybrid.validate("SELECT order_id FROM orders FETCH FIRST 5 ROWS ONLY", dialect="oracle")
    assert val_ok["valid"] is True
    assert val_ok["neural_validity_score"] is not None

    val_bad = hybrid.validate("SELECT order_id FROM orders LIMIT 5", dialect="oracle")
    assert val_bad["valid"] is False

    ana = hybrid.analyze("SELECT TOP 5 order_id FROM orders WITH (NOLOCK)")
    assert ana["predicted_dialect"] in ("oracle", "teradata", "mssql", "mysql", "sqlite")
    assert ana["token_count"] >= 4
    assert ana["perplexity"] >= 1.0

    comp = hybrid.complete("<|task:generate|><|dialect:mysql|><|in|>top 5 orders<|out|>", max_new_tokens=32)
    assert isinstance(comp["text"], str)
    assert comp["generated_tokens"] >= 1

    # Pure neural mode (zero sql_engine / PyTorch / FastAPI dependency)
    neural = MicroSQLClient.from_pretrained(MODELS_DIR, mode="neural")
    assert neural.model_info()["sdk_mode"] == "neural"
    assert neural._service is None
    assert "sql" in neural.generate("top 5 orders", dialect="mysql", max_new_tokens=32)
    assert "neural_explanation" in neural.understand("SELECT order_id FROM orders", max_new_tokens=24)
    assert "neural_risk_signals" in neural.review("SELECT * FROM orders", dialect="mssql", max_new_tokens=24)
    assert "optimized_sql" in neural.optimize("SELECT * FROM orders", dialect="mssql", max_new_tokens=24)
    assert "translated_sql" in neural.translate("SELECT TOP 5 order_id FROM orders", "mssql", "oracle", max_new_tokens=24)
    assert "neural_validity_score" in neural.validate("SELECT order_id FROM orders", dialect="oracle")

    with pytest.raises(ValueError):
        MicroSQLClient(model_dir=MODELS_DIR, mode="invalid")


def test_sdk_cli_commands(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = sdk_main(["--model-dir", str(MODELS_DIR), "--json", "info"])
    assert rc_info == 0
    info_payload = json.loads(capsys.readouterr().out)
    assert "model_name" in info_payload

    rc_gen = sdk_main(
        [
            "--model-dir",
            str(MODELS_DIR),
            "--json",
            "generate",
            "--dialect",
            "oracle",
            "--prompt",
            "top 5 completed orders in 2025",
        ]
    )
    assert rc_gen == 0
    gen_payload = json.loads(capsys.readouterr().out)
    assert "FETCH FIRST 5 ROWS ONLY" in gen_payload["sql"].upper()

    rc_ana = sdk_main(["--model-dir", str(MODELS_DIR), "--json", "analyze", "--sql", "SELECT 1 FROM DUAL"])
    assert rc_ana == 0
    ana_payload = json.loads(capsys.readouterr().out)
    assert "predicted_dialect" in ana_payload

    rc_tr = sdk_main(
        [
            "--model-dir",
            str(MODELS_DIR),
            "translate",
            "--source",
            "mssql",
            "--target",
            "mysql",
            "--sql",
            "SELECT TOP 5 order_id FROM orders",
        ]
    )
    assert rc_tr == 0
    assert "LIMIT 5" in capsys.readouterr().out.upper()

    # Subprocess smoke test verifying standalone module execution without FastAPI
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "micro_llm.sdk",
            "--model-dir",
            str(MODELS_DIR),
            "--mode",
            "neural",
            "--json",
            "info",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    sub_info = json.loads(proc.stdout)
    assert sub_info["sdk_mode"] == "neural"


def test_openai_compat_mounted_and_standalone(tmp_path: Path) -> None:
    # 1. Mounted inside main FastAPI app
    main_app = create_app(
        model_dir=MODELS_DIR,
        workspace_db_path=tmp_path / "ws.db",
        sandbox_db_path=tmp_path / "demo.db",
        vault_key_path=tmp_path / ".vault.key",
    )
    client = TestClient(main_app)

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    body = r_models.json()
    assert body["object"] == "list"
    model_ids = {m["id"] for m in body["data"]}
    for required in ("microsql-lm", "microsql-oracle", "microsql-teradata", "microsql-mssql", "microsql-mysql", "microsql-lm-neural"):
        assert required in model_ids

    assert client.get("/v1/models/microsql-oracle").status_code == 200
    assert client.get("/v1/models/does-not-exist").status_code == 404

    # Dialect selection via model alias
    r_ora = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-oracle",
            "messages": [{"role": "user", "content": "top 5 completed orders in 2025"}],
        },
    )
    assert r_ora.status_code == 200
    ora_json = r_ora.json()
    assert ora_json["object"] == "chat.completion"
    assert ora_json["model"] == "microsql-oracle"
    assert "FETCH FIRST 5 ROWS ONLY" in ora_json["choices"][0]["message"]["content"].upper()
    assert ora_json["usage"]["total_tokens"] == (
        ora_json["usage"]["prompt_tokens"] + ora_json["usage"]["completion_tokens"]
    )

    r_td = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-teradata",
            "messages": [{"role": "user", "content": "top 5 orders by total_amount"}],
        },
    )
    assert r_td.status_code == 200
    assert "TOP 5" in r_td.json()["choices"][0]["message"]["content"].upper()

    # Dialect & task selection via system prompt
    r_rev = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-lm",
            "messages": [
                {"role": "system", "content": "dialect: mssql\ntask: review"},
                {"role": "user", "content": "SELECT * FROM orders WHERE YEAR(order_date) = 2025"},
            ],
        },
    )
    assert r_rev.status_code == 200
    rev_text = r_rev.json()["choices"][0]["message"]["content"]
    assert "Review Score:" in rev_text
    assert r_rev.json()["microsql"]["task"] == "review"
    assert r_rev.json()["microsql"]["dialect"] == "mssql"

    r_tr = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-lm",
            "messages": [
                {"role": "system", "content": "Translate SQL from mssql to oracle."},
                {"role": "user", "content": "SELECT TOP (5) order_id FROM orders"},
            ],
        },
    )
    assert r_tr.status_code == 200
    assert "FETCH FIRST 5 ROWS ONLY" in r_tr.json()["choices"][0]["message"]["content"].upper()

    # Pure neural alias
    r_neural = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-lm-neural",
            "messages": [{"role": "user", "content": "top 5 completed orders"}],
            "max_tokens": 48,
        },
    )
    assert r_neural.status_code == 200
    assert r_neural.json()["microsql"]["mode"] == "neural"

    # Streaming SSE chat completion
    r_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-mysql",
            "messages": [{"role": "user", "content": "top 5 completed orders in 2025"}],
            "stream": True,
        },
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    sse_lines = [ln for ln in r_stream.text.splitlines() if ln.startswith("data: ")]
    assert sse_lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in sse_lines[:-1]]
    assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "LIMIT 5" in assembled.upper()

    # Legacy /v1/completions (standard + raw control-token prompt + streaming)
    r_comp = client.post(
        "/v1/completions",
        json={"model": "microsql-oracle", "prompt": "top 5 completed orders in 2025"},
    )
    assert r_comp.status_code == 200
    comp_body = r_comp.json()
    assert comp_body["object"] == "text_completion"
    assert "FETCH FIRST 5 ROWS ONLY" in comp_body["choices"][0]["text"].upper()

    r_raw_comp = client.post(
        "/v1/completions",
        json={
            "model": "microsql-lm",
            "prompt": "<|task:generate|><|dialect:mssql|><|in|>top 5 orders<|out|>",
            "max_tokens": 32,
        },
    )
    assert r_raw_comp.status_code == 200
    assert len(r_raw_comp.json()["choices"][0]["text"]) > 0

    # 2. Standalone OpenAI app without workspace DB / IDE
    standalone_client = TestClient(create_openai_app(model_dir=MODELS_DIR))
    assert standalone_client.get("/health").status_code == 200
    assert standalone_client.get("/v1/models").status_code == 200
    r_sa = standalone_client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-mssql",
            "messages": [{"role": "user", "content": "top 5 completed orders in 2025"}],
        },
    )
    assert r_sa.status_code == 200
    sa_content = r_sa.json()["choices"][0]["message"]["content"].upper()
    assert "TOP (5)" in sa_content or "TOP 5" in sa_content


def test_rope_permutation_and_q8_0_roundtrip() -> None:
    rng = np.random.default_rng(42)
    n_heads = 8
    head_dim = 32
    d_model = n_heads * head_dim
    seq_len = 12

    wq = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.05
    wk = rng.standard_normal((d_model, d_model), dtype=np.float32) * 0.05
    x = rng.standard_normal((seq_len, d_model), dtype=np.float32)

    cos, sin = _precompute_rope(head_dim, seq_len, 10000.0)

    # Native half-split RoPE attention logits
    q_half = (x @ wq.T).reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    k_half = (x @ wk.T).reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    q_rot_half = _apply_rope(q_half, cos, sin)
    k_rot_half = _apply_rope(k_half, cos, sin)
    scores_half = np.matmul(q_rot_half, np.swapaxes(k_rot_half, -2, -1))

    # Permuted weights + llama.cpp interleaved RoPE attention logits
    wq_perm = permute_rope_qk_weight(wq, n_heads)
    wk_perm = permute_rope_qk_weight(wk, n_heads)
    q_int = (x @ wq_perm.T).reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)
    k_int = (x @ wk_perm.T).reshape(seq_len, n_heads, head_dim).transpose(1, 0, 2)

    def apply_interleaved_rope(t: np.ndarray) -> np.ndarray:
        even = t[..., 0::2]
        odd = t[..., 1::2]
        c = cos[None, :, :]
        s = sin[None, :, :]
        out = np.empty_like(t)
        out[..., 0::2] = even * c - odd * s
        out[..., 1::2] = even * s + odd * c
        return out

    scores_interleaved = np.matmul(apply_interleaved_rope(q_int), np.swapaxes(apply_interleaved_rope(k_int), -2, -1))
    assert np.allclose(scores_half, scores_interleaved, atol=1e-5, rtol=1e-5)

    # Q8_0 round-trip fidelity
    mat = rng.standard_normal((128, 256), dtype=np.float32) * 0.1
    raw_q8 = quantize_q8_0(mat)
    assert len(raw_q8) == (mat.size // 32) * 34
    rec = dequantize_q8_0(raw_q8, mat.shape)
    cos_sim = float(np.dot(mat.ravel(), rec.ravel()) / (np.linalg.norm(mat) * np.linalg.norm(rec)))
    assert cos_sim > 0.9999


def test_gguf_export_binary_verification_and_modelfile(tmp_path: Path) -> None:
    cfg = MicroSQLConfig.load(MODELS_DIR / "config.json")

    # Export both q8_0 and f16 to temporary directory and verify every binary invariant
    for dtype, expected_weight_type in (("q8_0", GGML_TYPE_Q8_0), ("f16", GGML_TYPE_F16)):
        out_gguf = tmp_path / f"micro_sql_llm_{dtype}.gguf"
        report = export_to_gguf(model_dir=MODELS_DIR, output_path=out_gguf, dtype=dtype)
        assert report["verified"] is True
        assert report["verification_errors"] == []
        assert report["gguf_version"] == GGUF_VERSION
        assert report["tensor_count"] == 2 + cfg.n_layers * 9  # token_embd + 9/layer + output_norm

        with out_gguf.open("rb") as f:
            assert f.read(4) == GGUF_MAGIC

        insp = verify_gguf(out_gguf, expected_config=cfg)
        assert insp.valid is True
        assert insp.errors == []
        assert insp.version == GGUF_VERSION
        assert insp.alignment == 32
        assert insp.tensor_data_offset % 32 == 0
        assert insp.metadata["general.architecture"] == "llama"
        assert insp.metadata["llama.embedding_length"] == cfg.d_model
        assert insp.metadata["llama.block_count"] == cfg.n_layers
        assert insp.metadata["llama.attention.head_count"] == cfg.n_heads
        assert insp.metadata["llama.attention.head_count_kv"] == cfg.n_kv_heads
        assert insp.metadata["llama.feed_forward_length"] == cfg.d_ff
        assert insp.metadata["llama.context_length"] == cfg.max_seq_len
        assert insp.metadata["microsql.rope_permuted_for_llama_cpp"] is True
        assert insp.metadata["microsql.auxiliary_heads_omitted"] is True
        assert len(insp.metadata["tokenizer.ggml.tokens"]) == cfg.vocab_size

        tensor_by_name = {t["name"]: t for t in insp.tensors}
        assert tensor_by_name["token_embd.weight"]["dims"] == [cfg.d_model, cfg.vocab_size]
        assert tensor_by_name["token_embd.weight"]["ggml_type"] == expected_weight_type
        assert tensor_by_name["output_norm.weight"]["ggml_type"] == GGML_TYPE_F32
        assert tensor_by_name["blk.0.attn_norm.weight"]["ggml_type"] == GGML_TYPE_F32
        assert tensor_by_name["blk.0.attn_k.weight"]["dims"] == [cfg.d_model, cfg.kv_dim]
        assert tensor_by_name["blk.0.ffn_down.weight"]["dims"] == [cfg.d_ff, cfg.d_model]
        for t in insp.tensors:
            assert t["offset"] % 32 == 0

    # Verify temporary Modelfile generation
    tmp_mf = write_ollama_modelfile(tmp_path / "Modelfile", gguf_rel_path="../models/micro_sql_llm.gguf", context_length=cfg.max_seq_len)
    mf_text = tmp_mf.read_text(encoding="utf-8")
    assert "FROM ../models/micro_sql_llm.gguf" in mf_text
    assert f"PARAMETER num_ctx {cfg.max_seq_len}" in mf_text
    assert "<|task:generate|>" in mf_text

    # Verify committed repository artifacts on disk (models/micro_sql_llm.gguf & deploy/Modelfile)
    repo_gguf = MODELS_DIR / "micro_sql_llm.gguf"
    assert repo_gguf.exists(), "models/micro_sql_llm.gguf must exist"
    repo_insp = verify_gguf(repo_gguf, expected_config=cfg)
    assert repo_insp.valid is True, f"Repo GGUF verification failed: {repo_insp.errors}"
    assert repo_insp.metadata["general.name"] == cfg.model_name
    assert inspect_gguf(repo_gguf).tensor_count == 2 + cfg.n_layers * 9

    assert DEPLOY_MODELFILE.exists(), "deploy/Modelfile must exist"
    deploy_text = DEPLOY_MODELFILE.read_text(encoding="utf-8")
    assert "micro_sql_llm.gguf" in deploy_text
    assert "TEMPLATE" in deploy_text
    assert 'PARAMETER stop "<|eos|>"' in deploy_text


def test_huggingface_root_layout_from_hub_and_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from scripts.publish_to_huggingface import prepare_hf_bundle, verify_hf_bundle

    staging = tmp_path / "hf_bundle"
    prepare_hf_bundle(staging)
    report = verify_hf_bundle(staging)
    assert report["valid"] is True, report["errors"]
    assert report["gguf_valid"] is True
    assert report["total_mb"] < 20.0

    # Verify root Ollama-on-Hub files and relative paths
    assert "<|task:generate|>" in (staging / "template").read_text(encoding="utf-8")
    params = json.loads((staging / "params").read_text(encoding="utf-8"))
    assert params["num_ctx"] == 256
    assert "<|eos|>" in params["stop"]
    assert "FROM ./micro_sql_llm.gguf" in (staging / "Modelfile").read_text(encoding="utf-8")
    for dialect in ("oracle", "teradata", "mssql", "mysql"):
        mf_txt = (staging / "deploy" / f"Modelfile.{dialect}").read_text(encoding="utf-8")
        assert "FROM ../micro_sql_llm.gguf" in mf_txt
        assert f"<|dialect:{dialect}|>" in mf_txt

    # Verify from_pretrained works on root layout AND repo-root layout (models/ subdir)
    root_client = MicroSQLClient.from_pretrained(staging, mode="hybrid")
    assert root_client.generate("top 3 orders in 2025", dialect="oracle")["validation"]["valid"] is True
    repo_root_client = MicroSQLClient.from_pretrained(REPO_ROOT, mode="neural")
    assert repo_root_client.analyze("SELECT TOP 5 order_id FROM orders WITH (NOLOCK)")["predicted_dialect"] == "mssql"

    # Verify from_hub() + CLI --hub using a mocked huggingface_hub module
    captured: dict[str, object] = {}

    def _fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(staging)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    hub_client = MicroSQLClient.from_hub("daoud88/MicroSQl-LLM", mode="hybrid")
    assert captured["repo_id"] == "daoud88/MicroSQl-LLM"
    assert "FETCH FIRST 5 ROWS ONLY" in hub_client.generate("top 5 orders in 2025", dialect="oracle")["sql"].upper()
    assert sdk_main(["--hub", "daoud88/MicroSQl-LLM", "--mode", "neural", "--json", "info"]) == 0

"""Pure-Python GGUF v3 Exporter & Verifier for MicroSQL-LM (Ollama & LM Studio).

Converts ``models/micro_sql_llm.npz`` + ``models/config.json`` + ``models/tokenizer.json``
into a standard GGUF v3 binary file (``models/micro_sql_llm.gguf``) using the
Llama architecture (RMSNorm + RoPE + GQA + SwiGLU + tied embeddings), with zero
external dependencies beyond NumPy.

Key technical details handled accurately:
- Half-split (NeoX) -> Interleaved (llama.cpp ``llama``) RoPE weight permutation
  on ``attn_q.weight`` and ``attn_k.weight`` so attention dot products match
  the native NumPy/PyTorch engine identically.
- GGML reverse-order tensor dimensions and 32-byte alignment per GGUF v3 spec.
- Support for ``q8_0`` (34 bytes per 32-element block), ``f16``, and ``f32``
  tensor encoding, keeping 1D RMSNorm weights in ``f32``.
- Vocabulary & tokenizer mapping with explicit metadata documenting the
  longest-match trie tokenizer nuance and omitted auxiliary classification heads.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from micro_llm.config import DIALECT_LABELS, ISSUE_LABELS, MicroSQLConfig
from micro_llm.tokenizer import SPECIAL_TOKENS, MicroSQLTokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODELFILE_PATH = Path(__file__).resolve().parent.parent / "deploy" / "Modelfile"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor quantization types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

# GGUF file_type enum values
GGUF_FTYPE_ALL_F32 = 0
GGUF_FTYPE_MOSTLY_F16 = 1
GGUF_FTYPE_MOSTLY_Q8_0 = 7

# GGUF token_type enum values
GGUF_TOKEN_TYPE_NORMAL = 1
GGUF_TOKEN_TYPE_UNKNOWN = 2
GGUF_TOKEN_TYPE_CONTROL = 3
GGUF_TOKEN_TYPE_USER_DEFINED = 4

# SentencePiece whitespace marker (U+2581)
SPM_SPACE = "\u2581"


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_scalar(vtype: int, value: Any) -> bytes:
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(value))
    if vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", int(value))
    if vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(value))
    if vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", int(value))
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(value))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<?", bool(value))
    if vtype == GGUF_TYPE_STRING:
        return _pack_string(str(value))
    if vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(value))
    if vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", int(value))
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(value))
    raise ValueError(f"Unsupported GGUF scalar type: {vtype}")


def _pack_kv(key: str, vtype: int, value: Any, array_elem_type: int | None = None) -> bytes:
    buf = io.BytesIO()
    buf.write(_pack_string(key))
    buf.write(struct.pack("<I", vtype))
    if vtype == GGUF_TYPE_ARRAY:
        if array_elem_type is None:
            raise ValueError(f"array_elem_type is required for array key '{key}'")
        items = list(value)
        buf.write(struct.pack("<I", array_elem_type))
        buf.write(struct.pack("<Q", len(items)))
        for item in items:
            buf.write(_pack_scalar(array_elem_type, item))
    else:
        buf.write(_pack_scalar(vtype, value))
    return buf.getvalue()


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def permute_rope_qk_weight(weight: np.ndarray, n_heads: int) -> np.ndarray:
    """Convert half-split (NeoX) Q/K projection weight to llama.cpp interleaved RoPE order.

    Input shape: ``(n_heads * head_dim, d_model)``.
    Within each head, rows ``[0..half-1, half..head_dim-1]`` are interleaved to
    ``[0, half, 1, half+1, ..., half-1, head_dim-1]`` so llama.cpp's standard
    Llama RoPE produces mathematically identical attention scores.
    """
    out_dim, in_dim = weight.shape
    head_dim = out_dim // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE permutation, got {head_dim}")
    half = head_dim // 2
    return (
        weight.reshape(n_heads, 2, half, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(out_dim, in_dim)
        .copy()
    )


def quantize_q8_0(tensor: np.ndarray) -> bytes:
    """Encode a float32 tensor into GGML Q8_0 format (block size 32: fp16 scale + 32x int8)."""
    flat = np.ascontiguousarray(tensor, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    blocks = flat.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / scales, 0.0)
    quants = np.clip(np.round(blocks * inv_scales), -127, 127).astype(np.int8)

    scales_f16 = scales.reshape(-1).astype("<f2")
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = quants.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode GGML Q8_0 bytes back to float32 (useful for verification and parity checks)."""
    n_elems = int(np.prod(shape))
    n_blocks = n_elems // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    scales = arr[:, :2].copy().view("<f2").astype(np.float32)
    quants = arr[:, 2:].view(np.int8).astype(np.float32)
    return (quants * scales).reshape(shape)


def _encode_tensor_bytes(arr: np.ndarray, ggml_type: int) -> bytes:
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    if ggml_type == GGML_TYPE_F32:
        return arr_c.astype("<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return arr_c.astype("<f2").tobytes()
    if ggml_type == GGML_TYPE_Q8_0:
        return quantize_q8_0(arr_c)
    raise ValueError(f"Unsupported GGML type: {ggml_type}")


def _load_dequantized_npz_weights(npz_path: Path) -> dict[str, np.ndarray]:
    raw = np.load(npz_path)
    weights: dict[str, np.ndarray] = {}
    for k in raw.files:
        if k.endswith(".q"):
            base = k[:-2]
            q = raw[k].astype(np.float32)
            s = raw[f"{base}.s"].astype(np.float32)
            weights[base] = q * s[:, None]
        elif k.endswith(".s"):
            continue
        else:
            weights[k] = raw[k].astype(np.float32)
    return weights


def _build_tokenizer_gguf_arrays(
    tokenizer: MicroSQLTokenizer,
    tokenizer_model: str = "t5",
) -> tuple[list[str], list[float], list[int]]:
    """Build GGUF ``tokens``, ``scores``, and ``token_type`` arrays from MicroSQLTokenizer.

    For Unigram (``t5`` / ``LLAMA_VOCAB_TYPE_UGM``) and SentencePiece (``llama``),
    literal spaces in normal vocabulary tokens are mapped to ``\\u2581`` (``▁``)
    because llama.cpp normalizes spaces to ``▁`` before Viterbi / SPM lookup.
    Scores favor longer matched SQL subwords (matching the native longest-match
    trie tokenizer's preference for multi-character SQL keywords and identifiers).
    """
    special_set = set(SPECIAL_TOKENS)
    tokens: list[str] = []
    scores: list[float] = []
    token_types: list[int] = []

    for idx, tok in enumerate(tokenizer.id_to_token):
        if idx == tokenizer.unk_id:
            tokens.append(tok)
            scores.append(-1000.0)
            token_types.append(GGUF_TOKEN_TYPE_UNKNOWN)
        elif tok in special_set or tok.startswith("<|extra_"):
            tokens.append(tok)
            scores.append(0.0)
            token_types.append(GGUF_TOKEN_TYPE_CONTROL)
        else:
            mapped = tok.replace(" ", SPM_SPACE) if tokenizer_model in ("t5", "llama") else tok
            tokens.append(mapped)
            # Negative log-prob style scores for Unigram/Viterbi where longer tokens incur
            # fewer per-character penalties: a token of length L has score -(1.0 + 0.05 * L)
            # vs L single-char tokens costing -2.0 * L, strongly preferring longest valid matches.
            score = -2.0 if len(tok) == 1 else -(1.0 + 0.05 * len(tok))
            scores.append(float(score))
            token_types.append(GGUF_TOKEN_TYPE_NORMAL)

    return tokens, scores, token_types


def _dtype_to_ggml(dtype: str) -> tuple[int, int]:
    d = dtype.lower().strip()
    if d == "q8_0":
        return GGML_TYPE_Q8_0, GGUF_FTYPE_MOSTLY_Q8_0
    if d == "f16":
        return GGML_TYPE_F16, GGUF_FTYPE_MOSTLY_F16
    if d == "f32":
        return GGML_TYPE_F32, GGUF_FTYPE_ALL_F32
    raise ValueError(f"Unsupported GGUF dtype '{dtype}'. Choose from: q8_0, f16, f32.")


def export_to_gguf(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    output_path: str | Path | None = None,
    dtype: str = "q8_0",
    tokenizer_model: str = "t5",
    include_tied_output: bool = False,
) -> dict[str, Any]:
    """Export a MicroSQL-LM checkpoint directory to a verified GGUF v3 binary file."""
    mdir = Path(model_dir)
    out_path = Path(output_path) if output_path is not None else (mdir / "micro_sql_llm.gguf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = MicroSQLConfig.load(mdir / "config.json")
    tokenizer = MicroSQLTokenizer.load(mdir / "tokenizer.json")
    npz_path = mdir / "micro_sql_llm.npz"
    weights = _load_dequantized_npz_weights(npz_path)

    weight_ggml_type, file_type = _dtype_to_ggml(dtype)
    tokens, scores, token_types = _build_tokenizer_gguf_arrays(tokenizer, tokenizer_model=tokenizer_model)

    # Assemble ordered GGML tensor list: (gguf_name, numpy_array, ggml_type)
    tensors: list[tuple[str, np.ndarray, int]] = []

    tok_emb = weights["tok_emb.weight"]
    if tok_emb.shape != (cfg.vocab_size, cfg.d_model):
        raise ValueError(f"tok_emb.weight shape mismatch: {tok_emb.shape} vs {(cfg.vocab_size, cfg.d_model)}")
    # Keep token_embd in f16 when exporting q8_0 for cleaner tied output compatibility across runtimes,
    # or use requested weight_ggml_type (f16/f32/q8_0). Q8_0 works cleanly in llama.cpp for token_embd too.
    tensors.append(("token_embd.weight", tok_emb, weight_ggml_type))

    for i in range(cfg.n_layers):
        p = f"layers.{i}"
        wq_perm = permute_rope_qk_weight(weights[f"{p}.attn.wq.weight"], cfg.n_heads)
        wk_perm = permute_rope_qk_weight(weights[f"{p}.attn.wk.weight"], cfg.n_kv_heads)
        wv = weights[f"{p}.attn.wv.weight"]
        wo = weights[f"{p}.attn.wo.weight"]

        tensors.append((f"blk.{i}.attn_norm.weight", weights[f"{p}.attn_norm.weight"], GGML_TYPE_F32))
        tensors.append((f"blk.{i}.attn_q.weight", wq_perm, weight_ggml_type))
        tensors.append((f"blk.{i}.attn_k.weight", wk_perm, weight_ggml_type))
        tensors.append((f"blk.{i}.attn_v.weight", wv, weight_ggml_type))
        tensors.append((f"blk.{i}.attn_output.weight", wo, weight_ggml_type))

        tensors.append((f"blk.{i}.ffn_norm.weight", weights[f"{p}.ffn_norm.weight"], GGML_TYPE_F32))
        tensors.append((f"blk.{i}.ffn_gate.weight", weights[f"{p}.ffn.w_gate.weight"], weight_ggml_type))
        tensors.append((f"blk.{i}.ffn_up.weight", weights[f"{p}.ffn.w_up.weight"], weight_ggml_type))
        tensors.append((f"blk.{i}.ffn_down.weight", weights[f"{p}.ffn.w_down.weight"], weight_ggml_type))

    tensors.append(("output_norm.weight", weights["final_norm.weight"], GGML_TYPE_F32))
    if include_tied_output or not cfg.tie_embeddings:
        tensors.append(("output.weight", tok_emb, weight_ggml_type))

    # Build GGUF metadata key-value pairs
    kv_entries: list[tuple[str, int, Any, int | None]] = [
        ("general.architecture", GGUF_TYPE_STRING, "llama", None),
        ("general.name", GGUF_TYPE_STRING, cfg.model_name, None),
        ("general.file_type", GGUF_TYPE_UINT32, file_type, None),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2, None),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT, None),
        ("llama.context_length", GGUF_TYPE_UINT32, cfg.max_seq_len, None),
        ("llama.embedding_length", GGUF_TYPE_UINT32, cfg.d_model, None),
        ("llama.block_count", GGUF_TYPE_UINT32, cfg.n_layers, None),
        ("llama.feed_forward_length", GGUF_TYPE_UINT32, cfg.d_ff, None),
        ("llama.attention.head_count", GGUF_TYPE_UINT32, cfg.n_heads, None),
        ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, cfg.n_kv_heads, None),
        ("llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, cfg.rms_norm_eps, None),
        ("llama.rope.dimension_count", GGUF_TYPE_UINT32, cfg.head_dim, None),
        ("llama.rope.freq_base", GGUF_TYPE_FLOAT32, cfg.rope_theta, None),
        ("llama.vocab_size", GGUF_TYPE_UINT32, cfg.vocab_size, None),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, tokenizer_model, None),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, tokens, GGUF_TYPE_STRING),
        ("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, scores, GGUF_TYPE_FLOAT32),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, token_types, GGUF_TYPE_INT32),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, cfg.bos_token_id, None),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, cfg.eos_token_id, None),
        ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, cfg.unk_token_id, None),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, cfg.pad_token_id, None),
        ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, True, None),
        ("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False, None),
        ("tokenizer.ggml.add_space_prefix", GGUF_TYPE_BOOL, False, None),
        ("tokenizer.ggml.remove_extra_whitespaces", GGUF_TYPE_BOOL, False, None),
        # MicroSQL provenance & honest runtime notes
        ("microsql.source_checkpoint", GGUF_TYPE_STRING, npz_path.name, None),
        ("microsql.native_tokenizer", GGUF_TYPE_STRING, "longest_match_trie", None),
        ("microsql.rope_permuted_for_llama_cpp", GGUF_TYPE_BOOL, True, None),
        ("microsql.auxiliary_heads_omitted", GGUF_TYPE_BOOL, True, None),
        ("microsql.supported_dialects", GGUF_TYPE_ARRAY, list(DIALECT_LABELS), GGUF_TYPE_STRING),
        ("microsql.supported_issues", GGUF_TYPE_ARRAY, list(ISSUE_LABELS), GGUF_TYPE_STRING),
    ]

    # Encode tensor payloads and compute aligned relative offsets
    encoded_tensors: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    rel_offset = 0
    for name, arr, gtype in tensors:
        rel_offset = _align_offset(rel_offset, GGUF_DEFAULT_ALIGNMENT)
        raw_bytes = _encode_tensor_bytes(arr, gtype)
        # GGML stores dimensions in reverse (column-major) order
        ggml_dims = tuple(reversed(arr.shape))
        encoded_tensors.append((name, ggml_dims, gtype, rel_offset, raw_bytes))
        rel_offset += len(raw_bytes)

    # Assemble binary GGUF file
    with out_path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<I", GGUF_VERSION))
        f.write(struct.pack("<Q", len(encoded_tensors)))
        f.write(struct.pack("<Q", len(kv_entries)))

        for key, vtype, value, elem_type in kv_entries:
            f.write(_pack_kv(key, vtype, value, elem_type))

        for name, ggml_dims, gtype, offset, _ in encoded_tensors:
            f.write(_pack_string(name))
            f.write(struct.pack("<I", len(ggml_dims)))
            for d in ggml_dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", gtype))
            f.write(struct.pack("<Q", offset))

        # Align start of tensor data block
        cur_pos = f.tell()
        data_start = _align_offset(cur_pos, GGUF_DEFAULT_ALIGNMENT)
        if data_start > cur_pos:
            f.write(b"\x00" * (data_start - cur_pos))

        for _, _, _, offset, raw_bytes in encoded_tensors:
            target_pos = data_start + offset
            now_pos = f.tell()
            if target_pos > now_pos:
                f.write(b"\x00" * (target_pos - now_pos))
            f.write(raw_bytes)

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    verification = verify_gguf(out_path, expected_config=cfg)
    return {
        "output_path": str(out_path),
        "model_name": cfg.model_name,
        "dtype": dtype,
        "tokenizer_model": tokenizer_model,
        "gguf_version": GGUF_VERSION,
        "tensor_count": len(encoded_tensors),
        "metadata_kv_count": len(kv_entries),
        "file_size_bytes": out_path.stat().st_size,
        "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        "sha256": sha256,
        "verified": verification.valid,
        "verification_errors": verification.errors,
        "omitted_auxiliary_tensors": [
            k for k in ("dialect_head.weight", "dialect_head.bias", "issue_head.weight", "issue_head.bias", "validity_head.weight", "validity_head.bias")
            if k in weights
        ],
    }


@dataclass
class GGUFInspection:
    valid: bool
    version: int
    tensor_count: int
    metadata_kv_count: int
    alignment: int
    tensor_data_offset: int
    file_size_bytes: int
    metadata: dict[str, Any]
    tensors: list[dict[str, Any]]
    errors: list[str]


def _read_exact(f: io.BufferedReader, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF: needed {n} bytes, got {len(data)}")
    return data


def _read_string(f: io.BufferedReader) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8")


def _read_scalar(f: io.BufferedReader, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", _read_exact(f, 1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", _read_exact(f, 1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", _read_exact(f, 2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", _read_exact(f, 2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", _read_exact(f, 1))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", _read_exact(f, 8))[0]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _ggml_tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    n_elems = 1
    for d in dims:
        n_elems *= d
    if ggml_type == GGML_TYPE_F32:
        return n_elems * 4
    if ggml_type == GGML_TYPE_F16:
        return n_elems * 2
    if ggml_type == GGML_TYPE_Q8_0:
        if n_elems % 32 != 0:
            raise ValueError(f"Q8_0 tensor element count {n_elems} not divisible by 32")
        return (n_elems // 32) * 34
    raise ValueError(f"Unsupported GGML tensor type for size check: {ggml_type}")


def inspect_gguf(path: str | Path) -> GGUFInspection:
    """Parse and validate a GGUF v3 binary file's header, metadata, tensor table, and byte alignment."""
    gguf_path = Path(path)
    file_size = gguf_path.stat().st_size
    errors: list[str] = []
    metadata: dict[str, Any] = {}
    tensors: list[dict[str, Any]] = []

    with gguf_path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            errors.append(f"Invalid magic {magic!r}, expected {GGUF_MAGIC!r}")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version != GGUF_VERSION:
            errors.append(f"Unexpected GGUF version {version}, expected {GGUF_VERSION}")
        (tensor_count,) = struct.unpack("<Q", _read_exact(f, 8))
        (kv_count,) = struct.unpack("<Q", _read_exact(f, 8))

        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            if vtype == GGUF_TYPE_ARRAY:
                (elem_type,) = struct.unpack("<I", _read_exact(f, 4))
                (count,) = struct.unpack("<Q", _read_exact(f, 8))
                metadata[key] = [_read_scalar(f, elem_type) for _ in range(count)]
            else:
                metadata[key] = _read_scalar(f, vtype)

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))

        for _ in range(tensor_count):
            t_name = _read_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = [struct.unpack("<Q", _read_exact(f, 8))[0] for _ in range(n_dims)]
            (t_type,) = struct.unpack("<I", _read_exact(f, 4))
            (t_offset,) = struct.unpack("<Q", _read_exact(f, 8))
            nbytes = _ggml_tensor_nbytes(dims, t_type)
            if t_offset % alignment != 0:
                errors.append(f"Tensor '{t_name}' offset {t_offset} not aligned to {alignment}")
            tensors.append(
                {
                    "name": t_name,
                    "dims": dims,
                    "ggml_type": t_type,
                    "offset": t_offset,
                    "nbytes": nbytes,
                }
            )

        data_offset = _align_offset(f.tell(), alignment)
        if data_offset % alignment != 0:
            errors.append(f"Tensor data offset {data_offset} not aligned to {alignment}")

        for t in tensors:
            end_pos = data_offset + t["offset"] + t["nbytes"]
            if end_pos > file_size:
                errors.append(f"Tensor '{t['name']}' extends past EOF ({end_pos} > {file_size})")

    return GGUFInspection(
        valid=len(errors) == 0,
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        alignment=alignment,
        tensor_data_offset=data_offset,
        file_size_bytes=file_size,
        metadata=metadata,
        tensors=tensors,
        errors=errors,
    )


def verify_gguf(path: str | Path, expected_config: MicroSQLConfig | None = None) -> GGUFInspection:
    """Verify GGUF binary integrity AND required llama.* architecture metadata & tensor layout."""
    insp = inspect_gguf(path)
    errors = list(insp.errors)

    required_keys = (
        "general.architecture",
        "llama.context_length",
        "llama.embedding_length",
        "llama.block_count",
        "llama.feed_forward_length",
        "llama.attention.head_count",
        "llama.attention.head_count_kv",
        "llama.attention.layer_norm_rms_epsilon",
        "llama.rope.dimension_count",
        "llama.rope.freq_base",
        "tokenizer.ggml.model",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    )
    for k in required_keys:
        if k not in insp.metadata:
            errors.append(f"Missing required GGUF metadata key: {k}")

    if insp.metadata.get("general.architecture") != "llama":
        errors.append(f"Expected general.architecture='llama', got {insp.metadata.get('general.architecture')!r}")

    tensor_map = {t["name"]: t for t in insp.tensors}
    if expected_config is not None:
        cfg = expected_config
        if insp.metadata.get("llama.embedding_length") != cfg.d_model:
            errors.append("embedding_length mismatch")
        if insp.metadata.get("llama.block_count") != cfg.n_layers:
            errors.append("block_count mismatch")
        if insp.metadata.get("llama.feed_forward_length") != cfg.d_ff:
            errors.append("feed_forward_length mismatch")
        if insp.metadata.get("llama.attention.head_count") != cfg.n_heads:
            errors.append("head_count mismatch")
        if insp.metadata.get("llama.attention.head_count_kv") != cfg.n_kv_heads:
            errors.append("head_count_kv mismatch")
        if len(insp.metadata.get("tokenizer.ggml.tokens", [])) != cfg.vocab_size:
            errors.append("tokenizer vocab length mismatch")

        expected_dims: dict[str, list[int]] = {
            "token_embd.weight": [cfg.d_model, cfg.vocab_size],
            "output_norm.weight": [cfg.d_model],
        }
        for i in range(cfg.n_layers):
            expected_dims[f"blk.{i}.attn_norm.weight"] = [cfg.d_model]
            expected_dims[f"blk.{i}.attn_q.weight"] = [cfg.d_model, cfg.d_model]
            expected_dims[f"blk.{i}.attn_k.weight"] = [cfg.d_model, cfg.kv_dim]
            expected_dims[f"blk.{i}.attn_v.weight"] = [cfg.d_model, cfg.kv_dim]
            expected_dims[f"blk.{i}.attn_output.weight"] = [cfg.d_model, cfg.d_model]
            expected_dims[f"blk.{i}.ffn_norm.weight"] = [cfg.d_model]
            expected_dims[f"blk.{i}.ffn_gate.weight"] = [cfg.d_model, cfg.d_ff]
            expected_dims[f"blk.{i}.ffn_up.weight"] = [cfg.d_model, cfg.d_ff]
            expected_dims[f"blk.{i}.ffn_down.weight"] = [cfg.d_ff, cfg.d_model]

        for t_name, exp_dims in expected_dims.items():
            if t_name not in tensor_map:
                errors.append(f"Missing expected tensor: {t_name}")
            elif tensor_map[t_name]["dims"] != exp_dims:
                errors.append(f"Tensor '{t_name}' dims {tensor_map[t_name]['dims']} != expected {exp_dims}")

    insp.errors = errors
    insp.valid = len(errors) == 0
    return insp


def write_ollama_modelfile(
    modelfile_path: str | Path = DEFAULT_MODELFILE_PATH,
    gguf_rel_path: str = "../models/micro_sql_llm.gguf",
    context_length: int = 256,
    default_task: str = "generate",
    default_dialect: str = "mssql",
) -> Path:
    """Generate ``deploy/Modelfile`` matching MicroSQL-LM's exact control-token prompt format."""
    mpath = Path(modelfile_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# Ollama Modelfile for MicroSQL-LM (Llama-architecture GGUF v3)
#
# Build & run locally from the repository root:
#   python -m micro_llm.export_gguf
#   ollama create microsql-lm -f deploy/Modelfile
#   ollama run microsql-lm "top 5 completed orders in 2025"
#
# Prompt format note:
#   MicroSQL-LM was trained on structured control tokens:
#     <|task:generate|><|dialect:mssql|><|schema|>orders(order_id,total_amount,status,order_date)<|in|>PROMPT<|out|>
#   This Modelfile wraps prompts in the default generate/{default_dialect} template
#   (and passes SYSTEM as <|schema|> when set). To invoke other tasks or dialects
#   directly via Ollama's HTTP API, send raw: true with the full control-token prompt
#   or customize the TEMPLATE line below (e.g., <|dialect:oracle|>, <|task:optimize|>).
#
# Technical honesty note:
#   Standard llama.cpp / Ollama GGUF runs the causal LM Transformer backbone only;
#   the auxiliary classification heads (dialect_head, issue_head, validity_head)
#   and the deterministic AST grounding layer are available via MicroSQLClient
#   (micro_llm/sdk.py) or the OpenAI-compatible HTTP bridge (/v1/chat/completions).

FROM {gguf_rel_path}

TEMPLATE \"\"\"<|task:{default_task}|><|dialect:{default_dialect}|>{{{{- if .System }}}}<|schema|>{{{{ .System }}}}{{{{- end }}}}<|in|>{{{{ .Prompt }}}}<|out|>\"\"\"

PARAMETER num_ctx {context_length}
PARAMETER temperature 0.0
PARAMETER top_p 0.9
PARAMETER num_predict 96
PARAMETER stop "<|eos|>"
PARAMETER stop "<|pad|>"
"""
    mpath.write_text(content, encoding="utf-8")
    return mpath


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.export_gguf",
        description="Export MicroSQL-LM (.npz) to a verified GGUF v3 binary and Ollama Modelfile.",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directory containing config.json, tokenizer.json, micro_sql_llm.npz")
    parser.add_argument("--output", default=None, help="Output .gguf path (defaults to <model-dir>/micro_sql_llm.gguf)")
    parser.add_argument("--dtype", choices=["q8_0", "f16", "f32"], default="q8_0", help="Weight quantization format")
    parser.add_argument("--tokenizer-model", choices=["t5", "llama"], default="t5", help="GGUF tokenizer.ggml.model type")
    parser.add_argument("--include-tied-output", action="store_true", help="Explicitly duplicate output.weight alongside token_embd.weight")
    parser.add_argument("--modelfile", default=str(DEFAULT_MODELFILE_PATH), help="Path to write Ollama Modelfile")
    parser.add_argument("--skip-modelfile", action="store_true", help="Do not write deploy/Modelfile")
    parser.add_argument("--verify-only", default=None, help="Verify an existing .gguf file instead of exporting")
    args = parser.parse_args(argv)

    if args.verify_only:
        cfg_path = Path(args.model_dir) / "config.json"
        cfg = MicroSQLConfig.load(cfg_path) if cfg_path.exists() else None
        insp = verify_gguf(args.verify_only, expected_config=cfg)
        print(
            json.dumps(
                {
                    "valid": insp.valid,
                    "version": insp.version,
                    "tensor_count": insp.tensor_count,
                    "metadata_kv_count": insp.metadata_kv_count,
                    "alignment": insp.alignment,
                    "tensor_data_offset": insp.tensor_data_offset,
                    "file_size_bytes": insp.file_size_bytes,
                    "architecture": insp.metadata.get("general.architecture"),
                    "tokenizer_model": insp.metadata.get("tokenizer.ggml.model"),
                    "errors": insp.errors,
                },
                indent=2,
            )
        )
        return 0 if insp.valid else 1

    report = export_to_gguf(
        model_dir=args.model_dir,
        output_path=args.output,
        dtype=args.dtype,
        tokenizer_model=args.tokenizer_model,
        include_tied_output=args.include_tied_output,
    )
    if not args.skip_modelfile:
        cfg = MicroSQLConfig.load(Path(args.model_dir) / "config.json")
        out_path = Path(report["output_path"]).resolve()
        mpath = Path(args.modelfile).resolve()
        try:
            rel_gguf = str(out_path.relative_to(mpath.parent))
        except ValueError:
            rel_gguf = "../models/" + out_path.name
        rel_gguf = rel_gguf.replace("\\", "/")
        write_ollama_modelfile(
            modelfile_path=mpath,
            gguf_rel_path=rel_gguf,
            context_length=cfg.max_seq_len,
        )
        report["modelfile_path"] = str(mpath)

    print(json.dumps(report, indent=2))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())

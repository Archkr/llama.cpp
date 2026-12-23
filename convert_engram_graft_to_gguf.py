#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a clean-room Layer-1 Sparse Engram Graft safetensors adapter + donor tokenizer.json
into a compact sidecar GGUF for llama.cpp (e.g. Muse-Glimmer-1.5-Engram-L1-Graft-V3).

The massive DeepSeek-V4.1 Layer-1 safetensors shard (~94.6 GiB, FP8 E4M3 + UE8M0) is NOT copied
into the GGUF; llama.cpp reads rows directly from the shard via positioned file I/O + an LRU cache.

Example:
  python convert_engram_graft_to_gguf.py \
    --adapter ../Muse-Glimmer-1.5-Engram-L1-Graft-V3/muse_engram_l1_graft_v3.safetensors \
    --donor-tokenizer ../Muse-Glimmer-1.5-Engram-L1-Graft-V3/donor_tokenizer.json \
    --outfile ../Muse-Glimmer-1.5-Engram-L1-Graft-V3/muse_engram_l1_graft_v3.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Use llama.cpp's vendored gguf-py
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR / "gguf-py"))
import gguf  # noqa: E402

NUM_HEADS = 8
MAX_NGRAM_SIZE = 4
PRIMES_PER_LAYER = (MAX_NGRAM_SIZE - 1) * NUM_HEADS  # 24
DEFAULT_BUCKET_BASE = 16_000_000
DEFAULT_PAD_ID = 2
CANONICAL_DS41_L1_COMPRESSED_VOCAB = 99_092
CANONICAL_DS41_L1_MULTIPLIERS = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
]

TENSOR_ALIASES: dict[str, tuple[str, ...]] = {
    "norm_e":    ("layer1.engram_graft.norm_e.weight", "norm_e"),
    "norm_h":    ("layer1.engram_graft.norm_h.weight", "norm_h", "W_q"),
    "norm_k":    ("layer1.engram_graft.norm_k.weight", "norm_k"),
    "w_key":     ("layer1.engram_graft.w_key.weight", "W_key", "W_k"),
    "w_val":     ("layer1.engram_graft.w_val.weight", "W_val", "W_proj"),
    "gate_bias": ("layer1.engram_graft.gate_bias", "gate_bias", "b_g"),
    "gamma":     ("layer1.engram_graft.gamma", "gamma", "gamma_0"),
}

GGUF_TENSOR_NAMES: dict[str, str] = {
    "norm_e":    "engram_graft.norm_e.weight",
    "norm_h":    "engram_graft.norm_h.weight",
    "norm_k":    "engram_graft.norm_k.weight",
    "w_key":     "engram_graft.w_key.weight",
    "w_val":     "engram_graft.w_val.weight",
    "gate_bias": "engram_graft.gate_bias",
    "gamma":     "engram_graft.gamma",
}


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def compute_layer_primes(bucket_base: int = DEFAULT_BUCKET_BASE) -> list[int]:
    seen: set[int] = set()
    primes: list[int] = []
    for _ in range(MAX_NGRAM_SIZE - 1):
        cur = bucket_base - 1
        for _ in range(NUM_HEADS):
            cand = cur + 1
            while not is_prime(cand) or cand in seen:
                cand += 1
            cur = cand
            seen.add(cand)
            primes.append(cand)
    return primes


def compute_layer_multipliers(compressed_vocab_size: int, layer_id: int = 1) -> list[int]:
    if layer_id == 1 and compressed_vocab_size == CANONICAL_DS41_L1_COMPRESSED_VOCAB:
        return list(CANONICAL_DS41_L1_MULTIPLIERS)
    max_i64 = (1 << 63) - 1
    bound = max(1, (max_i64 // compressed_vocab_size) // 2)
    rng = np.random.default_rng(10007 * layer_id)
    vals = rng.integers(0, bound, size=(MAX_NGRAM_SIZE,), dtype=np.int64)
    return [int(v) * 2 + 1 for v in vals]


def build_token_map_from_tokenizer(tokenizer_path: Path) -> tuple[list[int], int]:
    from tokenizers import Regex, Tokenizer, normalizers

    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    sentinel = "\ue000"
    norm = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for tid in range(vocab_size):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid) or ""
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # round-to-nearest-even
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, tuple[str, tuple[int, ...], bytes]]]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        meta = dict(hdr.get("__metadata__") or {})
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            lo, hi = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            f.seek(base + lo)
            raw = f.read(hi - lo)
            tensors[name] = (str(info["dtype"]), tuple(int(x) for x in info["shape"]), raw)
    return meta, tensors


def load_donor_vocab_for_gguf(tokenizer_path: Path) -> tuple[list[str], list[int], list[str], int, int, int]:
    j = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    model_vocab: dict[str, int] = j["model"]["vocab"]
    added_tokens: list[dict[str, Any]] = j.get("added_tokens") or []
    merges_raw = j["model"].get("merges") or []

    max_id = max(
        max(model_vocab.values(), default=-1),
        max((int(a["id"]) for a in added_tokens), default=-1),
    )
    vocab_size = max_id + 1
    tokens: list[str] = [""] * vocab_size
    token_types: list[int] = [int(gguf.TokenType.UNUSED)] * vocab_size

    for tok_str, tid in model_vocab.items():
        tokens[int(tid)] = tok_str
        token_types[int(tid)] = int(gguf.TokenType.NORMAL)

    for a in added_tokens:
        tid = int(a["id"])
        tokens[tid] = str(a["content"])
        if a.get("special", False):
            token_types[tid] = int(gguf.TokenType.CONTROL)
        else:
            token_types[tid] = int(gguf.TokenType.USER_DEFINED)

    merges: list[str] = []
    for m in merges_raw:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        else:
            raise ValueError(f"Unsupported merge entry: {m!r}")

    bos_id = 0
    eos_id = 1
    pad_id = 2
    for a in added_tokens:
        c = a.get("content", "")
        if "begin" in c and "sentence" in c:
            bos_id = int(a["id"])
        elif "end" in c and "sentence" in c:
            eos_id = int(a["id"])
        elif "pad" in c:
            pad_id = int(a["id"])

    return tokens, token_types, merges, bos_id, eos_id, pad_id


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Layer-1 Sparse Engram Graft adapter to sidecar GGUF.")
    ap.add_argument("--adapter", type=Path, required=True, help="Path to muse_engram_l1_graft_v3.safetensors")
    ap.add_argument("--donor-tokenizer", type=Path, required=True, help="Path to DeepSeek-V4.1 tokenizer.json")
    ap.add_argument("--engram-json", type=Path, default=None, help="Optional existing engram-L1.json to reuse token_map/primes/multipliers")
    ap.add_argument("--outfile", type=Path, required=True, help="Output sidecar GGUF path")
    ap.add_argument("--arch", type=str, default="muse-glimmer", help="Recipient GGUF architecture (default: muse-glimmer)")
    ap.add_argument("--donor-pre", type=str, default="deepseek-v3", help="llama.cpp BPE pre-tokenizer name for donor vocab (default: deepseek-v3)")
    ap.add_argument("--bucket-base", type=int, default=DEFAULT_BUCKET_BASE, help="Prime bucket floor (default: 16000000 for DeepSeek-V4.1)")
    ap.add_argument("--outtype", choices=["bf16", "f16", "f32"], default="bf16", help="Storage dtype for w_key/w_val (default: bf16)")
    args = ap.parse_args()

    meta, raw_tensors = read_safetensors(args.adapter)
    resolved: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for logical, aliases in TENSOR_ALIASES.items():
        for a in aliases:
            if a in raw_tensors:
                resolved[logical] = raw_tensors[a]
                break
        if logical not in resolved:
            raise ValueError(f"Adapter {args.adapter} missing tensor for '{logical}' (tried {aliases})")

    w_val_dtype, w_val_shape, _ = resolved["w_val"]
    w_key_dtype, w_key_shape, _ = resolved["w_key"]
    if len(w_val_shape) != 2 or w_val_shape != w_key_shape:
        raise ValueError(f"w_val {w_val_shape} and w_key {w_key_shape} must be matching 2D matrices")
    d_model, d_engram = w_val_shape

    insertion_layer = int(meta.get("insertion_layer", "1"))
    calibrated_tau = float(meta.get("calibrated_tau", "0.40"))
    eps = float(meta.get("eps", "1e-5"))

    if args.engram_json is not None:
        ej = json.loads(args.engram_json.read_text(encoding="utf-8"))
        lids = ej.get("layer_ids", [1])
        l1_i = lids.index(1)
        token_map = [int(x) for x in ej["token_map"]]
        comp_vocab = int(ej["compressed_vocab_size"])
        pad_id = int(ej["pad_id"])
        primes = [int(p) for p in ej["primes"][l1_i * PRIMES_PER_LAYER : (l1_i + 1) * PRIMES_PER_LAYER]]
        mults = [int(m) for m in ej["multipliers"][l1_i * MAX_NGRAM_SIZE : (l1_i + 1) * MAX_NGRAM_SIZE]]
    else:
        token_map, comp_vocab = build_token_map_from_tokenizer(args.donor_tokenizer)
        pad_id = DEFAULT_PAD_ID
        primes = compute_layer_primes(args.bucket_base)
        mults = compute_layer_multipliers(comp_vocab, layer_id=insertion_layer)

    tokens, token_types, merges, bos_id, eos_id, tok_pad_id = load_donor_vocab_for_gguf(args.donor_tokenizer)
    if len(token_map) != len(tokens):
        raise ValueError(f"token_map len ({len(token_map)}) != donor vocab len ({len(tokens)})")

    writer = gguf.GGUFWriter(args.outfile, arch=args.arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("adapter.type", "engram_graft")
    if meta.get("format"):
        writer.add_string("engram_graft.format", meta["format"])
    if meta.get("version"):
        writer.add_string("engram_graft.version", meta["version"])
    if meta.get("donor"):
        writer.add_string("engram_graft.donor", meta["donor"])
    if meta.get("recipient"):
        writer.add_string("engram_graft.recipient", meta["recipient"])

    writer.add_uint32("engram_graft.insertion_layer", insertion_layer)
    writer.add_uint32("engram_graft.d_engram", d_engram)
    writer.add_uint32("engram_graft.d_model", d_model)
    writer.add_float32("engram_graft.eps", eps)
    writer.add_float32("engram_graft.calibrated_tau", calibrated_tau)
    writer.add_uint32("engram_graft.max_bytes", 256)
    writer.add_uint32("engram_graft.ngram_size", MAX_NGRAM_SIZE)
    writer.add_uint32("engram_graft.heads_per_ngram", NUM_HEADS)
    writer.add_uint32("engram_graft.head_dim", d_engram // PRIMES_PER_LAYER)
    writer.add_uint32("engram_graft.pad_id", pad_id)
    writer.add_uint32("engram_graft.compressed_vocab_size", comp_vocab)
    writer.add_key_value("engram_graft.primes", [int(p) for p in primes], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    writer.add_key_value("engram_graft.multipliers", [int(m) for m in mults], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    writer.add_key_value("engram_graft.token_map", [int(x) for x in token_map], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)

    # Standard llama.cpp tokenizer metadata for the donor vocab (loaded directly via llama_vocab::load)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(args.donor_pre)
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(bos_id)
    writer.add_eos_token_id(eos_id)
    writer.add_pad_token_id(tok_pad_id)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    # Tensors: 1D norms/scalars always F32; 2D w_key/w_val in requested outtype (default bf16 bit-exact)
    for logical in ("norm_e", "norm_h", "norm_k", "gate_bias", "gamma", "w_key", "w_val"):
        dtype_s, shape, raw = resolved[logical]
        gname = GGUF_TENSOR_NAMES[logical]
        is_2d = logical in ("w_key", "w_val")

        if dtype_s == "F32":
            arr_f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype_s == "BF16":
            arr_f32 = bf16_bytes_to_f32(raw, shape)
        else:
            raise ValueError(f"Unsupported input tensor dtype {dtype_s} for {logical}")

        if not is_2d:
            arr_1d = arr_f32.reshape(-1)
            writer.add_tensor(gname, arr_1d, raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            if args.outtype == "bf16":
                if dtype_s == "BF16":
                    arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                else:
                    arr_u16 = f32_to_bf16_u16(arr_f32)
                writer.add_tensor(gname, arr_u16, raw_shape=shape, raw_dtype=gguf.GGMLQuantizationType.BF16)
            elif args.outtype == "f16":
                writer.add_tensor(gname, arr_f32.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
            else:
                writer.add_tensor(gname, arr_f32, raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    h = hashlib.sha256(args.outfile.read_bytes()).hexdigest()
    print(f"Wrote {args.outfile} ({args.outfile.stat().st_size:,} bytes, sha256={h[:16]}...)")
    print(f"  arch={args.arch} layer={insertion_layer} d_model={d_model} d_engram={d_engram} tau={calibrated_tau} eps={eps}")
    print(f"  donor_vocab={len(tokens)} (compressed={comp_vocab}, pad_id={pad_id}, merges={len(merges)})")
    print(f"  sum(primes)={sum(primes):,} (bucket_base={args.bucket_base:,}) w_dtype={args.outtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

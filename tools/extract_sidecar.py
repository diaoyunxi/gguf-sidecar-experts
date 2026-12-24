"""GGUF Sidecar 提取工具（纯标准库）。

用法：
  python3 tools/extract_sidecar.py <model.gguf> -o model.sidecar [选项]

选项：
  --dtype DTYPE      覆盖张量 dtype（f32/f16/bf16/i32/i64/f8_e5m2/f8_e4m3fn/q8_0）
  --ngram-order N    N-gram 嵌入表阶数（默认 2；1 表示原样单层 embedding）
  --hash-slots M     N-gram 哈希槽数（默认 0 = 沿用词表大小）
  --no-hotness       不提取源模型自带的热度统计张量
  --quiet            减少输出

提取策略（按 GGUF 实际结构识别，保留发现到的专家相关表）：
  1. N-gram 嵌入表：token embedding 张量（embd / token_embd / embed_tokens）；
  2. 专家路由表：匹配 ffn_gate / gate_weight / router 的张量 → kind=expert_routing；
  3. 专家元数据：从 general 键（n_experts, n_experts_per_tok 等）+ gate 张量推断；
  4. 专家权重表：ffn_expert / expert_* 张量逐张记录（可复制数据的走 real 表）；
  5. 热度表：源模型若携带 expert_hotness* 张量则一并提取；
  6. 其它发现的专家相关张量：以 tensor_ref 记录（不复制数据，仅偏移/形状/dtype）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lib as gl

HEADER_SIZE = 4096
FORMAT_VERSION = 1
GENERATOR = "gguf-sidecar-tools/0.1.0"

RE_EMBD = re.compile(r"^(token_embd|embd|embed_tokens)(\.|$)")
RE_GATE = re.compile(r"(ffn_gate|gate_weight|router|ffn\.gate)", re.IGNORECASE)
RE_EXPERT = re.compile(r"(ffn_expert|expert_[0-9a-z_]+|moe_expert)", re.IGNORECASE)
RE_HOTNESS = re.compile(r"(expert_hotness|hotness|activation_stat)", re.IGNORECASE)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TablePlan:
    """先规划（名字/形状/dtype/extra），后按偏移从源文件读数据并算哈希。"""

    def __init__(self):
        self.items = []       # (name, kind, tensor, extra, is_data_table)

    def add(self, name, kind, tensor, extra, is_data=True):
        self.items.append((name, kind, tensor, extra, is_data))


def build_sidecar(model: gl.GGUFModel, gguf_path: str,
                  ngram_order: int = 2, hash_slots: int = 0,
                  include_hotness: bool = True) -> dict:
    src_sha = gl.sha256_of_file(gguf_path)
    src_size = os.path.getsize(gguf_path)

    plan = TablePlan()
    # GGUF 元数据是平铺的 "general.xxx" 字符串键，不存在嵌套的 general 对象；
    # 直接取 model.metadata["general"] 会让所有 gen.get(...) 落空，
    # 使 architecture、n_experts_per_tok 等配置退化为默认值。
    gen = {}
    for key, value in model.metadata.items():
        if key.startswith("general."):
            gen[key[len("general."):]] = value
    if not gen and isinstance(model.metadata.get("general"), dict):
        gen = model.metadata["general"]

    # 1) N-gram 嵌入表
    embd_tensors = [t for t in model.tensors if RE_EMBD.match(t.name)]
    vocab = int(gen.get("n_vocab", model.metadata.get("n_vocab", 0)) or 0)
    if vocab == 0 and embd_tensors:
        vocab = embd_tensors[0].ne[0] if embd_tensors[0].ne else 0
    if embd_tensors:
        t = embd_tensors[0]
        plan.add(t.name, "ngram_embedding", t.name, {
            "vocab_size": vocab,
            "ngram_order": ngram_order,
            "hash_slots": hash_slots or vocab,
            "hash_seed": 0xC0FFEE,
        })

    # 2) 专家路由表
    gate_tensors = [t for t in model.tensors if RE_GATE.search(t.name)]
    moe_layers = sorted({int(m.group(1)) for t in gate_tensors
                          for m in [re.search(r"blk\.(\d+)\.", t.name)] if m})
    n_experts = int(gen.get("n_experts", model.metadata.get("n_experts", 0)) or 0)
    if n_experts == 0 and gate_tensors and gate_tensors[0].ne and len(gate_tensors[0].ne) > 1:
        n_experts = int(gate_tensors[0].ne[0])
    n_experts_per_tok = int(gen.get("n_experts_per_tok",
                                     model.metadata.get("n_experts_per_tok", 0)) or 0)
    experts_meta = {
        "n_experts": n_experts,
        "n_experts_per_tok": n_experts_per_tok,
        "moe_layers": moe_layers,
        "gate_param": gate_tensors[0].name if gate_tensors else "",
        "expert_param_template": ("blk.{l}.ffn_up.experts.w"
                                   if gate_tensors else ""),
    }
    for t in gate_tensors:
        plan.add(t.name, "expert_routing", t.name,
                   {"expert_count": n_experts})

    # 3) 专家元数据表（独立数据段：打包的 i32 元组，而非复用 gate 张量）
    if gate_tensors:
        meta_rows = []
        # 每个 MoE 层一行；gate 张量与层是一一对应的，
        # 若对每个 gate 再遍历全部层会生成 N*N 行重复数据。
        for layer in moe_layers:
            meta_rows.append((layer, n_experts, n_experts_per_tok))
        flat = [v for row in meta_rows for v in row]
        meta_data = struct.pack(f"<{len(flat)}i", *flat)
        # 先占位，稍后在数据段组装时按 plan 注入
        plan.items.append(("expert_meta", "expert_metadata", "expert_meta",
                            {
                                "expert_count": n_experts,
                                "layers_with_moe": moe_layers,
                                "expert_param_names": [t.name for t in gate_tensors][:64],
                            }, True))
        plan._inline_blobs = getattr(plan, "_inline_blobs", {})
        plan._inline_blobs["expert_meta"] = meta_data

    # 4) 专家权重表（排除已被识别为热度表的张量，避免重复注册）
    hotness_names = {t.name for t in model.tensors if RE_HOTNESS.search(t.name)}
    expert_tensors = [t for t in model.tensors
                      if RE_EXPERT.search(t.name) and t.name not in hotness_names]
    for t in expert_tensors:
        plan.add(t.name, "expert_weights", t.name, {})

    # 5) 热度表
    if include_hotness:
        for t in model.tensors:
            if RE_HOTNESS.search(t.name):
                plan.add(t.name, "expert_hotness", t.name, {})

    # 6) tensor_ref：发现的其它专家相关张量（不复制数据）
    named = {x[2] for x in plan.items}
    for t in model.tensors:
        if (RE_EMBD.match(t.name) or RE_GATE.search(t.name)
                or RE_EXPERT.search(t.name) or RE_HOTNESS.search(t.name)):
            if t.name in named:
                continue
            plan.add(t.name + ".ref", "tensor_ref", t.name, {
                "offset_in_gguf": model.data_offset + t.offset,
                "notes": "discovered expert-related tensor, reference only",
            }, is_data=False)

    # ---- 分配数据段偏移，读数据，算逐表哈希 ----

    inline = getattr(plan, "_inline_blobs", {})
    tables = []
    blob = bytearray()
    with open(gguf_path, "rb") as f:
        for name, kind, tensor_name, extra, is_data in plan.items:
            if not is_data:
                tables.append({
                    "name": name, "kind": kind, "tensor_name": tensor_name,
                    "dtype": "meta", "shape": [], "n_elements": 0,
                    "row_bytes": 0, "size_bytes": 0, "offset": 0,
                    "sha256": "", "extra": extra,
                })
                continue
            if name in inline:
                # 内联数据表（如 expert_meta）
                data = inline[name]
                es = 4
                ne = len(data) // es
                # shape: [n_rows, 3]（每行 = layer, n_experts, n_experts_per_tok）
                n_rows = ne // 3
                shape = [n_rows, 3]
                row_bytes = 3 * es
            else:
                t = model.tensor(tensor_name)
                if t is None:
                    raise ValueError(f"张量 {tensor_name} 在 GGUF 中不存在")
                ne = t.n_elements
                shape = list(t.ne)
                row_bytes = t.row_bytes
            size_bytes = (ne * 4 if name in inline
                          else gl.dtype_size_bytes(model.tensor(tensor_name).dtype, ne))
            offset = len(blob)
            if name not in inline:
                f.seek(model.data_offset + t.offset)
                data = f.read(size_bytes)
            else:
                data = inline[name]
            if len(data) != size_bytes:
                raise ValueError(
                    f"表 {name}: 数据 {len(data)} 字节 != 期望 {size_bytes}（边界越界）")
            blob.extend(data)
            tables.append({
                "name": name, "kind": kind, "tensor_name": tensor_name,
                "dtype": "i32" if name in inline else (model.tensor(tensor_name).dtype if model.tensor(tensor_name) else "f32"),
                "shape": shape,
                "n_elements": ne, "row_bytes": row_bytes,
                "size_bytes": size_bytes, "offset": offset,
                "sha256": _sha256_bytes(data), "extra": extra,
            })

    header = {
        "format_version": FORMAT_VERSION,
        "created_utc": now_iso(),
        "source": {
            "path": os.path.basename(gguf_path),
            "sha256": src_sha,
            "size_bytes": src_size,
            "tensor_count": model.tensor_count,
            "architecture": str(gen.get("arch", gen.get("architecture", model.metadata.get("architecture", "llama")))),
        },
        "architecture": str(gen.get("arch", gen.get("architecture", model.metadata.get("architecture", "llama")))),
        "experts": experts_meta,
        "tables": tables,
        "checksums": {
            "data_segment_sha256": _sha256_bytes(bytes(blob)),
            "data_segment_length": len(blob),
        },
        "generator": GENERATOR,
    }
    return header, bytes(blob)


def write_sidecar(header: dict, data_segment: bytes, out_path: str) -> None:
    head_json = json.dumps(header, ensure_ascii=False, indent=2).encode("utf-8")
    if len(head_json) + 1 >= HEADER_SIZE:
        raise ValueError(f"sidecar 头部超过 {HEADER_SIZE} 字节（{len(head_json)}），请减少表数量或关闭 --include 冗余项")
    head = head_json.ljust(HEADER_SIZE - 1, b"\x00") + b"\n"
    with open(out_path, "wb") as f:
        f.write(head)
        f.write(data_segment)


def main() -> int:
    ap = argparse.ArgumentParser(description="GGUF Sidecar extractor")
    ap.add_argument("gguf")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--dtype", default=None, help="覆盖张量 dtype")
    ap.add_argument("--ngram-order", type=int, default=2)
    ap.add_argument("--hash-slots", type=int, default=0)
    ap.add_argument("--no-hotness", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    model = gl.parse_gguf(a.gguf, dtype_hint=a.dtype)
    header, blob = build_sidecar(model, a.gguf,
                                   ngram_order=a.ngram_order,
                                   hash_slots=a.hash_slots,
                                   include_hotness=not a.no_hotness)
    write_sidecar(header, blob, a.output)
    n_real = sum(1 for x in header["tables"] if x["kind"] != "tensor_ref")
    n_ref = sum(1 for x in header["tables"] if x["kind"] == "tensor_ref")
    if not a.quiet:
        print(f"[extract] {a.gguf} -> {a.output}")
        print(f"[extract] tables={len(header['tables'])} (data={n_real}, ref={n_ref}), "
               f"n_experts={header['experts']['n_experts']}, "
               f"moe_layers={header['experts']['moe_layers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

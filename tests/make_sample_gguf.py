"""生成一个最小但结构完整的 MoE 风格示例 GGUF，用于提取/校验/热度测试的可复现样例。

包含：
  - general 键（arch=n_exdemo, n_vocab=64, n_embd=16, n_experts=8,
    n_experts_per_tok=2, 2 个 MoE 层 blk.0/blk.1）
  - token_embd: 64 x 16 f32（N-gram 嵌入表来源）
  - blk.0.ffn_gate: 8 x 16 f32（路由表，专家=行）
  - blk.1.ffn_gate: 8 x 16 f32
  - blk.0.ffn_expert.w: 8 x 32 f32（专家权重表）
  - blk.0.expert_hotness: 8 x 2 f32（热度表，模拟携带的历史统计）
  - 一个不相关的 blk.0.attn_q.weight: 16 x 16 f32（应被跳过）

生成结果可被 tools/extract_sidecar.py 提取，被 tools/sidecar_verify.py 校验，
被 tools/expert_hotness.py 做热度模拟。
"""
from __future__ import annotations

import os
import random
import struct


def _w_str(b: bytearray, s: str) -> None:
    enc = s.encode("utf-8")
    b += struct.pack("<q", len(enc)) + enc


def _w_kv_f32(b: bytearray, name: str, v: float) -> None:
    _w_str(b, name)
    b += struct.pack("<I", 1) + struct.pack("<f", v)


def _w_kv_i32(b: bytearray, name: str, v: int) -> None:
    _w_str(b, name)
    b += struct.pack("<I", 0) + struct.pack("<i", v)


def _w_kv_str(b: bytearray, name: str, v: str) -> None:
    _w_str(b, name)
    b += struct.pack("<I", 3)
    _w_str(b, v)


def _w_kv_arr_f32(b: bytearray, name: str, vals: list) -> None:
    _w_str(b, name)
    b += struct.pack("<I", 4)          # 值类型：array
    b += struct.pack("<I", 1)          # 元素类型：f32
    b += struct.pack("<q", len(vals))  # 元素数量
    for v in vals:
        b += struct.pack("<f", v)


def _tensor(b: bytearray, name: str, shape: list, data: list[float],
            alignment: int = 3072, base: int = 0) -> int:
    """（已弃用）保留签名兼容；实际生成逻辑在 build_sample_gguf 内联实现。"""
    return base


def build_sample_gguf(out_path: str, seed: int = 1234) -> dict:
    random.seed(seed)
    n_vocab, n_embd, n_exp = 64, 16, 8

    kv = [
        ("general.architecture", _w_kv_str, "n_exdemo"),
        ("general.n_vocab", _w_kv_i32, n_vocab),
        ("general.n_embd", _w_kv_i32, n_embd),
        ("general.n_experts", _w_kv_i32, n_exp),
        ("general.n_experts_per_tok", _w_kv_i32, 2),
        ("general.n_layer", _w_kv_i32, 2),
    ]
    kv_bytes = bytearray()
    for name, fn, val in kv:
        fn(kv_bytes, name, val)
    _w_kv_arr_f32(kv_bytes, "general.embd_bias", [0.0] * 4)

    n_tensors = 6
    n_kv = len(kv) + 1

    # 先按顺序规划各张量，计算数据区内偏移
    spec = [
        ("token_embd", [n_vocab, n_embd]),
        ("blk.0.attn_q.weight", [n_embd, n_embd]),
        ("blk.0.ffn_gate", [n_exp, n_embd]),
        ("blk.1.ffn_gate", [n_exp, n_embd]),
        ("blk.0.ffn_expert.w", [n_exp, 32]),
        ("blk.0.expert_hotness", [n_exp, 2]),
    ]
    # GGUF 张量描述里的 offset 是「数据区内的字节偏移」，不是元素序号。
    # 样例张量全部为 f32，占用字节数 = 元素数 * 4。
    sizes = [s[1][0] * s[1][1] * 4 for s in spec]
    offsets, pos = [], 0
    for sz in sizes:
        offsets.append(pos)
        pos += sz

    # 头部（魔数 + 版本 + 张量描述区 + KV 区），数据区统一放末尾
    head2 = bytearray()
    head2 += b"GGUF"
    head2 += struct.pack("<I", 3)
    head2 += struct.pack("<Q", n_tensors)
    head2 += struct.pack("<Q", n_kv)
    head2 += kv_bytes
    for i, (name, shape) in enumerate(spec):
        _w_str(head2, name)
        head2 += struct.pack("<I", len(shape))
        for s in shape:
            head2 += struct.pack("<Q", s)
        head2 += struct.pack("<Q", offsets[i])  # write offset（v3）
        head2 += struct.pack("<Q", offsets[i])  # read offset（v3）
    data_region = bytearray()
    for i, (name, shape) in enumerate(spec):
        data = [random.random() * 2 - 1.0 for _ in range(shape[0] * shape[1])]
        if "expert_hotness" in name:
            data = [float(i * 10 + j) for i in range(n_exp) for j in range(2)]
        data_region += struct.pack(f"<{len(data)}f", *data)
    with open(out_path, "wb") as f:
        f.write(bytes(head2) + bytes(data_region))
    return {
        "n_vocab": n_vocab, "n_embd": n_embd, "n_experts": n_exp,
        "n_experts_per_tok": 2, "n_moe_layers": 2,
        "n_tensors": n_tensors, "n_kv": n_kv,
    }


def write_sample_corpus(out_path: str, n: int = 32) -> None:
    topics = [
        "the cat sat on the mat and watched the birds",
        "quantum computing will change cryptography forever",
        "deep learning models require large datasets",
        "expert mixture layers route tokens dynamically",
        "sidecar files store metadata separately",
        "the embedding table maps tokens to vectors",
        "routing weights determine expert activation",
        "hotness thresholds control resident experts",
        "git repositories track code changes over time",
        "llama cpp inference runs on cpu and gpu",
        "checksums verify file integrity end to end",
        "ngram embeddings capture local context patterns",
        "mixture of experts reduces compute per token",
        "resident experts stay in memory for speed",
        "dynamic loading frees unused expert weights",
        "corpus statistics guide expert selection",
        "verification commands must exit non zero on failure",
        "the patch adds new files without modifying old code",
        "cmake lists gain only minimal incremental changes",
        "tests keep the whole workflow reproducible",
        "hashes of source models bind the sidecar data",
        "routing tables map experts to gate weights",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        random.seed(7)
        for _ in range(n):
            f.write(random.choice(topics) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="tests/data/sample_model.gguf")
    ap.add_argument("--corpus", default="tests/data/sample_corpus.txt")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    info = build_sample_gguf(a.out)
    write_sample_corpus(a.corpus)
    print(f"[sample] wrote {a.out}: {info}")
    print(f"[sample] wrote {a.corpus}")

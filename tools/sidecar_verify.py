"""Sidecar 完整性校验（纯标准库）。

用法：
  python3 tools/sidecar_verify.py <file.sidecar> [--source model.gguf] [--strict]

校验内容（对应 SIDECAR_FORMAT.md 第 5 节）：
  1. 头部 JSON 可解析且 format_version == 1；
  2. 源 GGUF SHA-256 一致（提供 --source 时；否则 skipped）；
  3. 数据段长度与 SHA-256 一致；
  4. 每张表：边界（offset+size <= 数据段长度）、n_elements==prod(shape)、
     size_bytes==n_elements*esize(dtype)、逐表 SHA-256；
  5. 表名无重复、(kind, tensor_name) 无重复。

退出码：
  0 = 全部通过（打印 VERIFY OK）
  2 = 任一校验失败（打印所有失败项）
  1 = 文件不可读等运行错误
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lib as gl

HEADER_SIZE = 4096
FORMAT_VERSION = 1


def _read_head(path: str):
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
        data = f.read()
    if len(head) != HEADER_SIZE:
        raise ValueError(f"头部不足 {HEADER_SIZE} 字节（{len(head)}），文件被截断")
    text = head.split(b"\x00", 1)[0]
    return json.loads(text.decode("utf-8")), data


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify(path: str, source: str | None = None, strict: bool = False) -> list[str]:
    errors: list[str] = []
    head, data = _read_head(path)

    # 1. 格式版本
    if head.get("format_version") != FORMAT_VERSION:
        errors.append(f"format_version={head.get('format_version')!r} 不支持（期望 {FORMAT_VERSION}）")

    # 2. 源哈希
    if source:
        actual = gl.sha256_of_file(source)
        if actual != head.get("source", {}).get("sha256"):
            errors.append(f"源 GGUF 哈希不匹配：期望 {head.get('source', {}).get('sha256')[:16]}…，"
                          f"实际 {actual[:16]}…（{source}）")
    else:
        if strict:
            errors.append("--strict 模式下必须提供 --source")

    # 3. 数据段长度与哈希
    expected_len = head.get("checksums", {}).get("data_segment_length", -1)
    if expected_len >= 0 and len(data) != expected_len:
        errors.append(f"数据段长度不匹配：期望 {expected_len}，实际 {len(data)}（文件被截断或附加数据）")
    exp_sha = head.get("checksums", {}).get("data_segment_sha256")
    if exp_sha and _sha256_bytes(data) != exp_sha:
        errors.append("数据段 SHA-256 不匹配（内容被篡改）")

    # 4. 逐表校验
    seen_data_names = set()   # 有数据表的表名（重复才报错）
    seen_pairs = set()
    tables = head.get("tables", [])
    for i, tb in enumerate(tables):
        label = f"tables[{i}] {tb.get('name','?')}"
        if tb.get("kind") == "tensor_ref" or tb.get("size_bytes", 0) == 0:
            continue  # 参考表不参与数据校验（允许多条同名引用）
        if tb["name"] in seen_data_names:
            errors.append(f"{label}：表名重复")
        seen_data_names.add(tb["name"])
        pair = (tb.get("kind"), tb.get("tensor_name"))
        if pair in seen_pairs and tb.get("kind") in ("expert_routing", "expert_weights"):
            errors.append(f"{label}：(kind,tensor_name)={pair} 重复")
        seen_pairs.add(pair)

        es = gl.DTYPE_SIZES.get(tb.get("dtype"), 4)
        ne = tb.get("n_elements", 0)
        shape = tb.get("shape", [])
        prod = 1
        for x in shape:
            prod *= int(x)
        if prod != ne:
            errors.append(f"{label}：n_elements={ne} != prod(shape={shape})={prod}")
        size_bytes = ne * es
        if tb.get("size_bytes") != size_bytes:
            errors.append(f"{label}：size_bytes={tb.get('size_bytes')} != "
                          f"n_elements*esize({tb.get('dtype')})={size_bytes}")
        off = tb.get("offset", 0)
        if off + size_bytes > len(data):
            errors.append(f"{label}：边界越界 offset={off}+size={size_bytes} > 数据段长度 {len(data)}")
            continue
        seg = data[off:off + size_bytes]
        if _sha256_bytes(seg) != tb.get("sha256"):
            errors.append(f"{label}：表数据 SHA-256 不匹配（内容被篡改）")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Sidecar integrity verifier")
    ap.add_argument("sidecar")
    ap.add_argument("--source", default=None, help="源 GGUF 路径（用于校验哈希）")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    try:
        errors = verify(a.sidecar, source=a.source, strict=a.strict)
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"VERIFY ERROR: {e}", file=sys.stderr)
        return 1

    if errors:
        print(f"VERIFY FAIL ({len(errors)} 项):")
        for e in errors:
            print(f"  - {e}")
        return 2
    head, _ = _read_head(a.sidecar)
    n_tables = len(head.get("tables", []))
    print(f"VERIFY OK: {a.sidecar}")
    print(f"  tables={n_tables}, source_sha256: {'pass' if a.source else 'skipped（未提供 --source）'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""gguf 解析与 Sidecar 读写公共库（纯标准库，无第三方依赖）。

GGUF 二进制布局（参考 ggml/gguf 规范）：
  - 魔数 `GGUF`（4B）
  - 版本 u32（当前 2/3）
  - 张量数量 u64
  - 键值数量 u64
  - 键值对：str(name) + type(u32) + value
  - 张量描述：str(name) + n_dims(u32) + shape[dims] u64 each + 对齐 u64 + 偏移 u64
  - 张量数据区（ggml 数据）
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAGIC = b"GGUF"

# --- GGUF 值类型 ---
GGUF_TYPE_I32 = 0
GGUF_TYPE_F32 = 1
GGUF_TYPE_BOOL = 2
GGUF_TYPE_STRING = 3
GGUF_TYPE_ARRAY = 4
GGUF_TYPE_I64 = 5
GGUF_TYPE_F64 = 6
GGUF_TYPE_U32 = 7
GGUF_TYPE_U64 = 8

# 元素字节大小（用于 f32/f16/bf16/i32/i64/u32/u64/f8*/q8_0）
DTYPE_SIZES: Dict[str, int] = {
    "f32": 4, "f16": 2, "bf16": 2, "f64": 8,
    "i32": 4, "u32": 4, "i64": 8, "u64": 8,
    "f8_e5m2": 1, "f8_e4m3fn": 1, "q8_0": 1 + 32,  # q8_0 块大小 32+1 字节/32元素 => 1.03125
    "q4_0": 1 + 2 * 16,  # 按 32 元素 19 字节（近似，仅用于校验提示）
}


def _align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


@dataclass
class GGUFTensor:
    name: str
    ne: List[int]        # 各维元素数（与 ggml 相同，ne[0] 最内维）
    write_offset: int    # v3: write offset（数据区内偏移）
    read_offset: int     # v3: read offset
    offset: int          # 数据区内实际偏移（v3 取 write_offset）
    dtype: str = "f32"   # 由上层启发式识别，默认 f32
    nbytes: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_elements(self) -> int:
        n = 1
        for x in self.ne:
            n *= x
        return n

    @property
    def row_bytes(self) -> int:
        if not self.ne or self.ne[0] == 0:
            return 0
        elems_per_row = max(1, self.n_elements // self.ne[0])
        # f32/i32/u32 等定长 dtype 直接除；q* 类型按块近似
        es = DTYPE_SIZES.get(self.dtype, 4)
        return int(round(elems_per_row * es)) if es >= 1 else elems_per_row


@dataclass
class GGUFModel:
    path: str
    version: int
    tensors: List[GGUFTensor]
    metadata: Dict[str, Any]
    kv_count: int
    tensor_count: int
    data_offset: int = 0          # 张量数据区起点（绝对文件偏移）
    alignment: int = 3072

    def tensor(self, name: str) -> Optional[GGUFTensor]:
        for t in self.tensors:
            if t.name == name:
                return t
        return None


def _read_str(f) -> str:
    # GGUF 的字符串长度是 uint64（规范：str = u64 length + bytes），
    # 用有符号 <q 解析会把高位长度读成负数，f.read(负数) 会吞掉剩余文件。
    (n,) = struct.unpack("<Q", f.read(8))
    raw = f.read(n)
    return raw.decode("utf-8", errors="replace")


def _read_value(f, t: int) -> Any:
    if t == GGUF_TYPE_I32:
        return struct.unpack("<i", f.read(4))[0]
    if t == GGUF_TYPE_F32:
        return struct.unpack("<f", f.read(4))[0]
    if t == GGUF_TYPE_BOOL:
        return bool(f.read(1)[0])
    if t == GGUF_TYPE_STRING:
        return _read_str(f)
    if t == GGUF_TYPE_I64:
        return struct.unpack("<q", f.read(8))[0]
    if t == GGUF_TYPE_U64:
        return struct.unpack("<Q", f.read(8))[0]
    if t == GGUF_TYPE_F64:
        return struct.unpack("<d", f.read(8))[0]
    if t == GGUF_TYPE_U32:
        return struct.unpack("<I", f.read(4))[0]
    if t == GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (cnt,) = struct.unpack("<Q", f.read(8))
        return [_read_value(f, elem_type) for _ in range(cnt)]
    raise ValueError(f"unknown gguf value type {t}")


def parse_gguf(path: str, dtype_hint: Optional[str] = None) -> GGUFModel:
    """解析 GGUF 头部（魔数/版本/键值/张量描述）。张量 dtype 默认按提示或 f32。"""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"{path}: 不是 GGUF 文件（魔数 {magic!r}）")
        (version,) = struct.unpack("<I", f.read(4))
        (tensor_count,) = struct.unpack("<Q", f.read(8))
        (kv_count,) = struct.unpack("<Q", f.read(8))

        metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            k = _read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = _read_value(f, t)
            if isinstance(v, list):
                v = [int(x) if isinstance(x, int) else x for x in v]
            metadata[k] = v

        tensors: List[GGUFTensor] = []
        for _ in range(tensor_count):
            name = _read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            # GGUF v2: write_offset, read_offset（v3 起为两个 u64）
            if version >= 3:
                (w_off,) = struct.unpack("<Q", f.read(8))
                (r_off,) = struct.unpack("<Q", f.read(8))
                tensors.append(GGUFTensor(name=name, ne=ne, offset=w_off,
                                           write_offset=w_off, read_offset=r_off,
                                           dtype=dtype_hint or "f32"))
            else:
                (w_off,) = struct.unpack("<Q", f.read(8))
                (r_off,) = struct.unpack("<Q", f.read(8))
                tensors.append(GGUFTensor(name=name, ne=ne, offset=w_off,
                                           write_offset=w_off, read_offset=r_off,
                                           dtype=dtype_hint or "f32"))
        data_offset = f.tell()

    # 启发式推断 dtype：按 row_bytes 与 n_elements 的比例
    inferred = metadata.get("general.dtype") or "f32"
    for t in tensors:
        t.dtype = dtype_hint or _infer_dtype(t, inferred)
    return GGUFModel(path=path, version=version, tensors=tensors, metadata=metadata,
                      kv_count=kv_count, tensor_count=tensor_count,
                      data_offset=data_offset)


def _infer_dtype(t: GGUFTensor, fallback: str) -> str:
    """根据（若有）对齐提示或常见命名推断；未知时回退 fallback。"""
    return fallback


def sha256_of_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of_region(path: str, start: int, end: int) -> str:
    """对 [start, end) 字节区间计算 SHA-256（支持大文件分段）。"""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start
        while remaining > 0:
            chunk = f.read(min(1 << 20, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()

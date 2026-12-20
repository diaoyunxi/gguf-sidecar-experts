"""GGUF uint64 字段解析回归用例（纯标准库）。

    python3 tests/test_unsigned_gguf_values.py
"""
from __future__ import annotations

import io
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguf_lib as gl


class UnsignedValueTest(unittest.TestCase):
    def test_u64_metadata_value_keeps_high_bit(self):
        value = 2**64 - 1
        f = io.BytesIO(struct.pack("<Q", value))
        self.assertEqual(gl._read_value(f, gl.GGUF_TYPE_U64), value)

    def test_i64_metadata_value_stays_signed(self):
        f = io.BytesIO(struct.pack("<q", -42))
        self.assertEqual(gl._read_value(f, gl.GGUF_TYPE_I64), -42)

    def test_string_length_is_unsigned(self):
        payload = b"architecture"
        f = io.BytesIO(struct.pack("<Q", len(payload)) + payload)
        self.assertEqual(gl._read_str(f), "architecture")

    def test_array_count_is_unsigned(self):
        # 一个 U32 数组，元素个数写为 uint64
        f = io.BytesIO(struct.pack("<I", gl.GGUF_TYPE_U32) + struct.pack("<Q", 2)
                       + struct.pack("<I", 7) + struct.pack("<I", 9))
        self.assertEqual(gl._read_value(f, gl.GGUF_TYPE_ARRAY), [7, 9])


if __name__ == "__main__":
    unittest.main()

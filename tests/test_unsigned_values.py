"""GGUF 中 uint64 字段不能被按有符号整数解析的回归测试。

用法：
    python3 -m unittest discover -s tests -p 'test_*.py'
    bash tests/run_all.sh
"""
from __future__ import annotations

import io
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gguf_lib as gl


class UnsignedParsingTest(unittest.TestCase):
    def test_u64_value_keeps_high_bit(self):
        value = (1 << 63) + 5
        f = io.BytesIO(struct.pack("<Q", value))
        self.assertEqual(gl._read_value(f, gl.GGUF_TYPE_U64), value)

    def test_i64_value_stays_signed(self):
        f = io.BytesIO(struct.pack("<q", -7))
        self.assertEqual(gl._read_value(f, gl.GGUF_TYPE_I64), -7)

    def test_string_length_is_unsigned(self):
        payload = "abc".encode("utf-8")
        f = io.BytesIO(struct.pack("<Q", len(payload)) + payload)
        self.assertEqual(gl._read_str(f), "abc")

    def test_huge_array_count_is_not_silently_ignored(self):
        # 有符号解析会把 1<<63 变成负数，range(负数) 为空、静默返回空数组；
        # 按 uint64 解析时至少会因为读不到元素而报错，而不是吞掉损坏的元数据。
        f = io.BytesIO(
            struct.pack("<I", gl.GGUF_TYPE_U32) + struct.pack("<Q", 1 << 63)
        )
        with self.assertRaises(struct.error):
            gl._read_value(f, gl.GGUF_TYPE_ARRAY)


if __name__ == "__main__":
    unittest.main()

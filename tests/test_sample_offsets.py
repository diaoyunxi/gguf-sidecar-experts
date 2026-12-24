"""示例 GGUF 的张量 offset 必须是数据区内的字节偏移且互不重叠。

用法：
    python3 -m unittest discover -s tests -p 'test_*.py'
    bash tests/run_all.sh
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import gguf_lib as gl  # noqa: E402
from make_sample_gguf import build_sample_gguf  # noqa: E402


class SampleTensorOffsetTest(unittest.TestCase):
    def test_tensor_byte_regions_are_disjoint_and_in_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "sample_model.gguf")
            build_sample_gguf(path)
            model = gl.parse_gguf(path)
            file_size = os.path.getsize(path)
            occupied = []
            for t in model.tensors:
                # 样例张量均为 f32
                size = t.n_elements * 4
                start = model.data_offset + t.offset
                self.assertGreaterEqual(start, model.data_offset)
                self.assertLessEqual(start + size, file_size, f"{t.name} 超出文件末尾")
                for other_start, other_end, other_name in occupied:
                    overlap = start < other_end and other_start < start + size
                    self.assertFalse(overlap, f"{t.name} 与 {other_name} 的数据区重叠")
                occupied.append((start, start + size, t.name))
            self.assertTrue(occupied)


if __name__ == "__main__":
    unittest.main()

"""expert_meta 表行数回归用例：每层一行，不能按 gate 数×层数重复生成。

    python3 tests/test_expert_meta_rows.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "tools"))
sys.path.insert(0, ROOT)

import extract_sidecar
import gguf_lib as gl
from make_sample_gguf import build_sample_gguf


class ExpertMetaRowsTest(unittest.TestCase):
    def test_one_row_per_moe_layer(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sample.gguf")
            info = build_sample_gguf(path)
            model = gl.parse_gguf(path)
            header, _ = extract_sidecar.build_sidecar(model, path)

            layers = header["experts"]["moe_layers"]
            self.assertEqual(len(layers), info["n_moe_layers"])
            table = next(t for t in header["tables"] if t["name"] == "expert_meta")
            self.assertEqual(table["shape"], [len(layers), 3])
            self.assertEqual(table["n_elements"], len(layers) * 3)
            self.assertEqual(table["extra"]["layers_with_moe"], layers)


if __name__ == "__main__":
    unittest.main()

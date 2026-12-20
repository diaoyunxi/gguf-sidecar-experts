"""expert_meta 表应每层一行、且行内容与该层专家配置一致的回归测试。

用法：
    python3 -m unittest discover -s tests -p 'test_*.py'
    bash tests/run_all.sh
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER_SIZE = 4096


class ExpertMetaTableTest(unittest.TestCase):
    def setUp(self):
        self.source = ROOT / "tests/data/sample_model.gguf"
        self.sidecar = ROOT / "tests/data/sample_model.sidecar"
        self.corpus = ROOT / "tests/data/sample_corpus.txt"
        if not (self.source.exists() and self.corpus.exists()):
            subprocess.run(
                [sys.executable, "tests/make_sample_gguf.py", "-o", str(self.source),
                 "--corpus", str(self.corpus)],
                cwd=ROOT, check=True, capture_output=True, text=True)
        # 始终按当前代码重新提取，避免复用旧产物让回归用例失效
        subprocess.run(
            [sys.executable, "tools/extract_sidecar.py", str(self.source),
             "-o", str(self.sidecar), "--ngram-order", "2", "--quiet"],
            cwd=ROOT, check=True, capture_output=True, text=True)

    def test_one_row_per_moe_layer(self):
        raw = self.sidecar.read_bytes()
        head = json.loads(raw[:HEADER_SIZE].split(b"\x00", 1)[0].decode("utf-8"))
        metas = [t for t in head["tables"] if t["kind"] == "expert_metadata"]
        self.assertEqual(len(metas), 1)

        meta = metas[0]
        layers = head["experts"]["moe_layers"]
        self.assertEqual(meta["shape"], [len(layers), 3])
        self.assertEqual(meta["n_elements"], 3 * len(layers))

        data = raw[HEADER_SIZE + meta["offset"]:
                   HEADER_SIZE + meta["offset"] + meta["size_bytes"]]
        values = struct.unpack(f"<{meta['n_elements']}i", data)
        for i, layer in enumerate(layers):
            self.assertEqual(values[3 * i], layer)
            self.assertEqual(values[3 * i + 1], head["experts"]["n_experts"])
            self.assertEqual(values[3 * i + 2], head["experts"]["n_experts_per_tok"])


if __name__ == "__main__":
    unittest.main()

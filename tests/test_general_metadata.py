"""提取结果应反映 GGUF 的 general.* 元数据，而不是退化默认值的回归测试。

用法：
    python3 -m unittest discover -s tests -p 'test_*.py'
    bash tests/run_all.sh
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER_SIZE = 4096


class GeneralMetadataTest(unittest.TestCase):
    def setUp(self):
        self.source = ROOT / "tests/data/sample_model.gguf"
        self.corpus = ROOT / "tests/data/sample_corpus.txt"
        self.sidecar = ROOT / "tests/data/sample_model.sidecar"
        if not (self.source.exists() and self.corpus.exists()):
            subprocess.run(
                [sys.executable, "tests/make_sample_gguf.py", "-o", str(self.source),
                 "--corpus", str(self.corpus)],
                cwd=ROOT, check=True, capture_output=True, text=True)
        subprocess.run(
            [sys.executable, "tools/extract_sidecar.py", str(self.source),
             "-o", str(self.sidecar), "--ngram-order", "2", "--quiet"],
            cwd=ROOT, check=True, capture_output=True, text=True)
        self.head = json.loads(
            self.sidecar.read_bytes()[:HEADER_SIZE].split(b"\x00", 1)[0].decode("utf-8"))

    def test_architecture_from_general_key(self):
        self.assertEqual(self.head["architecture"], "n_exdemo")
        self.assertEqual(self.head["source"]["architecture"], "n_exdemo")

    def test_expert_counts_from_general_keys(self):
        self.assertEqual(self.head["experts"]["n_experts"], 8)
        self.assertEqual(self.head["experts"]["n_experts_per_tok"], 2)

    def test_vocab_size_from_general_key(self):
        ngram = [t for t in self.head["tables"] if t["kind"] == "ngram_embedding"]
        self.assertEqual(len(ngram), 1)
        self.assertEqual(ngram[0]["extra"]["vocab_size"], 64)
        self.assertEqual(ngram[0]["extra"]["hash_slots"], 64)


if __name__ == "__main__":
    unittest.main()

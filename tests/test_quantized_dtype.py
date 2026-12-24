"""量化 dtype 必须按块计算字节数，不能把「每块字节」当成「每元素字节」。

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
sys.path.insert(0, str(ROOT / "tools"))

import gguf_lib as gl  # noqa: E402

HEADER_SIZE = 4096


class QuantizedDtypeTest(unittest.TestCase):
    def test_block_dtype_sizes(self):
        self.assertEqual(gl.dtype_size_bytes("f32", 100), 400)
        self.assertEqual(gl.dtype_size_bytes("f16", 100), 200)
        self.assertEqual(gl.dtype_size_bytes("q8_0", 32), 33)
        self.assertEqual(gl.dtype_size_bytes("q8_0", 64), 66)
        self.assertEqual(gl.dtype_size_bytes("q8_0", 1), 33)
        self.assertEqual(gl.dtype_size_bytes("q4_0", 33), 66)

    def test_extract_and_verify_with_q8_0(self):
        source = ROOT / "tests/data/sample_model.gguf"
        corpus = ROOT / "tests/data/sample_corpus.txt"
        if not (source.exists() and corpus.exists()):
            subprocess.run(
                [sys.executable, "tests/make_sample_gguf.py", "-o", str(source),
                 "--corpus", str(corpus)],
                cwd=ROOT, check=True, capture_output=True, text=True)
        out = ROOT / "tests/data/q8_0_model.sidecar"
        cp = subprocess.run(
            [sys.executable, "tools/extract_sidecar.py", str(source),
             "-o", str(out), "--dtype", "q8_0", "--quiet"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stderr)

        verify = subprocess.run(
            [sys.executable, "tools/sidecar_verify.py", str(out), "--source", str(source)],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)

        head = json.loads(out.read_bytes()[:HEADER_SIZE].split(b"\x00", 1)[0].decode("utf-8"))
        for tb in head["tables"]:
            if tb["kind"] == "tensor_ref" or tb["size_bytes"] == 0:
                continue
            self.assertEqual(
                tb["size_bytes"], gl.dtype_size_bytes(tb["dtype"], tb["n_elements"]),
                tb["name"])


if __name__ == "__main__":
    unittest.main()

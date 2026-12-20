"""退化到 uniform 路由时，热度报告必须是合法且数值有限的 JSON。

用法：
    python3 tests/test_hotness_fallback.py    # 缺示例数据时自动先生成
    bash tests/run_all.sh                    # 全链路测试
"""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER_SIZE = 4096


class FallbackReportTest(unittest.TestCase):
    def setUp(self):
        self.sidecar = ROOT / "tests/data/sample_model.sidecar"
        self.corpus = ROOT / "tests/data/sample_corpus.txt"
        self.source = ROOT / "tests/data/sample_model.gguf"
        if not (self.sidecar.exists() and self.corpus.exists() and self.source.exists()):
            # clean checkout 下不能跳过：自己生成所需 fixtures，保证回归用例总会执行
            subprocess.run(
                [sys.executable, "tests/make_sample_gguf.py", "-o", str(self.source),
                 "--corpus", str(self.corpus)],
                cwd=ROOT, check=True, capture_output=True, text=True)
            subprocess.run(
                [sys.executable, "tools/extract_sidecar.py", str(self.source),
                 "-o", str(self.sidecar), "--ngram-order", "2"],
                cwd=ROOT, check=True, capture_output=True, text=True)
        self.assertTrue(self.sidecar.exists() and self.corpus.exists() and self.source.exists())

    def test_no_non_finite_weights(self):
        raw = self.sidecar.read_bytes()
        head = json.loads(raw[:HEADER_SIZE].split(b"\x00", 1)[0].decode("utf-8"))
        head["tables"] = [t for t in head["tables"] if t["kind"] != "expert_routing"]
        patched = json.dumps(head, ensure_ascii=False, indent=2).encode("utf-8")
        self.assertLessEqual(len(patched), HEADER_SIZE)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            no_routing = td / "no_routing.sidecar"
            no_routing.write_bytes(patched.ljust(HEADER_SIZE, b"\x00") + raw[HEADER_SIZE:])
            out_dir = td / "report"
            cp = subprocess.run(
                [sys.executable, "tools/expert_hotness.py", str(no_routing),
                 "--corpus", str(self.corpus), "--out-dir", str(out_dir),
                 "--format", "json", "--quiet", "--source", str(self.source)],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stderr)

            text = (out_dir / "hotness_report.json").read_text(encoding="utf-8")
            self.assertNotIn("Infinity", text)
            self.assertNotIn("NaN", text)

            def reject_constant(value):
                raise AssertionError("报告含非标准 JSON 常量: " + value)

            report = json.loads(text, parse_constant=reject_constant)
            self.assertTrue(report["hotness_report"])
            for ex in report["hotness_report"]:
                for field in ("weight_sum", "weight_mean", "weight_min", "weight_max",
                              "hotness_score", "token_coverage"):
                    value = ex[field]
                    # Python bool 是 int 的子类，math.isfinite(True) 也为真；
                    # 必须确认是 JSON 数字且不是布尔，再检查有限性。
                    self.assertIsInstance(value, (int, float), (field, value))
                    self.assertNotIsInstance(value, bool, (field, value))
                    self.assertTrue(math.isfinite(value), (field, value))


if __name__ == "__main__":
    unittest.main()

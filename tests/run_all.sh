# 运行全链路测试（可复现）
set -e
cd "$(dirname "$0")/.."

echo "=== [1/8] 生成示例 GGUF 与语料 ==="
python3 tests/make_sample_gguf.py -o tests/data/sample_model.gguf \
        --corpus tests/data/sample_corpus.txt

echo "=== [2/8] 提取 Sidecar ==="
python3 tools/extract_sidecar.py tests/data/sample_model.gguf \
    -o tests/data/sample_model.sidecar --ngram-order 2

echo "=== [3/8] 完整性校验（正常，期望退出码 0） ==="
python3 tools/sidecar_verify.py tests/data/sample_model.sidecar \
    --source tests/data/sample_model.gguf

echo "=== [4/8] 篡改检测（期望非零退出码） ==="
cp tests/data/sample_model.sidecar /tmp/tampered_test.sidecar
printf '\x41' | dd of=/tmp/tampered_test.sidecar bs=1 seek=4096 conv=notrunc 2>/dev/null
if python3 tools/sidecar_verify.py /tmp/tampered_test.sidecar \
        --source tests/data/sample_model.gguf; then
    echo "ERROR: 篡改文件未触发校验失败！" >&2
    exit 1
fi

echo "=== [5/8] 截断检测（期望非零退出码） ==="
head -c 1000 tests/data/sample_model.sidecar > /tmp/truncated_test.sidecar
if python3 tools/sidecar_verify.py /tmp/truncated_test.sidecar; then
    echo "ERROR: 截断文件未触发校验失败！" >&2
    exit 1
fi

echo "=== [6/8] 专家热度测试（期望生成 JSON/CSV/Markdown） ==="
python3 tools/expert_hotness.py tests/data/sample_model.sidecar \
    --corpus tests/data/sample_corpus.txt \
    --out-dir tests/data/hotness_report \
    --format json,csv,md \
    --routing-mode topk --top-k 2 \
    --source tests/data/sample_model.gguf

echo "=== [7/8] 热度报告跨进程可复现性（不同 PYTHONHASHSEED） ==="
# 每次调用使用独立临时目录：两个 run_all.sh 并发时不会互相覆盖/截断对方的报告
REPRO_DIR="$(mktemp -d)"
trap 'rm -rf "$REPRO_DIR"' EXIT
for seed in 1 2; do
    PYTHONHASHSEED=$seed python3 tools/expert_hotness.py tests/data/sample_model.sidecar \
        --corpus tests/data/sample_corpus.txt \
        --out-dir "$REPRO_DIR/seed$seed" \
        --format json --routing-mode topk --top-k 2 --quiet \
        --source tests/data/sample_model.gguf
done
if ! cmp -s "$REPRO_DIR/seed1/hotness_report.json" \
           "$REPRO_DIR/seed2/hotness_report.json"; then
    echo "ERROR: 不同 PYTHONHASHSEED 下热度报告不一致！" >&2
    exit 1
fi

echo "=== [8/8] 无符号整数解析单元测试 ==="
python3 -m unittest discover -s tests -p 'test_*.py' -v

echo ""
echo "PASS: 全链路测试通过"
ls -la tests/data/

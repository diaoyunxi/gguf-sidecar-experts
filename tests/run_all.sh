# 运行全链路测试（可复现）
set -e
cd "$(dirname "$0")/.."

echo "=== [1/6] 生成示例 GGUF 与语料 ==="
python3 tests/make_sample_gguf.py -o tests/data/sample_model.gguf \
        --corpus tests/data/sample_corpus.txt

echo "=== [2/6] 提取 Sidecar ==="
python3 tools/extract_sidecar.py tests/data/sample_model.gguf \
    -o tests/data/sample_model.sidecar --ngram-order 2

echo "=== [3/6] 完整性校验（正常，期望退出码 0） ==="
python3 tools/sidecar_verify.py tests/data/sample_model.sidecar \
    --source tests/data/sample_model.gguf

echo "=== [4/6] 篡改检测（期望非零退出码） ==="
cp tests/data/sample_model.sidecar /tmp/tampered_test.sidecar
printf '\x41' | dd of=/tmp/tampered_test.sidecar bs=1 seek=4096 conv=notrunc 2>/dev/null
if python3 tools/sidecar_verify.py /tmp/tampered_test.sidecar \
        --source tests/data/sample_model.gguf; then
    echo "ERROR: 篡改文件未触发校验失败！" >&2
    exit 1
fi

echo "=== [5/6] 截断检测（期望非零退出码） ==="
head -c 1000 tests/data/sample_model.sidecar > /tmp/truncated_test.sidecar
if python3 tools/sidecar_verify.py /tmp/truncated_test.sidecar; then
    echo "ERROR: 截断文件未触发校验失败！" >&2
    exit 1
fi

echo "=== [6/6] 专家热度测试（期望生成 JSON/CSV/Markdown） ==="
python3 tools/expert_hotness.py tests/data/sample_model.sidecar \
    --corpus tests/data/sample_corpus.txt \
    --out-dir tests/data/hotness_report \
    --format json,csv,md \
    --routing-mode topk --top-k 2 \
    --source tests/data/sample_model.gguf

echo ""
echo "PASS: 全链路测试通过"
ls -la tests/data/

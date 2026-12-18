# GGUF Sidecar 专家/嵌入提取 · 校验 · 热度测试 · llama.cpp 集成

为现有 GGUF 模型提供「Sidecar 专家/嵌入提取 + 完整性校验 + 专家热度测试 + llama.cpp 动态专家加载集成」，
全部可复现、可校验。默认场景（无 Sidecar、未打补丁）行为不变。

## 目录结构

```
gguf-sidecar-experts/
├── tools/                      # Python 工具（纯标准库，Python 3.8+）
│   ├── gguf_lib.py             # GGUF 解析 + Sidecar 哈希公共库
│   ├── extract_sidecar.py      # 提取 Sidecar（含 N-gram 嵌入表与专家相关表）
│   ├── sidecar_verify.py       # 完整性校验 verify（失败退出码 2）
│   └── expert_hotness.py       # 专家热度测试（JSON/CSV/Markdown 报告）
├── sidecar_format/
│   └── SIDECAR_FORMAT.md       # Sidecar 文件格式规范（v1）
├── llama_cpp_integration/
│   ├── llama_cpp_overlay/      # 新增源码（以"只增加"原则 overlay 到 llama.cpp）
│   │   ├── src/llama_sidecar.cpp / .h
│   │   ├── gguf/gguf-sidecar.h
│   │   └── examples/dynamic_expert_demo.cpp
│   ├── patch/
│   │   └── llama_cpp_patch.diff   # 最小编译配置增量补丁（CMakeLists.txt / Makefile / params）
│   └── INTEGRATION.md          # 补丁应用与编译说明
├── tests/
│   ├── make_sample_gguf.py     # 生成可复现的最小 MoE 示例 GGUF 与语料
│   ├── run_all.sh              # 一键跑通 提取→校验→热度→负例 全流程
│   └── data/                  # 运行后生成（已 gitignore）
├── .gitignore
└── README.md
```

## 1. 安装 / 依赖

- Python 3.8+（仅标准库，无第三方依赖）。
- llama.cpp 集成部分需 C++17 与 CMake ≥ 3.14（由用户自行编译，本仓库不代编译）。

```bash
cd gguf-sidecar-experts
python3 -m py_compile tools/*.py   # 语法自检
```

## 2. 生成示例 GGUF 与语料（可复现）

```bash
python3 tests/make_sample_gguf.py -o tests/data/sample_model.gguf \
        --corpus tests/data/sample_corpus.txt
# 生成：sample_model.gguf（token_embd + blk.{0,1}.ffn_gate + blk.0.ffn_expert.w
#       + blk.0.expert_hotness + 一个无关 attn_q 张量）
#       与 32 行示例语料
```

## 3. 提取 Sidecar

```bash
python3 tools/extract_sidecar.py tests/data/sample_model.gguf \
    -o tests/data/sample_model.sidecar \
    --ngram-order 2            # N-gram 阶数；默认 2
# 输出示例（节选）：
#   [extract] tables=6 (data=5, ref=1), n_experts=8, moe_layers=[0, 1]
```

提取到的表（详见 `sidecar_format/SIDECAR_FORMAT.md`）：

| 表名 | kind | 来源 |
| --- | --- | --- |
| `token_embd` | `ngram_embedding` | 词表 N-gram 嵌入表 |
| `blk.0.ffn_gate` | `expert_routing` | 层 0 路由/权重表 |
| `blk.1.ffn_gate` | `expert_routing` | 层 1 路由/权重表 |
| `expert_meta` | `expert_metadata` | 专家元数据（打包 i32） |
| `blk.0.ffn_expert.w` | `expert_weights` | 专家权重表 |
| `blk.0.expert_hotness` | `expert_hotness` | 历史热度（若源模型携带） |
| `*.ref` | `tensor_ref` | 发现的其它专家相关张量引用 |

## 4. 完整性校验 verify

```bash
# 正常文件：期望 VERIFY OK，退出码 0
python3 tools/sidecar_verify.py tests/data/sample_model.sidecar \
    --source tests/data/sample_model.gguf

# 模拟篡改：翻转一个字节
cp tests/data/sample_model.sidecar /tmp/tampered.sidecar
printf '\x41' | dd of=/tmp/tampered.sidecar bs=1 seek=4096 conv=notrunc 2>/dev/null
python3 tools/sidecar_verify.py /tmp/tampered.sidecar --source tests/data/sample_model.gguf
# 期望：VERIFY FAIL（数据段 SHA-256 不匹配），退出码 2

# 截断：期望非零退出码
head -c 1000 tests/data/sample_model.sidecar > /tmp/truncated.sidecar
python3 tools/sidecar_verify.py /tmp/truncated.sidecar
# 期望：VERIFY FAIL / VERIFY ERROR，退出码 2 或 1
```

校验覆盖：源 GGUF 哈希、数据段长度/哈希、逐表边界（`offset+size <= data_len`）、
`n_elements == prod(shape)`、`size_bytes == n_elements * esize(dtype)`、逐表 SHA-256、
表名/`(kind,tensor_name)` 重复检查。

## 5. 专家热度测试

```bash
python3 tools/expert_hotness.py tests/data/sample_model.sidecar \
    --corpus tests/data/sample_corpus.txt \
    --out-dir tests/data/hotness_report \
    --format json,csv,md \
    --routing-mode topk --top-k 2 \
    --source tests/data/sample_model.gguf
# 生成：
#   tests/data/hotness_report/hotness_report.{json,csv,md}
# 每个专家条目包含：activation_count / routing_freq_top1 / token_coverage
# / weight_sum / weight_mean / weight_min / weight_max / hotness_score / hotness_rank
```

统计口径（可用参数指定）：`--routing-mode {topk,greedy,uniform}`、`--top-k N`、
`--token-delimiter`（默认按行）、`--out-dir`、`--format`。
报告首行输出最热专家，便于快速判断哪些专家适合常住。

## 6. 应用 llama.cpp 集成补丁（用户自行编译）

> 本仓库**不代替用户编译** llama.cpp。补丁遵循「只增加内容」原则：
> 新增文件放在 `llama_cpp_overlay/`，对现有非编译源码 **零修改**；
> 仅对 `CMakeLists.txt`、`Makefile`、`common/params.h`/`params.cpp`
> 做最小增量修改（新增 `--sidecar` 等参数声明），以统一 diff 交付。

```bash
cd /path/to/llama.cpp
git apply ../gguf-sidecar-experts/llama_cpp_integration/patch/llama_cpp_patch.diff
cp -r ../gguf-sidecar-experts/llama_cpp_integration/llama_cpp_overlay/src/* src/
cp -r ../gguf-sidecar-experts/llama_cpp_integration/llama_cpp_overlay/gguf/* gguf/

# 编译（用户执行）
cmake -B build -DGGUF_SIDECAR=ON -DLLAMA_CURL=OFF
cmake --build build --config Release -j
```

详细步骤与回退方法见 `llama_cpp_integration/INTEGRATION.md`。

## 7. 动态专家加载 & 常住专家控制示例

编译后，Sidecar 与模型同目录：

```bash
# 基本：加载 Sidecar，开启动态专家（无 Sidecar 时此参数无效，行为不变）
./build/bin/llama-cli -m model.gguf --sidecar model.sidecar --dynamic-experts

# 指定常住专家（spec：layer:expert_id 列表，逗号分隔；* 表示全层）
./build/bin/llama-cli -m model.gguf --sidecar model.sidecar \
    --dynamic-experts \
    --resident-experts "0:0,0:1,1:3" \
    --hotness-threshold 0.05 \
    --hotness-report hotness_report.json
# 语义：hotness_score >= 0.05 的专家自动加入常住集；
#       --resident-experts 中的专家强制常住；
#       其余专家按热度在内存压力下动态卸载。
```

完整参数与示例（含仅按热度阈值、仅按显式列表两种写法）见 `INTEGRATION.md` 第 4 节。

## 8. 一键跑通测试（可复现）

```bash
bash tests/run_all.sh
# 依次执行：生成示例 → 提取 → verify（正常+篡改+截断）→ 热度报告 → 输出 PASS
```

## 9. 验收对照

| 验收标准 | 对应命令/产物 |
| --- | --- |
| 示例 GGUF 提取 Sidecar，含 N-gram 与专家表 | `make_sample_gguf.py` + `extract_sidecar.py` |
| verify 通过正常文件、拒绝篡改/截断 | `sidecar_verify.py` + `tests/run_all.sh` 负例 |
| 热度测试输出每专家报告 | `expert_hotness.py` → `hotness_report.{json,csv,md}` |
| 应用补丁后用户可自行编译 | `patch/` + `INTEGRATION.md`（本仓库不代编译） |
| 文档化参数动态加载 + 热度控制常住 | `--sidecar` `--dynamic-experts` `--resident-experts` `--hotness-threshold` `--hotness-report` |
| 默认构建/无 Sidecar 不回归 | 补丁仅新增，`GGUF_SIDECAR` 关闭时 CMake 不加入新文件 |
| 仓库已提交并推送 | `gh repo create` + `git push`（见下方 Git 节） |

## 10. .gitignore 说明

忽略：`*.gguf`、`*.sidecar`、`build/`、`tests/data/`（运行产物）、凭据文件
（`*.pem`、`.env`、`*credential*`）与 IDE 临时文件。示例数据生成脚本已提交，
可一键复现，不需要提交大模型文件。

## 11. Git 与推送

```bash
gh auth status
cd gguf-sidecar-experts
git init && git add -A
git commit -m "feat: GGUF sidecar expert/embedding extraction + verify + hotness + llama.cpp dynamic loading"
gh repo create gguf-sidecar-experts --private --source . --remote origin
git push -u origin main
```

最终报告以：仓库 URL、分支（`main`）、提交哈希、关键验证命令（`bash tests/run_all.sh`）为准。

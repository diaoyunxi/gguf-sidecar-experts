# llama.cpp 动态专家加载集成（Sidecar）说明

本目录提供 llama.cpp 的 **Sidecar 专家/嵌入动态加载集成**：
- 新增文件（overlay，"只增加"原则，零修改现有非编译源码）；
- 最小编译配置增量补丁（CMake / Makefile，纯追加 hunk）；
- 文档化 CLI 参数：`--sidecar`、`--dynamic-experts`、`--resident-experts`、
  `--hotness-threshold`、`--hotness-report`；
- 无 Sidecar / 未启用时行为与未打补丁的 llama.cpp 完全一致（不回归）。

> 本仓库**不代替用户编译** llama.cpp。以下给出补丁应用方式、编译步骤与验证命令，
> 由用户在本机执行。

## 1. 文件清单

| 文件 | 作用 |
| --- | --- |
| `llama_cpp_overlay/gguf/gguf-sidecar.h/.cpp` | Sidecar 格式 C 加载 + SHA-256 校验（与 Python `sidecar_verify.py` 等价） |
| `llama_cpp_overlay/src/llama_sidecar.h/.cpp` | 动态专家管理：`DynamicExpertManager`、`ResidentSpec`、`HotnessConfig` |
| `llama_cpp_overlay/examples/dynamic_expert_demo.cpp` | 演示程序 `llama-sidecar-demo`（展示动态加载 + 热度控制常住专家） |
| `patch/llama_cpp_patch.diff` | 最小增量编译配置（CMakeLists.txt / Makefile 追加 hunk） |

## 2. 应用补丁

```bash
cd /path/to/llama.cpp          # 用户本地的 llama.cpp 仓库
git status                     # 确认工作区干净

# 拷贝新增文件（纯新增）
cp -r <repo>/llama_cpp_integration/llama_cpp_overlay/gguf/*  gguf/
cp -r <repo>/llama_cpp_integration/llama_cpp_overlay/src/*   src/
cp -r <repo>/llama_cpp_integration/llama_cpp_overlay/examples/* examples/

# 应用最小编译配置增量（只增加 CMakeLists.txt / Makefile 内容）
git apply <repo>/llama_cpp_integration/patch/llama_cpp_patch.diff
# 若因行号偏移 git apply 失败：打开 patch/llama_cpp_patch.diff，
# 将其中标注的 hunk 手动插入 CMakeLists.txt 与 Makefile 对应位置
# （原则：只增加，不改动任何现有非编译源码）
```

## 3. 编译（用户执行）

```bash
# 默认构建（不启用 Sidecar）——行为与未打补丁一致
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build --config Release -j

# 启用 Sidecar 动态专家
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGUF_SIDECAR=ON -DLLAMA_CURL=OFF
cmake --build build --config Release -j
# 新增产物：build/bin/llama-sidecar-demo
```

Makefile 路径（如使用 Make 构建）：

```bash
make -j llama-sidecar-demo   # 需先确认 Makefile 已应用补丁中的 target
```

## 4. 参数与示例

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--sidecar <path>` | Sidecar 文件路径；未提供 → 关闭动态专家，默认行为 | 无 |
| `--dynamic-experts` | 启用动态专家加载/卸载 | 关 |
| `--resident-experts <spec>` | 强制常住专家，`layer:expert` 逗号列表，`*` 表示全层 | 空 |
| `--hotness-threshold <value>` | `hotness_score >= value` 的专家自动加入常住集 | 0.0 |
| `--hotness-report <path>` | 热度报告 JSON（由 `tools/expert_hotness.py` 生成） | 无 |

示例：

```bash
# (a) 加载 Sidecar 并开启动态专家
./build/bin/llama-cli -m model.gguf \
    --sidecar model.sidecar --dynamic-experts

# (b) 指定 3 个专家强制常住，其余按热度阈值 0.05 控制
./build/bin/llama-cli -m model.gguf \
    --sidecar model.sidecar --dynamic-experts \
    --resident-experts "0:0,0:1,1:3" \
    --hotness-threshold 0.05 \
    --hotness-report hotness_report.json

# (c) 仅按热度阈值控制（不显式 pin）
./build/bin/llama-cli -m model.gguf \
    --sidecar model.sidecar --dynamic-experts \
    --hotness-threshold 0.08 \
    --hotness-report hotness_report.json

# (d) 演示程序（独立验证集成，无需完整推理）
./build/bin/llama-sidecar-demo \
    --sidecar tests/data/sample_model.sidecar \
    --source tests/data/sample_model.gguf \
    --dynamic-experts \
    --resident-experts "0:0,1:3" \
    --hotness-threshold 0.05 \
    --hotness-report tests/data/hotness_report/hotness_report.json
```

## 5. 验证命令

```bash
# 5.1 无 Sidecar 基线：默认构建直接运行，应输出与未打补丁一致
./build/bin/llama-cli -m model.gguf -p "hello" -n 8

# 5.2 有 Sidecar：校验失败应非零退出（模拟篡改）
cp tests/data/sample_model.sidecar /tmp/t.sidecar
printf '\x41' | dd of=/tmp/t.sidecar bs=1 seek=4096 conv=notrunc 2>/dev/null
./build/bin/llama-sidecar-demo --sidecar /tmp/t.sidecar \
    --source tests/data/sample_model.gguf --dynamic-experts
# 期望：打印校验失败，退出码 2

# 5.3 正常路径：退出码 0，打印常住专家清单
./build/bin/llama-sidecar-demo \
    --sidecar tests/data/sample_model.sidecar \
    --source tests/data/sample_model.gguf \
    --dynamic-experts \
    --hotness-threshold 0.05 \
    --hotness-report tests/data/hotness_report/hotness_report.json
```

## 6. 回退

```bash
cd /path/to/llama.cpp
git apply -R <repo>/llama_cpp_integration/patch/llama_cpp_patch.diff
rm src/llama_sidecar.cpp src/llama_sidecar.h \
   gguf/gguf-sidecar.cpp gguf/gguf-sidecar.h \
   examples/dynamic_expert_demo.cpp
```

## 7. 与 Python 工具链的对应关系

- 提取：`tools/extract_sidecar.py` → 生成 `*.sidecar`
- 校验：`tools/sidecar_verify.py` 与 C++ `gguf-sidecar.cpp` 校验逻辑等价
  （源哈希、数据段哈希、逐表边界 + SHA-256、表名重复）
- 热度：`tools/expert_hotness.py` 输出 `hotness_report.json`，
  C++ 侧 `apply_hotness_report()` 按 `hotness_score >= threshold` 更新常住集

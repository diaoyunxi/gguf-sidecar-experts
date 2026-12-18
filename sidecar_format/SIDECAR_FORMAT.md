# GGUF Sidecar 文件格式（版本 1）

Sidecar 是从 GGUF 模型文件中独立提取出的 **专家（expert）与嵌入（embedding）相关表** 的持久化容器。
设计目标：

- 与源 GGUF 文件解耦，可独立保存、加载、传输；
- 自带来源哈希与逐表校验信息，支持离线完整性校验（`verify`）；
- 记录 llama.cpp 动态专家加载所需的路由/权重/热度控制元数据；
- 文本头部（JSON）+ 二进制数据段布局，便于人类阅读元信息、便于程序按偏移读表。

---

## 1. 文件总体布局

```
Offset  0 .. N-1          文本头部（UTF-8 JSON，以单行或缩进 JSON 表示，末尾 0x00 填充到 4096 字节）
Offset  4096 .. 4096+S-1  二进制数据段（所有表的数据按 offset 字段顺序存放）
```

- 头部固定 4096 字节（不足补 `\x00`）。
- 数据段中每张表的 `offset` 均相对于 **数据段起点**（即 4096）。
- 文件尾部不做对齐填充；`size_bytes` 字段给出数据段精确长度，用于边界校验。

## 2. 头部 JSON 字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `format_version` | int | 格式版本，当前为 `1`。 |
| `created_utc` | string | ISO8601 UTC 时间戳。 |
| `source` | object | 来源 GGUF 信息：`path`（记录时的相对/绝对名，仅记录用）、`sha256`（源文件 SHA-256 十六进制小写）、`size_bytes`、`tensor_count`、`architecture`（如 `llama`、`deepseek-v3` 等）。 |
| `architecture` | string | 模型架构标识，与 GGUF `general.architecture` 一致。 |
| `experts` | object | 专家结构元数据（识别到 MoE 相关张量时填入）： |
| `experts.n_experts` | int | 每个路由位置（router slot）的专家总数。 |
| `experts.n_experts_per_tok` | int | 每 token 激活的专家数（top-k）。 |
| `experts.moe_layers` | int[] | 含 MoE FFN 的层号列表。 |
| `experts.gate_param` | string | 路由（gate）张量名（如 `blk.N.ffn_gate`）。 |
| `experts.expert_param_template` | string | 专家张量命名模板（如 `blk.{l}.ffn_{up,down,experts}.w`）。 |
| `tables` | array | 表清单，见第 3 节。 |
| `checksums` | object | 文件级校验：`data_segment_sha256`（数据段 SHA-256）；每张表另有自己的 `sha256`。 |
| `generator` | string | 生成工具名与版本（如 `gguf-sidecar-tools/0.1.0`）。 |

## 3. 表条目（`tables[]`）

每张表一个条目：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `name` | string | 表名，见第 4 节命名规范。 |
| `kind` | string | 表类别：`ngram_embedding` / `expert_metadata` / `expert_index` / `expert_routing` / `expert_weights` / `expert_hotness` / `tensor_ref`。 |
| `tensor_name` | string | 对应的 GGUF 张量名（如 `embd`、`blk.0.ffn_gate.weight`）；非张量表为 `""`。 |
| `dtype` | string | 元素类型：`f32`、`f16`、`bf16`、`i32`、`i64`、`f8_e5m2`、`f8_e4m3fn`、`q8_0` 等（沿用 GGUF 类型名）。 |
| `shape` | int[] | 形状（行主序记录 GGUF 的 `shape[]` 反向语义：`shape[0]` = 最内维/列数）。 |
| `n_elements` | int | `prod(shape)`，校验用。 |
| `row_bytes` | int | 单行字节数（`n_elements / shape[0]` 的乘积换算结果，由 dtype 决定）。 |
| `size_bytes` | int | `n_elements * element_size(dtype)`。 |
| `offset` | int | 在数据段中的字节偏移（相对 4096）。 |
| `sha256` | string | 该表数据段 SHA-256。 |
| `extra` | object | 类别专属附加信息（见下）。 |

### 表类别与 `extra`

- **`ngram_embedding`**（N-gram 嵌入表）
  - `extra.vocab_size`：词表大小；
  - `extra.ngram_order`：n 值（如 2、3），若来源仅有单层 embedding，则记录为 1 并按 `vocab_size x n_embd` 存储，由工具按 n 扩展为哈希槽；
  - `extra.hash_slots`（可选）：n-gram 哈希槽数；
  - `extra.hash_seed`（可选）：哈希种子。
- **`expert_metadata`**
  - `extra.expert_count`、`extra.layers_with_moe`、`extra.expert_param_names`（示例专家张量名列表，最多 64 条）。
- **`expert_index`**
  - 每专家一行：`[layer, expert_id, weight_offset_in_gguf_tensor_space]`，dtype 为 `i32` 三元组打包；
  - `extra.rows`、`extra.columns`。
- **`expert_routing`**（路由/权重表）
  - 每路由位置一行：`[layer, slot, expert_id, gate_weight]`，`gate_weight` 为 f32；
  - 记录 gate 矩阵的按行展开（专家 → 权重）。
- **`expert_weights`**（专家热度/先验权重）
  - 每专家一行：`[layer, expert_id, weight]`；
  - 默认 1.0，可从训练侧先验或历史热度注入。
- **`expert_hotness`**（可选，若源模型携带热度统计）
  - `[layer, expert_id, activations, last_updated]`。
- **`tensor_ref`**
  - 提取过程中发现的其它专家相关张量的引用记录（不复制数据）：`extra.offset_in_gguf`、`extra.notes`。

## 4. 表命名规范

- 表名使用 `点分小写`，与 GGUF 张量名对齐：
  - `embd` / `token_embd`：N-gram 嵌入表（kind=`ngram_embedding`）；
  - `expert_meta`：专家元数据；
  - `expert_index`：专家索引；
  - `blk.<L>.ffn_gate`：路由表（kind=`expert_routing`）；
  - `expert_weights.<L>`：每层专家权重（kind=`expert_weights`）；
  - `expert_hotness.<L>`：热度表（若存在）。
- 每个 `blk.<L>.ffn_gate` 在 `tables[]` 中至多一条；重复即结构错误，`verify` 应失败。

## 5. 校验规则（verify 实现依据）

1. 头部可解析为 JSON，`format_version == 1`；
2. `source.sha256` 与给定源 GGUF（`--source`）计算值一致；未提供 `--source` 时跳过此条但标记 `skipped`；
3. 数据段长度 == 头部记录的 `checksums.data_segment_length`，且 `data_segment_sha256` 一致；
4. 每张表：`offset + size_bytes <= data_segment_length`（边界），`size_bytes == n_elements * element_size`，`n_elements == prod(shape)`，表数据 SHA-256 一致；
5. `tables[]` 中无重名、无同 kind 同 `tensor_name` 重复；
6. 任一失败 → 退出码 2 并打印所有失败项；全部通过 → 退出码 0 并打印 `VERIFY OK`。

## 6. 与 llama.cpp 集成的接口约定

llama.cpp 侧（见 `llama_cpp_integration/`）加载 Sidecar 时：

- 仅读取头部 JSON 与所需表数据，**不修改** GGUF 本体；
- `--sidecar <path>` 指定文件；加载前内部调用与 `tools/sidecar_verify.py` 相同逻辑（哈希 + 表结构）；
- 校验失败 → 打印错误并以非零退出码终止（与 `verify` 一致）；
- 无 `--sidecar` 时所有动态专家逻辑关闭，行为与未打补丁的 llama.cpp 完全一致。

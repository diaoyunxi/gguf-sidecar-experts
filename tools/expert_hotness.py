"""专家热度测试工具（纯标准库）。

给定语料 + 已提取的 Sidecar（含 expert_routing 表），在"无推理"条件下用
gate 权重表对语料样本做路由模拟，统计每个专家的激活次数、top1 路由频次、
token 覆盖、权重/概率分布，输出 JSON / CSV / Markdown 报告。

用法：
  python3 tools/expert_hotness.py model.sidecar \
      --corpus tests/data/sample_corpus.txt \
      --out-dir tests/data/hotness_report \
      [--format json,csv,md] \
      [--routing-mode topk|greedy|uniform] [--top-k 2] [--source model.gguf]

统计口径（可配置）：
  每个语料样本视作一次路由决策：以该样本哈希在对应层的 gate 向量（专家→权重）
  上模拟选择：
  - routing-mode=topk（默认）：取 gate 权重最高的 top-k 个专家，各自激活计数；
  - routing-mode=greedy：每样本选 gate 权重最大的 1 个专家；
  - routing-mode=uniform：均匀计入所有专家（基线对比）。
  指标：activation_count、routing_freq_top1、token_coverage（去重样本占比）、
  weight_sum/mean/min/max、hotness_score（占总激活比例）、hotness_rank。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sidecar_verify import verify
from gguf_lib import DTYPE_SIZES
from sidecar_verify import HEADER_SIZE, _read_head


def load_sidecar_data(path: str) -> tuple[dict, bytes, list[dict]]:
    head, data = _read_head(path)
    return head, data, head.get("tables", [])


def read_flat(path: str, data: bytes, table: dict, base: int = HEADER_SIZE) -> list[float]:
    """读取表数据段为 f32 列表（相对数据段偏移 table['offset']）。"""
    if table["dtype"] != "f32":
        return []
    seg = data[table["offset"]:table["offset"] + table["size_bytes"]]
    n = table["size_bytes"] // 4
    return list(struct.unpack(f"<{n}f", seg))


def stable_hash(text: str) -> int:
    """跨进程稳定的样本哈希。

    Python 内建 hash(str) 带随机盐（PYTHONHASHSEED），同一语料在不同进程里
    会映射到不同层，导致热度报告不可复现；这里改用 SHA-256 的前 8 字节。
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def main() -> int:
    ap = argparse.ArgumentParser(description="Expert hotness tester")
    ap.add_argument("sidecar")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out-dir", default="hotness_report")
    ap.add_argument("--format", default="json,csv,md")
    ap.add_argument("--routing-mode", default="topk", choices=["topk", "greedy", "uniform"])
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--token-delimiter", default="\n")
    ap.add_argument("--source", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    errors = verify(a.sidecar, source=a.source)
    if errors:
        print(f"sidecar 校验失败：{errors[:3]}", file=sys.stderr)
        return 2

    head, data, tables = load_sidecar_data(a.sidecar)
    routing_tables = [t for t in tables
                       if t["kind"] == "expert_routing" and t["dtype"] == "f32"
                       and t["size_bytes"] > 0]
    n_experts = head.get("experts", {}).get("n_experts", 0)
    if not routing_tables:
        print("警告：未找到 expert_routing f32 表，退化为 uniform 路由模拟", file=sys.stderr)

    with open(a.corpus, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    samples = [s for s in raw.split(a.token_delimiter) if s.strip()]
    n_tokens = len(samples)

    # 每层一张路由表：flat 展开为 [layer][expert] 的 gate 权重向量
    layer_gates = []
    for i, rt in enumerate(routing_tables):
        flat = read_flat(a.sidecar, data, rt)
        layer_gates.append((i, flat))

    activations = defaultdict(int)
    top1_freq = defaultdict(int)
    weight_sum = defaultdict(float)
    wmin = defaultdict(lambda: float("inf"))
    wmax = defaultdict(lambda: -float("inf"))
    hits = defaultdict(set)

    for si, sample in enumerate(samples):
        if not layer_gates:
            for e in range(max(n_experts, 1)):
                activations[(0, e)] += 1
                hits[(0, e)].add(si)
            continue
        layer_idx = stable_hash(sample) % len(layer_gates)
        _tag, flat = layer_gates[layer_idx]
        n_cols = max(n_experts, 1) if n_experts else 0
        # gate 矩阵按行存：n_rows x n_cols（f32）
        row = None
        if n_cols > 0:
            row = flat[:n_cols]  # 取第一行专家权重向量（每层一个 router）
        if row is None or len(row) < n_cols:
            for e in range(max(n_experts, 1)):
                activations[(layer_idx, e)] += 1
                hits[(layer_idx, e)].add(si)
            continue
        if a.routing_mode == "uniform":
            picks = list(range(len(row)))
        elif a.routing_mode == "greedy":
            picks = [row.index(max(row))]
        else:
            picks = sorted(range(len(row)), key=lambda i: row[i],
                            reverse=True)[:a.top_k]
        for e in picks:
            key = (layer_idx, e)
            w = row[e]
            activations[key] += 1
            if picks[0] == e:
                top1_freq[key] += 1
            weight_sum[key] += w
            wmin[key] = min(wmin[key], w)
            wmax[key] = max(wmax[key], w)
            hits[key].add(si)

    total_act = sum(activations.values()) or 1
    experts_out = []
    for key in sorted(activations):
        layer, e = key
        act = activations[key]
        # uniform 退化路径只累计命中次数，未写入权重统计；此时给出有限默认值，
        # 避免把 inf/-inf 写进报告（JSON 中会出现非标准的 Infinity/-Infinity）
        wmin_v = wmin.get(key, float("inf"))
        wmax_v = wmax.get(key, float("-inf"))
        experts_out.append({
            "layer": layer, "expert_id": e,
            "activation_count": act,
            "routing_freq_top1": top1_freq.get(key, 0),
            "token_coverage": len(hits[key]) / max(n_tokens, 1),
            "token_coverage_abs": len(hits[key]),
            "weight_sum": weight_sum[key],
            "weight_mean": weight_sum[key] / act,
            "weight_min": wmin_v if math.isfinite(wmin_v) else 0.0,
            "weight_max": wmax_v if math.isfinite(wmax_v) else 0.0,
            "hotness_score": act / total_act,
        })
    experts_out.sort(key=lambda x: (-x["hotness_score"], x["layer"], x["expert_id"]))
    for rank, ex in enumerate(experts_out):
        ex["hotness_rank"] = rank + 1

    summary = {
        "corpus_path": os.path.abspath(a.corpus),
        "n_samples": n_tokens,
        "routing_mode": a.routing_mode,
        "top_k": a.top_k,
        "n_experts_total": n_experts or len({x["expert_id"] for x in experts_out}),
        "n_experts_observed": len(experts_out),
        "total_activations": total_act,
        "hotness_report": experts_out,
    }

    os.makedirs(a.out_dir, exist_ok=True)
    fmts = [x.strip() for x in a.format.split(",") if x.strip()]
    out_files = []
    if "json" in fmts:
        p = os.path.join(a.out_dir, "hotness_report.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        out_files.append(p)
    if "csv" in fmts:
        p = os.path.join(a.out_dir, "hotness_report.csv")
        cols = list(experts_out[0].keys()) if experts_out else [
            "layer", "expert_id", "hotness_score"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=cols)
            wtr.writeheader()
            for e in experts_out:
                wtr.writerow(e)
        out_files.append(p)
    if "md" in fmts:
        p = os.path.join(a.out_dir, "hotness_report.md")
        with open(p, "w", encoding="utf-8") as f:
            f.write("# 专家热度报告\n\n")
            f.write(f"- 语料：`{a.corpus}`（{n_tokens} 样本）\n")
            f.write(f"- 路由模式：{a.routing_mode}（top-k={a.top_k}）\n")
            f.write(f"- 观测专家数：{len(experts_out)} / 总计 {summary['n_experts_total']}\n")
            f.write(f"- 总激活次数：{total_act}\n\n")
            f.write("| 排名 | 层 | 专家 | 激活次数 | top1 路由 | token 覆盖 | 权重均值 | 热度 |\n")
            f.write("| --- | --- | --- | --- | --- | --- | --- | --- |\n")
            for e in experts_out[:100]:
                f.write(f"| {e['hotness_rank']} | {e['layer']} | {e['expert_id']} | "
                         f"{e['activation_count']} | {e['routing_freq_top1']} | "
                         f"{e['token_coverage']:.4f} | {e['weight_mean']:.4f} | "
                         f"{e['hotness_score']:.4f} |\n")
            f.write("\n完整数据见 `hotness_report.json`。\n")
        out_files.append(p)

    if not a.quiet:
        print(f"[hotness] 语料样本={n_tokens}, 观测专家={len(experts_out)}, "
               f"总激活={total_act}, 模式={a.routing_mode}")
        for p in out_files:
            print(f"[hotness] 报告: {p}")
        if experts_out:
            top = experts_out[0]
            print(f"[hotness] 最热专家: L{top['layer']}/E{top['expert_id']} "
                   f"(hotness={top['hotness_score']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

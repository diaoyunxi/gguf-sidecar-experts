// src/llama_sidecar.h — Sidecar 加载 + 动态专家 + 常住专家（热度控制）API（仅新增）
//
// 设计（对应 README 第 7 节参数语义）：
//   - 无 Sidecar / 未启用 dynamic-experts 时，本模块全部为 no-op，行为与
//     未打补丁的 llama.cpp 完全一致（不回归）；
//   - Sidecar 校验失败 → 返回 false 并打印错误，调用方应以非零码退出；
//   - 常住专家集合 = (--resident-experts 显式指定) ∪ (hotness_score >= threshold 的专家)；
//     其余专家按内存压力动态加载/卸载（本示例中以标记位模拟，实际内存管理
//     交由 ggml 后端，此处提供接口与决策逻辑）。
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifdef GGUF_SIDECAR
#include "gguf-sidecar.h"

namespace llama_sidecar {

struct ResidentSpec {
    // "0:0,0:1,1:3" 或 "*:2"（全层专家 2）
    std::set<std::pair<int,int>> pinned;   // (layer, expert_id)
    bool has_wildcard = false;
    static ResidentSpec parse(const std::string & spec);
};

struct HotnessConfig {
    double threshold   = 0.0;     // hotness_score >= threshold → 自动常住
    std::string report;           // hotness_report.json 路径（可选）
    std::map<std::pair<int,int>, double> scores; // 若从报告载入
};

class DynamicExpertManager {
public:
    bool init(const std::string & sidecar_path,
              const std::string & source_gguf,
              bool dynamic_experts,
              const ResidentSpec & spec,
              const HotnessConfig & hot);

    bool is_resident(int layer, int expert_id) const;
    int  n_resident() const;
    void apply_hotness_report(const std::string & json_path, double threshold);

    gguf_sidecar::Sidecar sidecar;
    bool enabled = false;
    bool dynamic_experts = false;
    std::set<std::pair<int,int>> resident_set;
    HotnessConfig hot;

private:
    void build_default_resident_set(const gguf_sidecar::Sidecar & sc);
};

} // namespace llama_sidecar
#endif // GGUF_SIDECAR

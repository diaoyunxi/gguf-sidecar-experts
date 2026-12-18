// src/llama_sidecar.cpp — 动态专家/常住专家管理实现（仅新增）
#include "llama_sidecar.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#ifdef GGUF_SIDECAR

namespace llama_sidecar {

ResidentSpec ResidentSpec::parse(const std::string & spec) {
    ResidentSpec out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        auto colon = item.find(':');
        if (colon == std::string::npos) continue;
        std::string a = item.substr(0, colon);
        std::string b = item.substr(colon + 1);
        if (a == "*") {
            out.has_wildcard = true;
            out.pinned.insert({-1, std::stoi(b)});
        } else {
            out.pinned.insert({std::stoi(a), std::stoi(b)});
        }
    }
    return out;
}

bool DynamicExpertManager::init(const std::string & sidecar_path,
                                const std::string & source_gguf,
                                bool dynamic_experts,
                                const ResidentSpec & spec,
                                const HotnessConfig & hot) {
    std::string err;
    if (!gguf_sidecar::load_and_verify(sidecar_path, source_gguf, sidecar, err)) {
        fprintf(stderr, "[sidecar] 加载/校验失败: %s\n", err.c_str());
        return false;
    }
    this->dynamic_experts = dynamic_experts;
    this->hot = hot;
    enabled = dynamic_experts;
    build_default_resident_set(sidecar);

    // 显式 pin
    for (auto & [l, e] : spec.pinned) {
        if (l < 0) { // 全层
            for (int lay : sidecar.experts.moe_layers)
                resident_set.insert({lay, e});
        } else {
            resident_set.insert({l, e});
        }
    }
    return true;
}

void DynamicExpertManager::build_default_resident_set(const gguf_sidecar::Sidecar & sc) {
    // 默认：每层 top-1 gate 权重最高的专家（无热度报告时的基线）
    for (int layer : sc.experts.moe_layers) {
        const auto * rt = gguf_sidecar::find_routing_table(sc, layer);
        if (!rt) continue;
        auto w = sidecar.table_f32(*rt);
        int n_exp = sc.experts.n_experts > 0 ? sc.experts.n_experts : (int)w.size();
        if (n_exp <= 0) continue;
        int best = 0;
        for (int e = 1; e < n_exp; e++) if (w[e] > w[best]) best = e;
        resident_set.insert({layer, best});
    }
}

bool DynamicExpertManager::is_resident(int layer, int expert_id) const {
    if (!enabled) return false; // 未启用 → 走 llama.cpp 默认全量加载路径
    return resident_set.count({layer, expert_id}) > 0;
}

int DynamicExpertManager::n_resident() const {
    return (int)resident_set.size();
}

void DynamicExpertManager::apply_hotness_report(const std::string & json_path,
                                                  double threshold) {
    // 最小 JSON 解析：仅提取 hotness_report[] 中的 (layer, expert_id, hotness_score)
    std::ifstream f(json_path);
    if (!f) return;
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    auto pos = content.find("\"hotness_report\"");
    if (pos == std::string::npos) return;
    // 简单逐对象扫描
    size_t i = pos;
    while (true) {
        i = content.find("{", i + 1);
        if (i == std::string::npos || i > content.find("]", pos)) break;
        auto e = content.find("}", i);
        if (e == std::string::npos) break;
        std::string obj = content.substr(i, e - i + 1);
        auto grab = [&](const char * key) -> double {
            auto p = obj.find("\"" + std::string(key) + "\"");
            if (p == std::string::npos) return -1.0;
            p = obj.find(':', p);
            if (p == std::string::npos) return -1.0;
            p++;
            while (p < obj.size() && obj[p] == ' ') p++;
            auto seg = obj.substr(p);
            auto end = seg.find_first_of(",}");
            try { return std::stod(seg.substr(0, end)); } catch (...) { return -1.0; }
        };
        long double layer = grab("layer"), eid = grab("expert_id"), score = grab("hotness_score");
        if (score >= 0.0) {
            hot.scores[{(int)layer, (int)eid}] = score;
            if (score >= threshold)
                resident_set.insert({(int)layer, (int)eid});
        }
        i = e;
    }
}

} // namespace llama_sidecar

#endif // GGUF_SIDECAR

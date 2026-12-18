// examples/dynamic_expert_demo.cpp — 动态专家加载演示程序（仅新增）
//
// 编译（需先应用补丁并 -DGGUF_SIDECAR=ON）：
//   cmake -B build -DGGUF_SIDECAR=ON && cmake --build build --target llama-sidecar-demo
// 运行：
//   (build/bin/llama-sidecar-demo) 
//       --sidecar model.sidecar --source model.gguf \
//       --dynamic-experts \
//       --resident-experts "0:0,0:1,1:3" \
//       --hotness-threshold 0.05 \
//       --hotness-report hotness_report.json
//
// 无 --sidecar 时直接退出码 0，行为等价于未集成（不回归基线）。
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cstdlib>

#ifdef GGUF_SIDECAR
#include "llama_sidecar.h"
#endif

struct Args {
    std::string sidecar, source;
    bool dynamic = false;
    std::string resident_spec;
    double threshold = 0.0;
    std::string hotness_report;
};

static int usage() {
    fprintf(stderr,
        "用法: %s --sidecar <f> --source <gguf> [--dynamic-experts] "
        "[--resident-experts \"0:0,1:3\"] [--hotness-threshold V] [--hotness-report <json>]\n",
        "llama-sidecar-demo");
    return 1;
}

int main(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&](const char * opt) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s 需要参数\n", opt); exit(2); }
            return argv[++i];
        };
        if      (s == "--sidecar")            a.sidecar = next("--sidecar");
        else if (s == "--source")             a.source  = next("--source");
        else if (s == "--dynamic-experts")    a.dynamic = true;
        else if (s == "--resident-experts")   a.resident_spec = next("--resident-experts");
        else if (s == "--hotness-threshold") { a.threshold = std::atof(next("--hotness-threshold")); }
        else if (s == "--hotness-report")      a.hotness_report = next("--hotness-report");
        else if (s == "--help" || s == "-h")  return usage();
        else { fprintf(stderr, "未知参数: %s\n", s.c_str()); return usage(); }
    }

#ifdef GGUF_SIDECAR
    if (a.sidecar.empty()) {
        printf("[demo] 未提供 --sidecar：保持 llama.cpp 默认行为，直接退出（基线不回归）。\n");
        return 0;
    }
    llama_sidecar::DynamicExpertManager mgr;
    auto spec = llama_sidecar::ResidentSpec::parse(a.resident_spec);
    llama_sidecar::HotnessConfig hot;
    hot.threshold = a.threshold;
    hot.report    = a.hotness_report;
    if (!mgr.init(a.sidecar, a.source, a.dynamic, spec, hot)) {
        fprintf(stderr, "[demo] sidecar 初始化失败（校验未通过），退出码 2\n");
        return 2;
    }
    if (!a.hotness_report.empty())
        mgr.apply_hotness_report(a.hotness_report, a.threshold);

    printf("[demo] sidecar=%s dynamic=%s 常住专家数=%d（阈值=%.4f）\n",
           a.sidecar.c_str(), a.dynamic ? "on" : "off",
           mgr.n_resident(), a.threshold);
    for (int layer : mgr.sidecar.experts.moe_layers) {
        int n_exp = mgr.sidecar.experts.n_experts;
        for (int e = 0; e < n_exp; e++) {
            bool r = mgr.is_resident(layer, e);
            printf("  L%d E%d: %s\n", layer, e, r ? "常住" : "动态");
        }
    }
    return 0;
#else
    (void)a; (void)argc; (void)argv;
    fprintf(stderr, "此构建未启用 GGUF_SIDECAR，请重新编译（cmake -DGGUF_SIDECAR=ON）。\n");
    return 1;
#endif
}

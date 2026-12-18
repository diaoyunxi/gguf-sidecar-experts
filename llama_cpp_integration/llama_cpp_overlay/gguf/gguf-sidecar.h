/* gguf/gguf-sidecar.h — Sidecar 格式（v1）C 加载/校验接口（仅新增，不改现有 gguf 头）
 *
 * 与 Python 侧 tools/gguf_lib.py、sidecar_verify.py 行为一致：
 *  - 头部固定 4096 字节 JSON（format_version=1）
 *  - 数据段从偏移 4096 起，各表按 tables[].offset（相对数据段）存放
 *  - 校验失败 → gguf_sidecar_verify() 返回非零并填充 err，调用方应以非零退出码终止
 *
 * 无 Sidecar（不调用加载）时，llama.cpp 行为与未打补丁版本完全一致。
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <stdexcept>

namespace gguf_sidecar {

constexpr uint32_t HEADER_SIZE      = 4096;
constexpr int      FORMAT_VERSION   = 1;

enum class TableKind {
    NGRAM_EMBEDDING, EXPERT_METADATA, EXPERT_INDEX,
    EXPERT_ROUTING,  EXPERT_WEIGHTS,  EXPERT_HOTNESS, TENSOR_REF
};

struct Table {
    std::string name;
    std::string tensor_name;
    TableKind   kind      = TableKind::TENSOR_REF;
    std::string dtype     = "f32";
    std::vector<int64_t>  shape;
    int64_t   n_elements  = 0;
    int64_t   row_bytes   = 0;
    int64_t   size_bytes  = 0;
    int64_t   offset      = 0;     /* 相对数据段起点 */
    std::string sha256;
    /* 额外元数据（N-gram order、expert_count 等）以原始键保留 */
    std::map<std::string, std::string> extra;
};

struct ExpertsMeta {
    int   n_experts           = 0;
    int   n_experts_per_tok   = 0;
    std::vector<int> moe_layers;
    std::string gate_param;
    std::string expert_param_template;
};

struct Sidecar {
    int             format_version = 0;
    std::string     created_utc;
    std::string     source_sha256;
    int64_t         source_size_bytes = 0;
    std::string     architecture;
    ExpertsMeta     experts;
    std::vector<Table> tables;
    std::string     data_segment_sha256;
    int64_t         data_segment_length = 0;
    std::string     generator;
    std::string     path;            /* 文件路径（记录用） */

    /* 按需读取表数据（f32） */
    std::vector<float> table_f32(const Table & t) const;
};

/*
 * 加载并校验 Sidecar。
 *  - path:        sidecar 文件路径
 *  - source_gguf: 源 GGUF 路径（若为空则跳过源哈希校验，与 Python --strict 对应）
 *  - err:         失败时填充人类可读原因
 * 返回 true 表示加载+校验全部通过；false 时 err 非空，调用方应终止（非零退出）。
 */
bool load_and_verify(const std::string & path,
                     const std::string & source_gguf,
                     Sidecar & out,
                     std::string & err);

/* 仅校验已加载对象（对数据段重新哈希） */
bool verify_loaded(const Sidecar & sc, std::string & err);

/* 取 N-gram 嵌入表（ngram_embedding kind，首条） */
const Table * find_ngram_table(const Sidecar & sc);

/* 取某层路由表（expert_routing kind，tensor_name 前缀匹配 "blk.<layer>.ffn_gate"） */
const Table * find_routing_table(const Sidecar & sc, int layer);

/* 取专家权重表（expert_weights） */
const Table * find_weights_table(const Sidecar & sc, int layer);

} // namespace gguf_sidecar

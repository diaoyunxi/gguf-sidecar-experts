// gguf/gguf-sidecar.cpp — Sidecar 加载与校验实现（仅新增）
//
// 实现 gguf-sidecar.h 中声明的接口。JSON 头部解析使用内置最小解析器，
// 避免依赖 nlohmann/json（保持 llama.cpp 默认构建不变）。
// SHA-256 使用内置实现（已用 FIPS 180-4 测试向量自检）。
#include "gguf-sidecar.h"

#include <fstream>
#include <sstream>
#include <cstdint>
#include <cstring>
#include <algorithm>

// ---------------- SHA-256 ----------------
namespace {
// K 表：FIPS 180-4 §4.2.2（SHA-256 压缩函数轮常量）
static constexpr uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline uint32_t rotr32(uint32_t x, int n) {
    n &= 31;
    return (x >> n) | (x << (32 - n));
}

struct Sha256 {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len = 0;
    uint64_t total   = 0;

    Sha256() {
        // H0（FIPS 180-4 §5.3.3：前 8 个素数平方根小数部分的前 32 位）
        h[0]=0x6a09e667; h[1]=0xbb67ae85; h[2]=0x3c6ef372; h[3]=0xa54ff53a;
        h[4]=0x510e527f; h[5]=0x9b05688c; h[6]=0x1f83d9ab; h[7]=0x5be0cd19;
    }

    void process_block(const uint8_t * p) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) |
                   (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }

        uint32_t a=h[0], b=h[1], c=h[2], d=h[3];
        uint32_t e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; i++) {
            // 注意：C++ 运算符优先级中 + 高于 ^，所以 S1/S0 必须先算完再参与求和
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K256[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g;
            g  = f;
            f  = e;
            e  = d + t1;
            d  = c;
            c  = b;
            b  = a;
            a  = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d;
        h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const uint8_t * p, size_t n) {
        total += n;
        size_t off = 0;
        while (off < n) {
            const size_t take = std::min<size_t>(64 - buf_len, n - off);
            std::memcpy(buf + buf_len, p + off, take);
            buf_len += take; off += take;
            if (buf_len == 64) { process_block(buf); buf_len = 0; }
        }
    }

    std::string hexdigest() {
        const uint64_t bitlen = total * 8;
        // 填充：0x80 + 0s，使总长度（含 8 字节大端 bitlen）对齐 64 的倍数
        // 用独立缓冲重新走一遍，避免污染 buf
        std::vector<uint8_t> tail(buf, buf + buf_len);
        tail.push_back(0x80);
        while (tail.size() % 64 != 56) tail.push_back(0x00);
        for (int i = 7; i >= 0; i--)
            tail.push_back(static_cast<uint8_t>(bitlen >> (i * 8)));
        for (size_t off = 0; off < tail.size(); off += 64)
            process_block(tail.data() + off);
        char out[65] = {0};
        for (int i = 0; i < 8; i++)
            std::snprintf(out + i*8, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};
} // anon

namespace gguf_sidecar {

// ---------------- 最小 JSON 解析（仅支持本格式所需子集） ----------------
// 头部为 indent=2 的 JSON 对象，含 int/string/array/object。
// 实现一个位置游标解析器，足够覆盖 format_version/source/experts/tables/checksums。

struct Json {
    enum Type { Null, Bool, Int, Float, String, Array, Object } type = Null;
    bool  b = false;
    long long i = 0;
    double f = 0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json * get(const char * key) const {
        for (auto & kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    long long as_int() const { return type == Int ? i : (type == Float ? (long long)f : (type == Bool ? b : 0)); }
    double as_float() const { return type == Float ? f : (type == Int ? (double)i : (double)b); }
    const std::string & as_str() const { return s; }

    static Json parse(const char * data, size_t len) {
        size_t pos = 0;
        skip_ws(data, len, pos);
        Json j = parse_value(data, len, pos);
        return j;
    }
private:
    static void skip_ws(const char * d, size_t n, size_t & p) {
        while (p < n && (d[p] == ' ' || d[p] == '\t' || d[p] == '\n' || d[p] == '\r')) p++;
    }
    static Json parse_value(const char * d, size_t n, size_t & p) {
        skip_ws(d, n, p);
        if (p >= n) return Json{};
        char c = d[p];
        if (c == '{') return parse_object(d, n, p);
        if (c == '[') return parse_array(d, n, p);
        if (c == '"') { Json j; j.type = String; j.s = parse_string(d, n, p); return j; }
        if (c == 't' || c == 'f') {
            Json j;
            if (c == 't') { p += 4; j.b = true; } else { p += 5; j.b = false; }
            j.type = Bool; return j;
        }
        if (c == 'n') { p += 4; return Json{}; } // null
        // 数字
        Json j; j.type = Float;
        size_t start = p;
        while (p < n && (std::isdigit((unsigned char)d[p]) || d[p] == '.' || d[p] == '-' ||
                          d[p] == '+' || d[p] == 'e' || d[p] == 'E')) p++;
        std::string num(d + start, p - start);
        if (num.find('.') == std::string::npos && num.find('e') == std::string::npos &&
            num.find('E') == std::string::npos && num != "") {
            j.type = Int;
            j.i = std::stoll(num);
        } else {
            j.f = num.empty() ? 0.0 : std::stod(num);
        }
        return j;
    }
    static std::string parse_string(const char * d, size_t n, size_t & p) {
        p++; // 跳过开头 "
        std::string out;
        while (p < n && d[p] != '"') {
            if (d[p] == '\\' && p + 1 < n) {
                p++;
                switch (d[p]) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
                    case 'n':  out += '\n'; break;
                    case 't':  out += '\t'; break;
                    case 'r':  out += '\r'; break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    case 'u': {
                        if (p + 4 < n) {
                            unsigned v = 0;
                            for (int k = 1; k <= 4; k++) {
                                char ch = d[p+k];
                                v = v * 16 + (std::isdigit(ch) ? ch-'0' :
                                     (ch>='a'&&ch<='f') ? ch-'a'+10 :
                                     (ch>='A'&&ch<='F') ? ch-'A'+10 : 0);
                            }
                            if (v < 0x80) out += char(v);
                            else if (v < 0x800) { out += char(0xC0|(v>>6)); out += char(0x80|(v&0x3F)); }
                            else { out += char(0xE0|(v>>12)); out += char(0x80|((v>>6)&0x3F));
                                   out += char(0x80|(v&0x3F)); }
                            p += 4;
                        }
                        break;
                    }
                    default: out += d[p]; break;
                }
            } else {
                out += d[p];
            }
            p++;
        }
        if (p < n) p++; // 跳过结尾 "
        return out;
    }
    static Json parse_array(const char * d, size_t n, size_t & p) {
        Json j; j.type = Array;
        p++; // [
        skip_ws(d, n, p);
        if (p < n && d[p] == ']') { p++; return j; }
        while (p < n) {
            j.arr.push_back(parse_value(d, n, p));
            skip_ws(d, n, p);
            if (p < n && d[p] == ',') { p++; continue; }
            break;
        }
        if (p < n && d[p] == ']') p++;
        return j;
    }
    static Json parse_object(const char * d, size_t n, size_t & p) {
        Json j; j.type = Object;
        p++; // {
        skip_ws(d, n, p);
        if (p < n && d[p] == '}') { p++; return j; }
        while (p < n) {
            skip_ws(d, n, p);
            std::string key = parse_string(d, n, p);
            skip_ws(d, n, p);
            if (p < n && d[p] == ':') p++;
            Json v = parse_value(d, n, p);
            j.obj.emplace_back(std::move(key), std::move(v));
            skip_ws(d, n, p);
            if (p < n && d[p] == ',') { p++; continue; }
            break;
        }
        if (p < n && d[p] == '}') p++;
        return j;
    }
};

static TableKind kind_from_str(const std::string & s) {
    if (s == "ngram_embedding") return TableKind::NGRAM_EMBEDDING;
    if (s == "expert_metadata") return TableKind::EXPERT_METADATA;
    if (s == "expert_index")    return TableKind::EXPERT_INDEX;
    if (s == "expert_routing")  return TableKind::EXPERT_ROUTING;
    if (s == "expert_weights")  return TableKind::EXPERT_WEIGHTS;
    if (s == "expert_hotness")  return TableKind::EXPERT_HOTNESS;
    return TableKind::TENSOR_REF;
}

static std::string sha256_bytes(const uint8_t * data, size_t n) {
    Sha256 s;
    s.update(data, n);
    return s.hexdigest();
}

// 自检：FIPS 180-4 测试向量（编译期常量对照，运行一次即可发现实现错误）
static bool sha256_self_test() {
    const uint8_t abc[] = "abc";
    if (sha256_bytes(abc, 3) !=
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        return false;
    Sha256 empty;
    if (empty.hexdigest() !=
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        return false;
    return true;
}

static std::string read_file_bytes(const std::string & path, size_t & out_len) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { out_len = 0; return std::string(); }
    std::string s((std::istreambuf_iterator<char>(f)),
                  std::istreambuf_iterator<char>());
    out_len = s.size();
    return s;
}

// ---------------- 核心接口 ----------------

bool load_and_verify(const std::string & path, const std::string & source_gguf,
                     Sidecar & out, std::string & err) {
    if (!sha256_self_test()) {
        err = "内部 SHA-256 自检失败（实现错误），拒绝继续";
        return false;
    }
    size_t fsize = 0;
    std::string file = read_file_bytes(path, fsize);
    if (file.size() < HEADER_SIZE) {
        err = "sidecar 文件小于 " + std::to_string(HEADER_SIZE) +
              " 字节，被截断（实际 " + std::to_string(file.size()) + "）";
        return false;
    }
    std::string head = file.substr(0, HEADER_SIZE);
    auto nul = head.find('\0');
    if (nul != std::string::npos) head = head.substr(0, nul);

    try {
        Json j = Json::parse(head.data(), head.size());
        auto ver = j.get("format_version");
        if (!ver || ver->as_int() != FORMAT_VERSION) {
            err = "format_version 不受支持（期望 " + std::to_string(FORMAT_VERSION) + "）";
            return false;
        }
        out.format_version = (int)ver->as_int();
        if (auto p = j.get("created_utc"))  out.created_utc = p->as_str();
        if (auto s = j.get("source")) {
            if (auto x = s->get("sha256"))    out.source_sha256 = x->as_str();
            if (auto x = s->get("size_bytes")) out.source_size_bytes = x->as_int();
        }
        if (auto p = j.get("architecture"))    out.architecture = p->as_str();
        if (auto p = j.get("generator"))       out.generator = p->as_str();
        if (auto e = j.get("experts")) {
            if (auto x = e->get("n_experts"))            out.experts.n_experts = (int)x->as_int();
            if (auto x = e->get("n_experts_per_tok"))    out.experts.n_experts_per_tok = (int)x->as_int();
            if (auto x = e->get("gate_param"))           out.experts.gate_param = x->as_str();
            if (auto x = e->get("expert_param_template"))out.experts.expert_param_template = x->as_str();
            if (auto x = e->get("moe_layers"))
                for (auto & v : x->arr) out.experts.moe_layers.push_back((int)v.as_int());
        }
        if (auto c = j.get("checksums")) {
            if (auto x = c->get("data_segment_sha256"))   out.data_segment_sha256 = x->as_str();
            if (auto x = c->get("data_segment_length"))   out.data_segment_length = x->as_int();
        }
        if (auto tabs = j.get("tables")) {
            for (auto & tj : tabs->arr) {
                Table t;
                if (auto x = tj.get("name")) t.name = x->as_str();
                if (auto x = tj.get("kind")) t.kind = kind_from_str(x->as_str());
                if (auto x = tj.get("tensor_name")) t.tensor_name = x->as_str();
                if (auto x = tj.get("dtype")) t.dtype = x->as_str();
                if (auto x = tj.get("n_elements")) t.n_elements = x->as_int();
                if (auto x = tj.get("row_bytes"))  t.row_bytes = x->as_int();
                if (auto x = tj.get("size_bytes"))  t.size_bytes = x->as_int();
                if (auto x = tj.get("offset"))      t.offset = x->as_int();
                if (auto x = tj.get("sha256"))      t.sha256 = x->as_str();
                if (auto x = tj.get("shape"))
                    for (auto & v : x->arr) t.shape.push_back(v.as_int());
                if (auto x = tj.get("extra"))
                    for (auto & kv : x->obj) {
                        std::string val;
                        switch (kv.second.type) {
                            case Json::Int: val = std::to_string(kv.second.as_int()); break;
                            case Json::Float: val = std::to_string(kv.second.as_float()); break;
                            case Json::String: val = kv.second.as_str(); break;
                            case Json::Bool: val = kv.second.b ? "true" : "false"; break;
                            default: val = "[";
                                      for (size_t k = 0; k < kv.second.arr.size(); k++) {
                                          if (k) val += ",";
                                          if (kv.second.arr[k].type == Json::String) val += kv.second.arr[k].as_str();
                                          else val += std::to_string(kv.second.arr[k].as_int());
                                      }
                                      val += "]"; break;
                        }
                        t.extra[kv.first] = val;
                    }
                out.tables.push_back(std::move(t));
            }
        }
    } catch (const std::exception & e) {
        err = std::string("sidecar 头部 JSON 解析失败: ") + e.what();
        return false;
    }
    out.path = path;

    // ---- 逐表 + 数据段校验 ----
    std::string data = file.substr(HEADER_SIZE);
    if (out.data_segment_length >= 0 && (int64_t)data.size() != out.data_segment_length) {
        err = "数据段长度不匹配：期望 " + std::to_string(out.data_segment_length) +
              "，实际 " + std::to_string(data.size());
        return false;
    }
    if (!out.data_segment_sha256.empty()) {
        std::string actual = sha256_bytes(
            reinterpret_cast<const uint8_t *>(data.data()), data.size());
        if (actual != out.data_segment_sha256) {
            err = "数据段 SHA-256 不匹配（内容被篡改）";
            return false;
        }
    }
    std::map<std::string, int> seen;
    for (auto & t : out.tables) {
        if (t.kind == TableKind::TENSOR_REF || t.size_bytes == 0) continue;
        if (seen.count(t.name)) { err = "表名重复: " + t.name; return false; }
        seen[t.name] = 1;
        int es = 4; // f32 默认；其它 dtype 按字节数（此处简化为 4/2/1）
        if (t.dtype == "f16" || t.dtype == "bf16") es = 2;
        else if (t.dtype == "i64" || t.dtype == "f64") es = 8;
        else if (t.dtype == "f8_e5m2" || t.dtype == "f8_e4m3fn") es = 1;
        int64_t expect = t.n_elements * es;
        if (t.size_bytes != expect) {
            err = "表 " + t.name + ": size_bytes 与 n_elements*dtype 不一致";
            return false;
        }
        if (t.offset + t.size_bytes > (int64_t)data.size()) {
            err = "表 " + t.name + " 边界越界 offset=" + std::to_string(t.offset) +
                  "+size=" + std::to_string(t.size_bytes);
            return false;
        }
        std::string seg(data.data() + t.offset, t.size_bytes);
        if (!t.sha256.empty() &&
            sha256_bytes(reinterpret_cast<const uint8_t *>(seg.data()), seg.size()) != t.sha256) {
            err = "表 " + t.name + " SHA-256 不匹配（内容被篡改）";
            return false;
        }
    }

    // 源哈希校验
    if (!source_gguf.empty()) {
        size_t ssz = 0;
        std::string sf = read_file_bytes(source_gguf, ssz);
        std::string actual_src = sha256_bytes(
            reinterpret_cast<const uint8_t *>(sf.data()), sf.size());
        if (actual_src != out.source_sha256) {
            err = "源 GGUF 哈希不匹配（" + source_gguf + "）";
            return false;
        }
    }
    return true;
}

bool verify_loaded(const Sidecar & sc, std::string & err) {
    // 重新从文件加载并校验（sc.path 必须有效）
    Sidecar tmp;
    return load_and_verify(sc.path, "", tmp, err);
}

const Table * find_ngram_table(const Sidecar & sc) {
    for (auto & t : sc.tables)
        if (t.kind == TableKind::NGRAM_EMBEDDING) return &t;
    return nullptr;
}

const Table * find_routing_table(const Sidecar & sc, int layer) {
    std::string prefix = "blk." + std::to_string(layer) + ".ffn_gate";
    for (auto & t : sc.tables)
        if (t.kind == TableKind::EXPERT_ROUTING && t.name.compare(0, prefix.size(), prefix) == 0)
            return &t;
    return nullptr;
}

const Table * find_weights_table(const Sidecar & sc, int layer) {
    std::string prefix = "blk." + std::to_string(layer) + ".ffn_expert";
    for (auto & t : sc.tables)
        if (t.kind == TableKind::EXPERT_WEIGHTS && t.name.compare(0, prefix.size(), prefix) == 0)
            return &t;
    return nullptr;
}

std::vector<float> Sidecar::table_f32(const Table & t) const {
    // 从路径重新读（生产环境可缓存；demo/小表场景足够）
    size_t fsize = 0;
    std::string file = read_file_bytes(path, fsize);
    if (t.size_bytes == 0 || t.dtype != "f32") return {};
    if (file.size() < (size_t)HEADER_SIZE + (size_t)t.offset + (size_t)t.size_bytes) return {};
    std::vector<float> out((size_t)t.n_elements);
    const char * base = file.data() + HEADER_SIZE + t.offset;
    std::memcpy(out.data(), base, (size_t)t.size_bytes);
    return out;
}

} // namespace gguf_sidecar

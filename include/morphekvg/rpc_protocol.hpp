#pragma once

#include "morphekvg/morphekvg.hpp"
#include "morphekvg/property_index.hpp"

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace morphekvg {

static constexpr uint32_t kRpcMagic = 0x4D4B5647u;
static constexpr uint16_t kRpcVersion = 1u;
static constexpr size_t kRpcHeaderSize = 24u;
static constexpr uint32_t kRpcMaxPayloadBytes = 64u * 1024u * 1024u;

enum class RpcOpcode : uint8_t {
    Health        = 'H',
    GetNode       = 'G',
    PutNode       = 'P',
    DelNode       = 'D',
    ExecBatch     = 'B',
    OutNeighbors  = 'N',
    InNeighbors   = 'I',
    GetRawKey     = 'K',
    PrefixScan    = 'S',
    PropIndexScan = 'X',
    AtomicIncr    = '+',
    MultiRead     = 'M',
    ResumeQuery   = 'R',
    DendronQuery  = 'Q',
};

enum class RpcStatus : uint8_t {
    Ok             = 0,
    NotFound       = 1,
    InvalidFrame   = 2,
    BudgetExceeded = 3,
    InternalError  = 4,
    Unauthorized   = 5,
};

struct RpcHeader {
    RpcOpcode opcode = RpcOpcode::Health;
    uint8_t flags = 0;
    uint32_t cluster_id = 0;
    uint32_t payload_len = 0;
    uint64_t request_id = 0;
};

[[nodiscard]] inline bool is_valid_rpc_opcode(uint8_t op) noexcept {
    return telos_abi::morphekvg_rpc_is_valid_opcode(op);
}

[[nodiscard]] inline std::string encode_rpc_frame(const RpcHeader& hdr, std::string_view payload) {
    if (payload.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
        return {};
    }
    std::string frame(kRpcHeaderSize + payload.size(), '\0');
    const int64_t written = telos_abi::morphekvg_rpc_encode_header(
        static_cast<uint8_t>(hdr.opcode),
        hdr.flags,
        hdr.cluster_id,
        static_cast<uint32_t>(payload.size()),
        hdr.request_id,
        as_mut_slice(frame.data(), kRpcHeaderSize));
    if (written != static_cast<int64_t>(kRpcHeaderSize)) {
        return {};
    }
    if (!payload.empty()) {
        std::memcpy(frame.data() + kRpcHeaderSize, payload.data(), payload.size());
    }
    return frame;
}

[[nodiscard]] inline bool decode_rpc_frame(std::string_view frame,
                                           RpcHeader& out_hdr,
                                           std::string_view& out_payload) noexcept {
    if (frame.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    uint64_t fields[5] = {0, 0, 0, 0, 0};
    telos_abi::telos_mut_slice_u64 out5{fields, 5};
    const int64_t consumed = telos_abi::morphekvg_rpc_decode_header(as_slice(frame), out5);
    if (consumed != static_cast<int64_t>(kRpcHeaderSize)) {
        return false;
    }
    out_hdr.opcode = static_cast<RpcOpcode>(fields[0]);
    out_hdr.flags = static_cast<uint8_t>(fields[1]);
    out_hdr.cluster_id = static_cast<uint32_t>(fields[2]);
    out_hdr.payload_len = static_cast<uint32_t>(fields[3]);
    out_hdr.request_id = fields[4];
    out_payload = frame.substr(kRpcHeaderSize, out_hdr.payload_len);
    return true;
}

[[nodiscard]] inline std::string encode_rpc_response(RpcOpcode op,
                                                     RpcStatus status,
                                                     uint32_t cluster_id,
                                                     uint64_t req_id,
                                                     std::string_view payload) {
    if (payload.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
        return {};
    }
    RpcHeader hdr{};
    hdr.opcode = op;
    hdr.flags = static_cast<uint8_t>(status);
    hdr.cluster_id = cluster_id;
    hdr.payload_len = static_cast<uint32_t>(payload.size());
    hdr.request_id = req_id;
    return encode_rpc_frame(hdr, payload);
}

[[nodiscard]] inline bool decode_rpc_response(std::string_view frame,
                                              RpcStatus& out_status,
                                              uint64_t& out_req_id,
                                              std::string_view& out_payload) noexcept {
    RpcHeader hdr{};
    std::string_view payload;
    if (!decode_rpc_frame(frame, hdr, payload)) {
        return false;
    }
    if (hdr.flags > static_cast<uint8_t>(RpcStatus::Unauthorized)) {
        return false;
    }
    out_status = static_cast<RpcStatus>(hdr.flags);
    out_req_id = hdr.request_id;
    out_payload = payload;
    return true;
}

// ============================================================================
// Multi-Read & PropertyIndex RPC DTOs and Lite3 Codecs
// ============================================================================

enum class GraphReadKind : uint8_t {
    NodePayload  = 0,
    OutNeighbors = 1,
    InNeighbors  = 2,
    RawKey       = 3,
    PrefixScan   = 4,
};

struct GraphReadOp {
    GraphReadKind kind = GraphReadKind::NodePayload;
    uint64_t node_id = 0;
    std::string key_or_label;
    double min_weight = -999999.0;
    size_t limit = 100000;
};

struct GraphReadResult {
    bool found = false;
    std::string bytes;
    std::vector<uint64_t> neighbors;
    std::vector<std::pair<std::string, std::string>> kv_entries;
};

namespace rpc_detail {

inline std::span<const std::byte> as_bytes(std::string_view sv) noexcept {
    if (sv.empty()) return {};
    return {reinterpret_cast<const std::byte*>(sv.data()), sv.size()};
}

inline std::string bytes_to_string(std::span<const std::byte> b) {
    if (b.empty()) return {};
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

inline std::optional<std::string> try_read_binary_field(morphe::BufferView bv,
                                                        size_t ofs,
                                                        const morphe::HashedKey& hk) {
    if (auto b = bv.try_get_bytes(ofs, hk)) {
        return bytes_to_string(*b);
    }
    if (auto s = bv.try_get_str(ofs, hk)) {
        return std::string(*s);
    }
    return std::nullopt;
}

inline void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    dst[4] = static_cast<uint8_t>((v >> 32) & 0xFFu);
    dst[5] = static_cast<uint8_t>((v >> 40) & 0xFFu);
    dst[6] = static_cast<uint8_t>((v >> 48) & 0xFFu);
    dst[7] = static_cast<uint8_t>((v >> 56) & 0xFFu);
}

inline uint64_t read_u64_le(const uint8_t* src) noexcept {
    return (static_cast<uint64_t>(src[0])) |
           (static_cast<uint64_t>(src[1]) << 8) |
           (static_cast<uint64_t>(src[2]) << 16) |
           (static_cast<uint64_t>(src[3]) << 24) |
           (static_cast<uint64_t>(src[4]) << 32) |
           (static_cast<uint64_t>(src[5]) << 40) |
           (static_cast<uint64_t>(src[6]) << 48) |
           (static_cast<uint64_t>(src[7]) << 56);
}

} // namespace rpc_detail

inline void serialize_multi_read_request(std::span<const GraphReadOp> ops, morphe::Buffer& out) {
    using namespace morphe::literals;
    out.clear();
    out.init_object();
    const size_t arr_ofs = out.set_arr(0, "ops"_hk);
    for (const auto& op : ops) {
        const size_t obj_ofs = out.arr_append_obj(arr_ofs);
        out.set_i64(obj_ofs, "k"_hk, static_cast<int64_t>(op.kind));
        out.set_i64(obj_ofs, "n"_hk, static_cast<int64_t>(op.node_id));
        out.set_bytes(obj_ofs, "s"_hk, rpc_detail::as_bytes(op.key_or_label));
        out.set_f64(obj_ofs, "w"_hk, op.min_weight);
        out.set_i64(obj_ofs, "l"_hk, static_cast<int64_t>(op.limit));
    }
}

[[nodiscard]] inline bool deserialize_multi_read_request(morphe::BufferView bv,
                                                         std::vector<GraphReadOp>& out) {
    using namespace morphe::literals;
    out.clear();
    if (bv.size() < morphe::config::node_size) {
        return false;
    }
    const auto arr_ofs = bv.try_get_arr(0, "ops"_hk);
    if (!arr_ofs) {
        return false;
    }
    const uint32_t count = bv.arr_size(*arr_ofs);
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto obj_ofs = bv.arr_try_get_obj(*arr_ofs, i);
        if (!obj_ofs) {
            out.clear();
            return false;
        }
        const auto kind_v = bv.try_get_i64(*obj_ofs, "k"_hk);
        if (!kind_v || *kind_v < 0 || *kind_v > static_cast<int64_t>(GraphReadKind::PrefixScan)) {
            out.clear();
            return false;
        }
        GraphReadOp op{};
        op.kind = static_cast<GraphReadKind>(*kind_v);
        if (auto n = bv.try_get_i64(*obj_ofs, "n"_hk)) {
            op.node_id = static_cast<uint64_t>(*n);
        }
        if (auto s = rpc_detail::try_read_binary_field(bv, *obj_ofs, "s"_hk)) {
            op.key_or_label = std::move(*s);
        }
        if (auto w = bv.try_get_f64(*obj_ofs, "w"_hk)) {
            op.min_weight = *w;
        }
        if (auto l = bv.try_get_i64(*obj_ofs, "l"_hk)) {
            if (*l < 0) {
                out.clear();
                return false;
            }
            op.limit = static_cast<size_t>(*l);
        }
        out.push_back(std::move(op));
    }
    return true;
}

inline void serialize_multi_read_response(std::span<const GraphReadResult> res, morphe::Buffer& out) {
    using namespace morphe::literals;
    out.clear();
    out.init_object();
    const size_t arr_ofs = out.set_arr(0, "res"_hk);
    for (const auto& r : res) {
        const size_t obj_ofs = out.arr_append_obj(arr_ofs);
        out.set_bool(obj_ofs, "f"_hk, r.found);
        if (!r.bytes.empty()) {
            out.set_bytes(obj_ofs, "b"_hk, rpc_detail::as_bytes(r.bytes));
        }
        if (!r.neighbors.empty()) {
            std::vector<uint8_t> packed(r.neighbors.size() * sizeof(uint64_t));
            for (size_t i = 0; i < r.neighbors.size(); ++i) {
                rpc_detail::write_u64_le(packed.data() + i * sizeof(uint64_t), r.neighbors[i]);
            }
            out.set_bytes(obj_ofs, "n"_hk,
                          std::span<const std::byte>(reinterpret_cast<const std::byte*>(packed.data()),
                                                     packed.size()));
        }
        if (!r.kv_entries.empty()) {
            const size_t kv_arr = out.set_arr(obj_ofs, "kv"_hk);
            for (const auto& [k, v] : r.kv_entries) {
                const size_t kv_obj = out.arr_append_obj(kv_arr);
                out.set_bytes(kv_obj, "k"_hk, rpc_detail::as_bytes(k));
                out.set_bytes(kv_obj, "v"_hk, rpc_detail::as_bytes(v));
            }
        }
    }
}

[[nodiscard]] inline bool deserialize_multi_read_response(morphe::BufferView bv,
                                                          std::vector<GraphReadResult>& out) {
    using namespace morphe::literals;
    out.clear();
    if (bv.size() < morphe::config::node_size) {
        return false;
    }
    const auto arr_ofs = bv.try_get_arr(0, "res"_hk);
    if (!arr_ofs) {
        return false;
    }
    const uint32_t count = bv.arr_size(*arr_ofs);
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto obj_ofs = bv.arr_try_get_obj(*arr_ofs, i);
        if (!obj_ofs) {
            out.clear();
            return false;
        }
        const auto found = bv.try_get_bool(*obj_ofs, "f"_hk);
        if (!found) {
            out.clear();
            return false;
        }
        GraphReadResult r{};
        r.found = *found;
        if (auto b = rpc_detail::try_read_binary_field(bv, *obj_ofs, "b"_hk)) {
            r.bytes = std::move(*b);
        }
        if (auto nb = bv.try_get_bytes(*obj_ofs, "n"_hk)) {
            if (nb->size() % sizeof(uint64_t) != 0) {
                out.clear();
                return false;
            }
            const size_t ncount = nb->size() / sizeof(uint64_t);
            r.neighbors.reserve(ncount);
            const auto* raw = reinterpret_cast<const uint8_t*>(nb->data());
            for (size_t j = 0; j < ncount; ++j) {
                r.neighbors.push_back(rpc_detail::read_u64_le(raw + j * sizeof(uint64_t)));
            }
        }
        if (auto kv_arr = bv.try_get_arr(*obj_ofs, "kv"_hk)) {
            const uint32_t kv_count = bv.arr_size(*kv_arr);
            r.kv_entries.reserve(kv_count);
            for (uint32_t j = 0; j < kv_count; ++j) {
                const auto kv_obj = bv.arr_try_get_obj(*kv_arr, j);
                if (!kv_obj) {
                    out.clear();
                    return false;
                }
                auto k = rpc_detail::try_read_binary_field(bv, *kv_obj, "k"_hk);
                auto v = rpc_detail::try_read_binary_field(bv, *kv_obj, "v"_hk);
                if (!k || !v) {
                    out.clear();
                    return false;
                }
                r.kv_entries.emplace_back(std::move(*k), std::move(*v));
            }
        }
        out.push_back(std::move(r));
    }
    return true;
}

inline void serialize_prop_index_scan(std::string_view scope,
                                      const PropertyQuery& q,
                                      size_t limit,
                                      morphe::Buffer& out) {
    using namespace morphe::literals;
    out.clear();
    out.init_object();
    out.set_bytes(0, "sc"_hk, rpc_detail::as_bytes(scope));
    out.set_bytes(0, "a"_hk, rpc_detail::as_bytes(q.attr));
    out.set_i64(0, "op"_hk, static_cast<int64_t>(q.op));
    out.set_bytes(0, "v"_hk, rpc_detail::as_bytes(q.val));
    out.set_f64(0, "mn"_hk, q.num_min);
    out.set_f64(0, "mx"_hk, q.num_max);
    out.set_bool(0, "mni"_hk, q.min_inclusive);
    out.set_bool(0, "mxi"_hk, q.max_inclusive);
    out.set_i64(0, "l"_hk, static_cast<int64_t>(limit));
}

[[nodiscard]] inline bool deserialize_prop_index_scan(morphe::BufferView bv,
                                                      std::string& scope,
                                                      PropertyQuery& q,
                                                      size_t& limit) {
    using namespace morphe::literals;
    if (bv.size() < morphe::config::node_size) {
        return false;
    }
    auto sc = rpc_detail::try_read_binary_field(bv, 0, "sc"_hk);
    auto attr = rpc_detail::try_read_binary_field(bv, 0, "a"_hk);
    auto op_v = bv.try_get_i64(0, "op"_hk);
    auto lim_v = bv.try_get_i64(0, "l"_hk);
    if (!sc || !attr || !op_v || !lim_v) {
        return false;
    }
    if (*op_v < 0 || *op_v > static_cast<int64_t>(PropertyOp::UnitEq) || *lim_v < 0) {
        return false;
    }

    PropertyQuery parsed{};
    parsed.attr = std::move(*attr);
    parsed.op = static_cast<PropertyOp>(*op_v);
    if (auto v = rpc_detail::try_read_binary_field(bv, 0, "v"_hk)) {
        parsed.val = std::move(*v);
    }
    if (auto mn = bv.try_get_f64(0, "mn"_hk)) {
        parsed.num_min = *mn;
    }
    if (auto mx = bv.try_get_f64(0, "mx"_hk)) {
        parsed.num_max = *mx;
    }
    if (auto mni = bv.try_get_bool(0, "mni"_hk)) {
        parsed.min_inclusive = *mni;
    }
    if (auto mxi = bv.try_get_bool(0, "mxi"_hk)) {
        parsed.max_inclusive = *mxi;
    }

    scope = std::move(*sc);
    q = std::move(parsed);
    limit = static_cast<size_t>(*lim_v);
    return true;
}

} // namespace morphekvg

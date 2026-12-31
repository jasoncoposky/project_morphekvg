#pragma once

#include "morphekvg/morphekvg.hpp"
#include "morphekvg/property_index.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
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
    if (!is_valid_rpc_opcode(static_cast<uint8_t>(hdr.opcode)) ||
        payload.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
        return {};
    }
    std::string frame;
    frame.reserve(kRpcHeaderSize + payload.size());
    frame.resize(kRpcHeaderSize);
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
    frame.append(payload);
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

inline int64_t clamp_limit_i64(size_t limit) noexcept {
    return static_cast<int64_t>(
        std::min<size_t>(limit, static_cast<size_t>(std::numeric_limits<int64_t>::max())));
}

inline bool consume_byte_budget(size_t& total_bytes, size_t max_bytes, size_t add) noexcept {
    if (add > max_bytes - total_bytes) {
        return false;
    }
    total_bytes += add;
    return true;
}

inline bool read_optional_i64(morphe::BufferView bv,
                              size_t ofs,
                              const morphe::HashedKey& hk,
                              int64_t& out_val,
                              bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) {
        present = false;
        return true;
    }
    if (ty != morphe::Type::Int64) {
        return false;
    }
    const auto v = bv.try_get_i64(ofs, hk);
    if (!v) return false;
    out_val = *v;
    present = true;
    return true;
}

inline bool read_optional_f64(morphe::BufferView bv,
                              size_t ofs,
                              const morphe::HashedKey& hk,
                              double& out_val,
                              bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) {
        present = false;
        return true;
    }
    if (ty != morphe::Type::Float64) {
        return false;
    }
    const auto v = bv.try_get_f64(ofs, hk);
    if (!v) return false;
    out_val = *v;
    present = true;
    return true;
}

inline bool read_optional_bool(morphe::BufferView bv,
                               size_t ofs,
                               const morphe::HashedKey& hk,
                               bool& out_val,
                               bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) {
        present = false;
        return true;
    }
    if (ty != morphe::Type::Bool) {
        return false;
    }
    const auto v = bv.try_get_bool(ofs, hk);
    if (!v) return false;
    out_val = *v;
    present = true;
    return true;
}

inline bool read_optional_binary_view(morphe::BufferView bv,
                                      size_t ofs,
                                      const morphe::HashedKey& hk,
                                      std::string_view& out_sv,
                                      bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) {
        present = false;
        out_sv = {};
        return true;
    }
    if (ty == morphe::Type::Bytes) {
        const auto b = bv.try_get_bytes(ofs, hk);
        if (!b) return false;
        present = true;
        out_sv = b->empty() ? std::string_view{}
                            : std::string_view(reinterpret_cast<const char*>(b->data()), b->size());
        return true;
    }
    if (ty == morphe::Type::String) {
        const auto s = bv.try_get_str(ofs, hk);
        if (!s) return false;
        present = true;
        out_sv = *s;
        return true;
    }
    return false;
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
        out.set_i64(obj_ofs, "l"_hk, rpc_detail::clamp_limit_i64(op.limit));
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
    const size_t max_objs = bv.size() / morphe::config::node_size;
    const uint32_t count = bv.arr_size(*arr_ofs);
    if (count > max_objs) {
        return false;
    }
    out.reserve(count);
    size_t total_decoded_bytes = 0;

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

        int64_t n_val = 0;
        bool present = false;
        if (!rpc_detail::read_optional_i64(bv, *obj_ofs, "n"_hk, n_val, present)) {
            out.clear();
            return false;
        }
        if (present) {
            op.node_id = static_cast<uint64_t>(n_val);
        }

        std::string_view s_sv;
        if (!rpc_detail::read_optional_binary_view(bv, *obj_ofs, "s"_hk, s_sv, present)) {
            out.clear();
            return false;
        }
        if (present) {
            if (!rpc_detail::consume_byte_budget(total_decoded_bytes, bv.size(), s_sv.size())) {
                out.clear();
                return false;
            }
            if (!s_sv.empty()) {
                op.key_or_label.assign(s_sv.data(), s_sv.size());
            }
        }

        double w_val = 0.0;
        if (!rpc_detail::read_optional_f64(bv, *obj_ofs, "w"_hk, w_val, present)) {
            out.clear();
            return false;
        }
        if (present) {
            op.min_weight = w_val;
        }

        int64_t l_val = 0;
        if (!rpc_detail::read_optional_i64(bv, *obj_ofs, "l"_hk, l_val, present)) {
            out.clear();
            return false;
        }
        if (present) {
            if (l_val < 0) {
                out.clear();
                return false;
            }
            op.limit = static_cast<size_t>(l_val);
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
    const size_t max_objs = bv.size() / morphe::config::node_size;
    const uint32_t count = bv.arr_size(*arr_ofs);
    if (count > max_objs) {
        return false;
    }
    out.reserve(count);
    size_t total_kv_entries = 0;
    size_t total_decoded_bytes = 0;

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

        std::string_view b_sv;
        bool present = false;
        if (!rpc_detail::read_optional_binary_view(bv, *obj_ofs, "b"_hk, b_sv, present)) {
            out.clear();
            return false;
        }
        if (present) {
            if (!rpc_detail::consume_byte_budget(total_decoded_bytes, bv.size(), b_sv.size())) {
                out.clear();
                return false;
            }
            if (!b_sv.empty()) {
                r.bytes.assign(b_sv.data(), b_sv.size());
            }
        }

        const morphe::Type n_ty = bv.get_type_noexcept(*obj_ofs, "n"_hk);
        if (n_ty != morphe::Type::Invalid) {
            if (n_ty != morphe::Type::Bytes) {
                out.clear();
                return false;
            }
            const auto nb = bv.try_get_bytes(*obj_ofs, "n"_hk);
            if (!nb || (nb->size() % sizeof(uint64_t) != 0) ||
                !rpc_detail::consume_byte_budget(total_decoded_bytes, bv.size(), nb->size())) {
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

        const morphe::Type kv_ty = bv.get_type_noexcept(*obj_ofs, "kv"_hk);
        if (kv_ty != morphe::Type::Invalid) {
            if (kv_ty != morphe::Type::Array) {
                out.clear();
                return false;
            }
            const auto kv_arr = bv.try_get_arr(*obj_ofs, "kv"_hk);
            if (!kv_arr) {
                out.clear();
                return false;
            }
            const uint32_t kv_count = bv.arr_size(*kv_arr);
            if (kv_count > max_objs - total_kv_entries) {
                out.clear();
                return false;
            }
            total_kv_entries += kv_count;
            r.kv_entries.reserve(kv_count);
            for (uint32_t j = 0; j < kv_count; ++j) {
                const auto kv_obj = bv.arr_try_get_obj(*kv_arr, j);
                if (!kv_obj) {
                    out.clear();
                    return false;
                }
                std::string_view k_sv;
                bool k_present = false;
                std::string_view v_sv;
                bool v_present = false;
                if (!rpc_detail::read_optional_binary_view(bv, *kv_obj, "k"_hk, k_sv, k_present) ||
                    !k_present ||
                    !rpc_detail::read_optional_binary_view(bv, *kv_obj, "v"_hk, v_sv, v_present) ||
                    !v_present) {
                    out.clear();
                    return false;
                }
                if (!rpc_detail::consume_byte_budget(total_decoded_bytes, bv.size(), k_sv.size()) ||
                    !rpc_detail::consume_byte_budget(total_decoded_bytes, bv.size(), v_sv.size())) {
                    out.clear();
                    return false;
                }
                r.kv_entries.emplace_back(
                    k_sv.empty() ? std::string{} : std::string(k_sv.data(), k_sv.size()),
                    v_sv.empty() ? std::string{} : std::string(v_sv.data(), v_sv.size()));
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
    out.set_i64(0, "l"_hk, rpc_detail::clamp_limit_i64(limit));
}

[[nodiscard]] inline bool deserialize_prop_index_scan(morphe::BufferView bv,
                                                      std::string& scope,
                                                      PropertyQuery& q,
                                                      size_t& limit) {
    using namespace morphe::literals;
    if (bv.size() < morphe::config::node_size) {
        return false;
    }
    std::string_view sc_sv;
    bool sc_present = false;
    std::string_view attr_sv;
    bool attr_present = false;
    if (!rpc_detail::read_optional_binary_view(bv, 0, "sc"_hk, sc_sv, sc_present) || !sc_present ||
        !rpc_detail::read_optional_binary_view(bv, 0, "a"_hk, attr_sv, attr_present) || !attr_present) {
        return false;
    }
    const auto op_v = bv.try_get_i64(0, "op"_hk);
    const auto lim_v = bv.try_get_i64(0, "l"_hk);
    if (!op_v || !lim_v) {
        return false;
    }
    if (*op_v < 0 || *op_v > static_cast<int64_t>(PropertyOp::UnitEq) || *lim_v < 0) {
        return false;
    }

    PropertyQuery parsed{};
    if (!attr_sv.empty()) {
        parsed.attr.assign(attr_sv.data(), attr_sv.size());
    }
    parsed.op = static_cast<PropertyOp>(*op_v);

    std::string_view v_sv;
    bool present = false;
    if (!rpc_detail::read_optional_binary_view(bv, 0, "v"_hk, v_sv, present)) {
        return false;
    }
    if (present && !v_sv.empty()) {
        parsed.val.assign(v_sv.data(), v_sv.size());
    }

    double mn_val = 0.0;
    if (!rpc_detail::read_optional_f64(bv, 0, "mn"_hk, mn_val, present)) {
        return false;
    }
    if (present) {
        parsed.num_min = mn_val;
    }

    double mx_val = 0.0;
    if (!rpc_detail::read_optional_f64(bv, 0, "mx"_hk, mx_val, present)) {
        return false;
    }
    if (present) {
        parsed.num_max = mx_val;
    }

    bool mni_val = true;
    if (!rpc_detail::read_optional_bool(bv, 0, "mni"_hk, mni_val, present)) {
        return false;
    }
    if (present) {
        parsed.min_inclusive = mni_val;
    }

    bool mxi_val = true;
    if (!rpc_detail::read_optional_bool(bv, 0, "mxi"_hk, mxi_val, present)) {
        return false;
    }
    if (present) {
        parsed.max_inclusive = mxi_val;
    }

    scope = sc_sv.empty() ? std::string{} : std::string(sc_sv.data(), sc_sv.size());
    q = std::move(parsed);
    limit = static_cast<size_t>(*lim_v);
    return true;
}

} // namespace morphekvg

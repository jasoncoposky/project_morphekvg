#pragma once

#include "morphekvg/engine.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/query.hpp"
#include "morphekvg/rpc_protocol.hpp"

#include "dendron/ast.hpp"
#include "dendron/bytecode.hpp"
#include "dendron/codec_lite3.hpp"
#include "dendron/dialects.hpp"
#include "dendron/engine.hpp"
#include "dendron/lens_lite3.hpp"
#include "dendron/pass.hpp"
#include "dendron/schema.hpp"
#include "dendron/types.hpp"
#include "dendron/validator.hpp"
#include "dendron/value.hpp"

#include <xxhash.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace morphekvg {

inline constexpr uint16_t kDendronRowContextHostSlot = 0;

/**
 * @brief Execution context bound to dendron::HostContext slot 0 for morphekvg.row@1 predicates.
 */
struct DendronRowContext {
    Engine* engine = nullptr;
    const std::string* alias_names = nullptr;
    Node* const* alias_nodes = nullptr;
    size_t alias_count = 0;
    size_t root_slot = 0;
    morphe::BufferView ctx{};
    uint32_t principal_id = INTERNAL_UID;
};

namespace dendron_detail {

inline constexpr uint32_t kHashAttrName = dendron::djb2_hash("name");
inline constexpr uint32_t kHashAttrAlias = dendron::djb2_hash("alias");
inline constexpr uint32_t kHashAttrPattern = dendron::djb2_hash("pattern");
inline constexpr uint32_t kHashAttrIcase = dendron::djb2_hash("icase");
inline constexpr uint32_t kHashAttrLabel = dendron::djb2_hash("label");
inline constexpr uint32_t kHashAttrDir = dendron::djb2_hash("dir");

inline constexpr size_t kMaxInlineAliases = 16;
inline constexpr size_t kMaxSteps = 16;
inline constexpr size_t kDefaultMaxIntermediatePaths = 100000;
inline constexpr size_t kDefaultMaxResultRows = 100000;
inline constexpr size_t kMaxAstPayloadBytes = 1024u * 1024u;
inline constexpr size_t kMaxCacheablePayloadBytes = 256u * 1024u;

inline bool is_valid_lite3_object_bytes(const uint8_t* data, size_t size) noexcept {
    if (data == nullptr || size < morphe::config::node_size) {
        return false;
    }
    morphe::PackedNodeLayout root_packed{};
    std::memcpy(&root_packed, data, sizeof(root_packed));
    const morphe::NodeView root_nv(&root_packed);
    return root_nv.type() == morphe::Type::Object &&
           root_nv.key_count() <= morphe::config::node_key_count &&
           root_nv.size() <= size;
}

inline bool is_valid_lite3_object_view(morphe::BufferView view) noexcept {
    return is_valid_lite3_object_bytes(view.data(), view.size());
}

inline bool is_budget_error(dendron::ErrorCode ec) noexcept {
    return ec == dendron::ErrorCode::ExecStepLimitExceeded ||
           ec == dendron::ErrorCode::DepthLimitExceeded ||
           ec == dendron::ErrorCode::ExecLoopLimitExceeded ||
           ec == dendron::ErrorCode::NodeLimitExceeded;
}

inline Node* resolve_alias_node(const DendronRowContext& rctx, std::string_view alias) noexcept {
    if (rctx.alias_nodes == nullptr || rctx.alias_count == 0) {
        return nullptr;
    }
    if (alias.empty()) {
        return (rctx.root_slot < rctx.alias_count) ? rctx.alias_nodes[rctx.root_slot] : nullptr;
    }
    if (rctx.alias_names == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < rctx.alias_count; ++i) {
        if (rctx.alias_names[i] == alias) {
            return rctx.alias_nodes[i];
        }
    }
    return nullptr;
}

inline dendron::Value read_value_from_view_at(morphe::BufferView view,
                                              size_t obj_ofs,
                                              const morphe::HashedKey& hk) noexcept {
    const morphe::ViewValue vv = view.try_get_value(obj_ofs, hk);
    switch (vv.type) {
        case morphe::Type::Bool:
            return dendron::Value::from_bool(vv.scalar.b);
        case morphe::Type::Int64:
            return dendron::Value::from_i64(vv.scalar.i64);
        case morphe::Type::Float64:
            return dendron::Value::from_f64(vv.scalar.f64);
        case morphe::Type::String:
            return dendron::Value::from_string_view(vv.str);
        case morphe::Type::Bytes:
            return dendron::Value::from_bytes_view(dendron::BytesView{
                reinterpret_cast<const uint8_t*>(vv.bytes.data()),
                vv.bytes.size(),
            });
        case morphe::Type::Null:
        default:
            return dendron::Value::null();
    }
}

struct ResolvedViewPath {
    size_t parent_ofs = 0;
    std::string_view leaf;
    bool valid = false;
};

inline ResolvedViewPath resolve_dotted_view_path(morphe::BufferView view,
                                                 std::string_view path) noexcept {
    if (path.empty() || !is_valid_lite3_object_view(view)) {
        return {};
    }
    size_t cur_ofs = 0;
    std::string_view rem = path;
    while (true) {
        const size_t dot = rem.find('.');
        if (dot == std::string_view::npos) {
            if (rem.empty()) return {};
            return ResolvedViewPath{cur_ofs, rem, true};
        }
        const std::string_view seg = rem.substr(0, dot);
        if (seg.empty()) return {};
        const auto next_ofs = view.try_get_obj(cur_ofs, morphe::HashedKey(seg));
        if (!next_ofs.has_value()) return {};
        cur_ofs = *next_ofs;
        rem.remove_prefix(dot + 1);
    }
}

inline dendron::Value read_borrowed_value_from_view(morphe::BufferView view,
                                                    std::string_view name) noexcept {
    if (name.empty() || !is_valid_lite3_object_view(view)) {
        return dendron::Value::null();
    }
    if (name.find('.') == std::string_view::npos) {
        return read_value_from_view_at(view, 0, morphe::HashedKey(name));
    }
    const ResolvedViewPath rp = resolve_dotted_view_path(view, name);
    if (!rp.valid) return dendron::Value::null();
    return read_value_from_view_at(view, rp.parent_ofs, morphe::HashedKey(rp.leaf));
}

inline dendron::Value read_borrowed_value_from_node(Node* node, std::string_view name) {
    if (node == nullptr || name.empty()) {
        return dendron::Value::null();
    }
    const auto attr = node->try_get_attr(morphe::HashedKey(name));
    if (const auto* sv = std::get_if<std::string_view>(&attr)) {
        return dendron::Value::from_string_view(*sv);
    }
    if (const auto* iv = std::get_if<int64_t>(&attr)) {
        return dendron::Value::from_i64(*iv);
    }
    if (const auto* fv = std::get_if<double>(&attr)) {
        return dendron::Value::from_f64(*fv);
    }
    if (const auto* bv = std::get_if<bool>(&attr)) {
        return dendron::Value::from_bool(*bv);
    }
    if (name.find('.') != std::string_view::npos) {
        return read_borrowed_value_from_view(node->payload_view(), name);
    }
    return dendron::Value::null();
}

// Zero-allocation iterative SQL LIKE matcher supporting '%' (0+ chars) and '_' (any 1 char).
inline bool sql_like_match(std::string_view str, std::string_view pattern, bool icase = false) noexcept {
    auto char_eq = [icase](char a, char b) noexcept -> bool {
        if (!icase) return a == b;
        auto to_lower = [](unsigned char c) noexcept -> unsigned char {
            return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
        };
        return to_lower(static_cast<unsigned char>(a)) == to_lower(static_cast<unsigned char>(b));
    };

    size_t si = 0;
    size_t pi = 0;
    size_t star_pi = std::string_view::npos;
    size_t star_si = 0;

    while (si < str.size()) {
        if (pi < pattern.size() && (pattern[pi] == '_' || char_eq(pattern[pi], str[si]))) {
            ++si;
            ++pi;
        } else if (pi < pattern.size() && pattern[pi] == '%') {
            star_pi = pi++;
            star_si = si;
        } else if (star_pi != std::string_view::npos) {
            pi = star_pi + 1;
            si = ++star_si;
        } else {
            return false;
        }
    }
    while (pi < pattern.size() && pattern[pi] == '%') {
        ++pi;
    }
    return pi == pattern.size();
}

inline bool adjacency_has_edge(const Engine& engine,
                               uint64_t src_id,
                               uint64_t dst_id,
                               std::string_view label) noexcept {
    uint16_t lid = 0;
    if (!label.empty()) {
        lid = engine.get_label_registry().lookup(label);
        if (lid == 0) {
            return false;
        }
    }
    const AdjacencyStore& adj = engine.get_adjacency_store();
    const size_t out_deg = adj.get_out_degree(src_id);
    if (out_deg == 0) return false;
    const size_t in_deg = adj.get_in_degree(dst_id);
    if (in_deg == 0) return false;

    bool found = false;
    if (out_deg <= in_deg) {
        adj.for_each_outgoing_edge(src_id, [&](const PackedEdge& pe) noexcept {
            if (!found && pe.is_active() && pe.target_id == dst_id &&
                (lid == 0 || pe.label_id == lid)) {
                found = true;
            }
        });
    } else {
        adj.for_each_incoming_edge(dst_id, [&](const PackedEdge& pe) noexcept {
            if (!found && pe.is_active() && pe.target_id == src_id &&
                (lid == 0 || pe.label_id == lid)) {
                found = true;
            }
        });
    }
    return found;
}

inline dendron::Value handle_row_field(dendron::ExecContext& ctx, dendron::NodeView node) {
    try {
        const auto* name_attr = node.find_attr_hashed(kHashAttrName, "name");
        if (name_attr == nullptr || name_attr->value.type_id() != dendron::kTypeString) {
            ctx.set_error(dendron::ErrorCode::MissingRequiredAttr, node.id());
            return dendron::Value::null();
        }
        const auto* rctx = ctx.host().get<const DendronRowContext>(kDendronRowContextHostSlot);
        if (rctx == nullptr) {
            ctx.set_error(dendron::ErrorCode::DomainValidationFailed, node.id());
            return dendron::Value::null();
        }
        std::string_view alias;
        if (const auto* alias_attr = node.find_attr_hashed(kHashAttrAlias, "alias")) {
            if (alias_attr->value.type_id() == dendron::kTypeString) {
                alias = alias_attr->value.as_string_view();
            }
        }
        Node* target_node = resolve_alias_node(*rctx, alias);
        if (target_node == nullptr) {
            return dendron::Value::null();
        }
        return read_borrowed_value_from_node(target_node, name_attr->value.as_string_view());
    } catch (...) {
        ctx.set_error(dendron::ErrorCode::WireDecodeError, node.id());
        return dendron::Value::null();
    }
}

inline dendron::Value handle_row_ctx_field(dendron::ExecContext& ctx, dendron::NodeView node) {
    const auto* name_attr = node.find_attr_hashed(kHashAttrName, "name");
    if (name_attr == nullptr || name_attr->value.type_id() != dendron::kTypeString) {
        ctx.set_error(dendron::ErrorCode::MissingRequiredAttr, node.id());
        return dendron::Value::null();
    }
    const auto* rctx = ctx.host().get<const DendronRowContext>(kDendronRowContextHostSlot);
    if (rctx == nullptr || rctx->ctx.empty()) {
        return dendron::Value::null();
    }
    return read_borrowed_value_from_view(rctx->ctx, name_attr->value.as_string_view());
}

inline dendron::Value handle_row_like(dendron::ExecContext& ctx, dendron::NodeView node) {
    const auto* pat_attr = node.find_attr_hashed(kHashAttrPattern, "pattern");
    if (pat_attr == nullptr || pat_attr->value.type_id() != dendron::kTypeString) {
        ctx.set_error(dendron::ErrorCode::MissingRequiredAttr, node.id());
        return dendron::Value::null();
    }
    bool icase = false;
    if (const auto* ic_attr = node.find_attr_hashed(kHashAttrIcase, "icase")) {
        if (ic_attr->value.type_id() == dendron::kTypeBool) {
            icase = ic_attr->value.as_bool();
        }
    }
    const auto children = node.children();
    if (children.empty()) {
        ctx.set_error(dendron::ErrorCode::ArityMismatch, node.id());
        return dendron::Value::null();
    }
    const dendron::Value lhs = ctx.eval_expr(children[0]);
    if (ctx.has_error()) {
        return dendron::Value::null();
    }
    if (lhs.type_id() != dendron::kTypeString) {
        return dendron::Value::from_bool(false);
    }
    return dendron::Value::from_bool(
        sql_like_match(lhs.as_string_view(), pat_attr->value.as_string_view(), icase));
}

inline dendron::Value handle_row_is_null(dendron::ExecContext& ctx, dendron::NodeView node) {
    const auto children = node.children();
    if (children.empty()) {
        ctx.set_error(dendron::ErrorCode::ArityMismatch, node.id());
        return dendron::Value::null();
    }
    const dendron::Value lhs = ctx.eval_expr(children[0]);
    if (ctx.has_error()) {
        return dendron::Value::null();
    }
    return dendron::Value::from_bool(lhs.is_null());
}

inline dendron::Value handle_row_has_edge(dendron::ExecContext& ctx, dendron::NodeView node) {
    const auto* lbl_attr = node.find_attr_hashed(kHashAttrLabel, "label");
    if (lbl_attr == nullptr || lbl_attr->value.type_id() != dendron::kTypeString) {
        ctx.set_error(dendron::ErrorCode::MissingRequiredAttr, node.id());
        return dendron::Value::null();
    }
    const auto* rctx = ctx.host().get<const DendronRowContext>(kDendronRowContextHostSlot);
    if (rctx == nullptr || rctx->engine == nullptr) {
        ctx.set_error(dendron::ErrorCode::DomainValidationFailed, node.id());
        return dendron::Value::null();
    }
    std::string_view alias;
    if (const auto* alias_attr = node.find_attr_hashed(kHashAttrAlias, "alias")) {
        if (alias_attr->value.type_id() == dendron::kTypeString) {
            alias = alias_attr->value.as_string_view();
        }
    }
    bool is_in = false;
    if (const auto* dir_attr = node.find_attr_hashed(kHashAttrDir, "dir")) {
        if (dir_attr->value.type_id() == dendron::kTypeString) {
            const std::string_view d = dir_attr->value.as_string_view();
            if (d == "in") {
                is_in = true;
            } else if (d != "out") {
                ctx.set_error(dendron::ErrorCode::EnumConstraintViolation, node.id());
                return dendron::Value::null();
            }
        }
    }
    const auto children = node.children();
    if (children.empty()) {
        ctx.set_error(dendron::ErrorCode::ArityMismatch, node.id());
        return dendron::Value::null();
    }
    const dendron::Value target_val = ctx.eval_expr(children[0]);
    if (ctx.has_error()) {
        return dendron::Value::null();
    }
    if (target_val.type_id() != dendron::kTypeInt64) {
        return dendron::Value::from_bool(false);
    }

    Node* alias_node = resolve_alias_node(*rctx, alias);
    if (alias_node == nullptr) {
        return dendron::Value::from_bool(false);
    }
    const uint64_t node_id = alias_node->get_id();
    const uint64_t target_id = static_cast<uint64_t>(target_val.as_i64());
    const uint64_t src_id = is_in ? target_id : node_id;
    const uint64_t dst_id = is_in ? node_id : target_id;
    return dendron::Value::from_bool(
        adjacency_has_edge(*rctx->engine, src_id, dst_id, lbl_attr->value.as_string_view()));
}

// ============================================================================
// Typed Formatting, Strict Weak Ordering & Key Encoding Helpers
// ============================================================================

inline int compare_i64_f64_exact(int64_t i, double d) noexcept {
    // Deterministic NaN placement: NaN sorts strictly before all finite/infinite numbers.
    if (std::isnan(d)) return 1;
    // Exact IEEE-754 double bounds for int64_t: [-2^63, 2^63)
    constexpr double kMinI64 = -9223372036854775808.0;
    constexpr double kMaxI64Plus1 = 9223372036854775808.0;
    if (d < kMinI64) return 1;
    if (d >= kMaxI64Plus1) return -1;
    const double tr = std::trunc(d);
    const int64_t di = static_cast<int64_t>(tr);
    if (i < di) return -1;
    if (i > di) return 1;
    if (d > tr) return -1;
    if (d < tr) return 1;
    return 0;
}

struct CellValue {
    enum class Kind : uint8_t { Empty = 0, Int64 = 1, Float64 = 2, String = 3 };
    Kind kind = Kind::Empty;
    int64_t i64 = 0;
    double f64 = 0.0;
    std::string str;

    static constexpr int kind_rank(Kind k) noexcept {
        switch (k) {
            case Kind::Empty:   return 0;
            case Kind::Int64:
            case Kind::Float64: return 1;
            case Kind::String:  return 2;
        }
        return 0;
    }

    // Provable strict weak ordering across all types:
    //   Empty < Numeric (NaN < -inf < reals < +inf, exact i64/f64 comparison) < String.
    static int compare(const CellValue& a, const CellValue& b) noexcept {
        const int ra = kind_rank(a.kind);
        const int rb = kind_rank(b.kind);
        if (ra != rb) {
            return (ra < rb) ? -1 : 1;
        }
        if (ra == 0) {
            return 0;
        }
        if (ra == 2) {
            const int cmp = a.str.compare(b.str);
            return (cmp < 0) ? -1 : (cmp > 0 ? 1 : 0);
        }
        if (a.kind == Kind::Int64 && b.kind == Kind::Int64) {
            return (a.i64 < b.i64) ? -1 : (a.i64 > b.i64 ? 1 : 0);
        }
        if (a.kind == Kind::Float64 && b.kind == Kind::Float64) {
            const bool na = std::isnan(a.f64);
            const bool nb = std::isnan(b.f64);
            if (na && nb) return 0;
            if (na) return -1;
            if (nb) return 1;
            return (a.f64 < b.f64) ? -1 : (a.f64 > b.f64 ? 1 : 0);
        }
        if (a.kind == Kind::Int64) {
            return compare_i64_f64_exact(a.i64, b.f64);
        }
        return -compare_i64_f64_exact(b.i64, a.f64);
    }
};

inline void append_length_prefixed(std::string& dst, std::string_view s) {
    const uint32_t len = static_cast<uint32_t>(
        std::min<size_t>(s.size(), std::numeric_limits<uint32_t>::max()));
    const char hdr[4] = {
        static_cast<char>(len & 0xFFu),
        static_cast<char>((len >> 8) & 0xFFu),
        static_cast<char>((len >> 16) & 0xFFu),
        static_cast<char>((len >> 24) & 0xFFu),
    };
    dst.append(hdr, 4);
    dst.append(s.data(), len);
}

inline void format_i64_into(int64_t v, std::string& out) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out.assign(buf, static_cast<size_t>(ptr - buf));
    } else {
        out = std::to_string(v);
    }
}

inline void format_f64_into(double v, std::string& out) {
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out.assign(buf, static_cast<size_t>(ptr - buf));
    } else {
        out = std::to_string(v);
    }
}

inline bool read_cell_from_view(morphe::BufferView view,
                                std::string_view prop,
                                CellValue& out) {
    out.kind = CellValue::Kind::Empty;
    out.str.clear();
    if (prop.empty() || !is_valid_lite3_object_view(view)) {
        return false;
    }

    auto try_extract = [&](size_t obj_ofs, const morphe::HashedKey& hk) -> bool {
        const morphe::ViewValue vv = view.try_get_value(obj_ofs, hk);
        switch (vv.type) {
            case morphe::Type::String:
                out.kind = CellValue::Kind::String;
                out.str.assign(vv.str.data(), vv.str.size());
                return true;
            case morphe::Type::Int64:
                out.kind = CellValue::Kind::Int64;
                out.i64 = vv.scalar.i64;
                format_i64_into(vv.scalar.i64, out.str);
                return true;
            case morphe::Type::Float64:
                out.kind = CellValue::Kind::Float64;
                out.f64 = vv.scalar.f64;
                format_f64_into(vv.scalar.f64, out.str);
                return true;
            case morphe::Type::Bool:
                out.kind = CellValue::Kind::String;
                out.str = vv.scalar.b ? "true" : "false";
                return true;
            default:
                return false;
        }
    };

    if (prop.find('.') == std::string_view::npos) {
        const morphe::HashedKey hk(prop);
        if (try_extract(0, hk)) return true;
        static constexpr morphe::HashedKey kHkProperties("properties");
        if (auto p_ofs = view.try_get_obj(0, kHkProperties)) {
            if (try_extract(*p_ofs, hk)) return true;
        }
        return false;
    }

    const ResolvedViewPath rp = resolve_dotted_view_path(view, prop);
    if (!rp.valid) return false;
    return try_extract(rp.parent_ofs, morphe::HashedKey(rp.leaf));
}

inline bool read_cell_from_node(Node* node, std::string_view prop, CellValue& out) {
    out.kind = CellValue::Kind::Empty;
    out.str.clear();
    if (node == nullptr || prop.empty()) {
        return false;
    }
    const auto v = node->try_get_attr(morphe::HashedKey(prop));
    if (const auto* sv = std::get_if<std::string_view>(&v)) {
        out.kind = CellValue::Kind::String;
        out.str.assign(sv->data(), sv->size());
        return true;
    }
    if (const auto* iv = std::get_if<int64_t>(&v)) {
        out.kind = CellValue::Kind::Int64;
        out.i64 = *iv;
        format_i64_into(*iv, out.str);
        return true;
    }
    if (const auto* fv = std::get_if<double>(&v)) {
        out.kind = CellValue::Kind::Float64;
        out.f64 = *fv;
        format_f64_into(*fv, out.str);
        return true;
    }
    if (const auto* bv = std::get_if<bool>(&v)) {
        out.kind = CellValue::Kind::String;
        out.str = *bv ? "true" : "false";
        return true;
    }
    if (prop.find('.') != std::string_view::npos) {
        return read_cell_from_view(node->payload_view(), prop, out);
    }
    return false;
}

inline bool is_hex_digit(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool try_parse_hex16(std::string_view sv, uint64_t& out_id) noexcept {
    if (sv.size() != 16) return false;
    for (char c : sv) {
        if (!is_hex_digit(c)) return false;
    }
    uint64_t val = 0;
    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + 16, val, 16);
    if (ec != std::errc{} || ptr != sv.data() + 16) return false;
    out_id = val;
    return true;
}

inline bool try_parse_braced_or_hex16(std::string_view sv, uint64_t& out_id) noexcept {
    if (sv.size() == 16) return try_parse_hex16(sv, out_id);
    if (sv.size() == 18 && sv.front() == '{' && sv.back() == '}') {
        return try_parse_hex16(sv.substr(1, 16), out_id);
    }
    return false;
}

inline bool try_parse_dec_u64(std::string_view sv, uint64_t& out_id) noexcept {
    if (sv.empty()) return false;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
    }
    uint64_t val = 0;
    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val, 10);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out_id = val;
    return true;
}

inline bool try_parse_entity_id(std::string_view sv, uint64_t& out_id) noexcept {
    if (try_parse_braced_or_hex16(sv, out_id)) return true;
    return try_parse_dec_u64(sv, out_id);
}

inline bool try_extract_index_id(std::string_view key,
                                 const morphe::Buffer& val_buf,
                                 uint64_t& out_id) noexcept {
    if (val_buf.size() > 0 && val_buf.data() != nullptr) {
        const std::string_view val_sv(reinterpret_cast<const char*>(val_buf.data()), val_buf.size());
        if (try_parse_entity_id(val_sv, out_id)) {
            return true;
        }
    }
    const size_t colon = key.rfind(':');
    if (colon != std::string_view::npos && colon + 1 < key.size()) {
        const std::string_view tail = key.substr(colon + 1);
        if (try_parse_braced_or_hex16(tail, out_id)) {
            return true;
        }
    }
    return false;
}

inline bool read_opt_str(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                         std::string_view& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty != morphe::Type::String) return false;
    auto v = bv.try_get_str(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool read_opt_bytes(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                           std::span<const std::byte>& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; out = {}; return true; }
    if (ty != morphe::Type::Bytes) return false;
    auto v = bv.try_get_bytes(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool read_opt_i64(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                         int64_t& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty != morphe::Type::Int64) return false;
    auto v = bv.try_get_i64(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool read_opt_number(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                            double& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty == morphe::Type::Float64) {
        auto v = bv.try_get_f64(ofs, hk);
        if (!v || !std::isfinite(*v)) return false;
        out = *v;
        present = true;
        return true;
    }
    if (ty == morphe::Type::Int64) {
        auto v = bv.try_get_i64(ofs, hk);
        if (!v) return false;
        out = static_cast<double>(*v);
        present = true;
        return true;
    }
    return false;
}

inline bool read_opt_bool(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                          bool& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty != morphe::Type::Bool) return false;
    auto v = bv.try_get_bool(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool read_opt_obj(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                         size_t& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty != morphe::Type::Object) return false;
    auto v = bv.try_get_obj(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool read_opt_arr(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
                         size_t& out, bool& present) noexcept {
    const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
    if (ty == morphe::Type::Invalid) { present = false; return true; }
    if (ty != morphe::Type::Array) return false;
    auto v = bv.try_get_arr(ofs, hk);
    if (!v) return false;
    out = *v;
    present = true;
    return true;
}

inline bool is_valid_agg_i64(int64_t v) noexcept {
    return (v >= 0 && v <= 4) || v == static_cast<int64_t>(Query::AggOp::None);
}

inline std::string format_diagnostics(const std::vector<dendron::Diagnostic>& diags,
                                      std::string_view fallback) {
    if (diags.empty()) {
        return std::string(fallback);
    }
    return diags.front().message.empty() ? std::string(fallback) : diags.front().message;
}

} // namespace dendron_detail

// ============================================================================
// Public morphekvg.row@1 Dialect Registration & Frozen Singletons
// ============================================================================

inline void register_morphekvg_row_dialect(dendron::SchemaRegistry& reg) {
    auto d = reg.dialect("morphekvg.row", 1);

    d.op("morphekvg.row.field", dendron::NodeCategory::Expr)
        .attr("name", dendron::kTypeString, true)
        .attr("alias", dendron::kTypeString, false)
        .returns(dendron::kTypeAny)
        .description("Zero-copy lookup of a property on the active alias node (default root alias)")
        .tag("query");

    d.op("morphekvg.row.ctx_field", dendron::NodeCategory::Expr)
        .attr("name", dendron::kTypeString, true)
        .returns(dendron::kTypeAny)
        .description("Zero-copy lookup of a field from the optional request context Lite3 buffer")
        .tag("query");

    d.op("morphekvg.row.like", dendron::NodeCategory::Expr)
        .attr("pattern", dendron::kTypeString, true)
        .attr("icase", dendron::kTypeBool, false, dendron::Value::from_bool(false))
        .child("lhs", dendron::NodeCategory::Expr, dendron::kTypeString)
        .returns(dendron::kTypeBool)
        .description("SQL LIKE wildcard match supporting '%' and '_' with optional ASCII case-insensitivity")
        .tag("query");

    d.op("morphekvg.row.is_null", dendron::NodeCategory::Expr)
        .child("lhs", dendron::NodeCategory::Expr, dendron::kTypeAny)
        .returns(dendron::kTypeBool)
        .description("Returns true iff child expression evaluates to null")
        .tag("query");

    d.op("morphekvg.row.has_edge", dendron::NodeCategory::Expr)
        .attr("label", dendron::kTypeString, true)
        .attr("alias", dendron::kTypeString, false)
        .attr("dir",
              dendron::kTypeString,
              false,
              dendron::Value::from_string("out"),
              {dendron::Value::from_string("out"), dendron::Value::from_string("in")})
        .child("target_id", dendron::NodeCategory::Expr, dendron::kTypeInt64)
        .returns(dendron::kTypeBool)
        .description("Adjacency existence check against Engine::get_adjacency_store()")
        .tag("query");
}

inline void bind_morphekvg_row_handlers(dendron::ExecutionEngine& eng,
                                        const dendron::Schema& schema) {
    dendron::register_core_handlers(eng, schema);

    auto bind_e = [&](std::string_view name, dendron::ExprHandler fn) {
        if (auto id = schema.find_op(name)) {
            eng.bind_expr(*id, fn);
        }
    };

    bind_e("morphekvg.row.field", &dendron_detail::handle_row_field);
    bind_e("morphekvg.row.ctx_field", &dendron_detail::handle_row_ctx_field);
    bind_e("morphekvg.row.like", &dendron_detail::handle_row_like);
    bind_e("morphekvg.row.is_null", &dendron_detail::handle_row_is_null);
    bind_e("morphekvg.row.has_edge", &dendron_detail::handle_row_has_edge);
}

inline std::shared_ptr<const dendron::Schema> morphekvg_row_schema() {
    static const std::shared_ptr<const dendron::Schema> kSchema = []() {
        dendron::SchemaRegistry reg;
        dendron::register_all_core_dialects(reg);
        register_morphekvg_row_dialect(reg);
        auto res = reg.freeze();
        assert(res.ok());
        return std::move(res.value());
    }();
    return kSchema;
}

inline std::shared_ptr<const dendron::ExecutionEngine> morphekvg_row_engine() {
    static const std::shared_ptr<const dendron::ExecutionEngine> kEngine = []() {
        auto schema = morphekvg_row_schema();
        auto eng = std::make_shared<dendron::ExecutionEngine>(*schema);
        bind_morphekvg_row_handlers(*eng, *schema);
        return eng;
    }();
    return kEngine;
}

// ============================================================================
// Domain-Agnostic Dendron Query Executor (BytecodeVM + CompiledLens + LRU)
// ============================================================================

class DendronQueryExecutor {
public:
    explicit DendronQueryExecutor(size_t max_cache_entries = 512)
        : row_schema_(morphekvg_row_schema()),
          row_engine_(morphekvg_row_engine()),
          lens_schema_(dendron::default_lens_schema()),
          pred_cache_(max_cache_entries),
          lens_cache_(max_cache_entries) {}

    [[nodiscard]] uint64_t predicate_cache_hits() const noexcept {
        return pred_cache_.hits.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t predicate_cache_misses() const noexcept {
        return pred_cache_.misses.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t lens_cache_hits() const noexcept {
        return lens_cache_.hits.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t lens_cache_misses() const noexcept {
        return lens_cache_.misses.load(std::memory_order_relaxed);
    }

    void clear_caches() {
        pred_cache_.clear();
        lens_cache_.clear();
    }

    [[nodiscard]] RpcStatus execute(
        Engine& engine,
        morphe::BufferView envelope,
        morphe::Buffer& out,
        uint32_t principal_id = INTERNAL_UID,
        std::string* err = nullptr,
        dendron::ExecLimits limits = {10000, 32, 1024},
        size_t max_output_bytes = kRpcMaxPayloadBytes) {
        out.clear();
        if (err != nullptr) {
            err->clear();
        }

        auto fail = [&](RpcStatus st, std::string_view msg) -> RpcStatus {
            out.clear();
            if (err != nullptr) {
                err->assign(msg.data(), msg.size());
            }
            return st;
        };

        ParsedPlan plan;
        std::string local_err;
        if (!parse_envelope(engine, envelope, plan, local_err)) {
            return fail(RpcStatus::InvalidFrame, local_err);
        }

        std::shared_ptr<const dendron::BytecodeProgram> pred_prog;
        if (plan.has_pred) {
            pred_prog = get_or_compile_predicate(plan.pred_bytes, local_err);
            if (!pred_prog) {
                return fail(RpcStatus::InvalidFrame,
                            local_err.empty() ? "Invalid predicate_l3 program" : local_err);
            }
        }

        std::shared_ptr<const dendron::CompiledLens> compiled_lens;
        if (plan.has_lens) {
            compiled_lens = get_or_compile_lens(plan.lens_bytes, limits, local_err);
            if (!compiled_lens) {
                return fail(RpcStatus::InvalidFrame,
                            local_err.empty() ? "Invalid lens_l3 program" : local_err);
            }
        }

        std::vector<uint64_t> frontier;
        const RpcStatus seed_st = resolve_frontier(engine, plan, principal_id, frontier, local_err);
        if (seed_st != RpcStatus::Ok) {
            return fail(seed_st, local_err);
        }

        std::vector<EvalRow> rows;
        const RpcStatus eval_st = traverse_and_eval(
            engine, plan, frontier, pred_prog, compiled_lens, principal_id, limits, rows, local_err);
        if (eval_st != RpcStatus::Ok) {
            return fail(eval_st, local_err);
        }

        try {
            if (!plan.groups.empty() || plan.has_agg) {
                apply_grouping(plan, rows);
            }
            apply_distinct_sort_page(plan, rows);
        } catch (const std::exception& e) {
            return fail(RpcStatus::InternalError, e.what());
        } catch (...) {
            return fail(RpcStatus::InternalError, "Unexpected error post-processing query rows");
        }

        const RpcStatus ser_st = serialize_output(plan, rows, out, max_output_bytes, local_err);
        if (ser_st != RpcStatus::Ok) {
            return fail(ser_st, local_err);
        }
        return RpcStatus::Ok;
    }

private:
    enum class SeedKind : uint8_t { Nodes = 0, KvPrefix = 1, PropIndex = 2 };

    struct StepSpec {
        bool is_out = true;
        std::string label;
        std::string as_alias;
        std::string from_alias;
        double min_weight = -999999.0;
        size_t source_slot = SIZE_MAX;
        size_t target_slot = 0;
    };

    struct ProjSpec {
        std::string alias;
        std::string prop;
        std::string full_name;
        size_t slot = SIZE_MAX;
        Query::AggOp agg = Query::AggOp::None;
        bool distinct = false;
    };

    struct SortSpec {
        std::string alias;
        std::string prop;
        std::string key;
        size_t slot = SIZE_MAX;
        bool asc = true;
    };

    struct GroupSpec {
        std::string alias;
        std::string prop;
        std::string key;
        size_t slot = SIZE_MAX;
    };

    struct ParsedPlan {
        std::string root_alias = "a";
        std::vector<std::string> alias_names;
        size_t root_slot = 0;
        SeedKind seed_kind = SeedKind::Nodes;
        std::vector<uint64_t> seed_node_ids;
        std::string seed_kv_prefix;
        size_t seed_scan_limit = 100000;
        std::string seed_prop_scope;
        PropertyQuery seed_prop_query{};
        std::vector<StepSpec> steps;
        std::span<const std::byte> pred_bytes{};
        bool has_pred = false;
        std::span<const std::byte> lens_bytes{};
        bool has_lens = false;
        morphe::Buffer ctx_owned_buf;
        morphe::BufferView ctx_view{};
        std::vector<ProjSpec> projections;
        std::vector<SortSpec> sorts;
        std::vector<GroupSpec> groups;
        bool has_agg = false;
        bool needs_fields = false;
        bool distinct = false;
        std::optional<size_t> row_limit;
        std::optional<size_t> row_offset;
        bool flat_rows = true;

        size_t intern_alias(std::string_view a) {
            for (size_t i = 0; i < alias_names.size(); ++i) {
                if (alias_names[i] == a) return i;
            }
            alias_names.emplace_back(a);
            return alias_names.size() - 1;
        }

        size_t find_alias(std::string_view a) const noexcept {
            for (size_t i = 0; i < alias_names.size(); ++i) {
                if (alias_names[i] == a) return i;
            }
            return SIZE_MAX;
        }
    };

    struct EvalRow {
        std::vector<std::string> projected_values;
        std::unordered_map<std::string, dendron_detail::CellValue> fields;
    };

    // ---- Phase 1: Parse & validate envelope fail-closed ----
    static bool parse_envelope(Engine& engine,
                               morphe::BufferView envelope,
                               ParsedPlan& plan,
                               std::string& err_out) {
        using namespace morphe::literals;
        auto reject = [&](std::string_view msg) -> bool {
            err_out.assign(msg.data(), msg.size());
            return false;
        };

        if (!dendron_detail::is_valid_lite3_object_view(envelope)) {
            return reject("Malformed or truncated query envelope");
        }

        try {
            const size_t max_objs = envelope.size() / morphe::config::node_size;
            size_t decoded_objs = 0;
            auto claim_objs = [&](uint32_t count) noexcept -> bool {
                if (count > max_objs || count > max_objs - decoded_objs) return false;
                decoded_objs += count;
                return true;
            };
            size_t decoded_bytes = 0;
            auto claim_bytes = [&](size_t n) noexcept -> bool {
                if (n > envelope.size() || n > envelope.size() - decoded_bytes) return false;
                decoded_bytes += n;
                return true;
            };

            // 1. root_alias (optional str, default "a")
            std::string_view root_alias_sv = "a";
            bool present = false;
            if (!dendron_detail::read_opt_str(envelope, 0, "root_alias"_hk, root_alias_sv, present)) {
                return reject("Invalid 'root_alias' field");
            }
            if (present) {
                if (root_alias_sv.empty() || !claim_bytes(root_alias_sv.size())) {
                    return reject("Empty or over-budget 'root_alias'");
                }
                plan.root_alias.assign(root_alias_sv.data(), root_alias_sv.size());
            }

            // 2. seed (required object)
            size_t seed_ofs = 0;
            if (!dendron_detail::read_opt_obj(envelope, 0, "seed"_hk, seed_ofs, present) || !present) {
                return reject("Missing or invalid 'seed' object");
            }
            std::string_view seed_type_sv;
            bool st_present = false;
            if (!dendron_detail::read_opt_str(envelope, seed_ofs, "type"_hk, seed_type_sv, st_present) ||
                !st_present || seed_type_sv.empty()) {
                return reject("Missing or invalid 'seed.type'");
            }

            const size_t max_scan_limit = std::min<size_t>(
                engine.get_settings().prefix_scan_limit,
                std::numeric_limits<size_t>::max() / 4);
            plan.seed_scan_limit = max_scan_limit;

            if (seed_type_sv == "nodes") {
                plan.seed_kind = SeedKind::Nodes;
                const morphe::Type ids_ty = envelope.get_type_noexcept(seed_ofs, "ids"_hk);
                if (ids_ty == morphe::Type::Bytes) {
                    auto b = envelope.try_get_bytes(seed_ofs, "ids"_hk);
                    if (!b || (b->size() % sizeof(uint64_t) != 0) || !claim_bytes(b->size())) {
                        return reject("Invalid packed 'seed.ids' bytes");
                    }
                    const size_t cnt = b->size() / sizeof(uint64_t);
                    plan.seed_node_ids.reserve(cnt);
                    const auto* raw = reinterpret_cast<const uint8_t*>(b->data());
                    for (size_t i = 0; i < cnt; ++i) {
                        plan.seed_node_ids.push_back(rpc_detail::read_u64_le(raw + i * sizeof(uint64_t)));
                    }
                } else if (ids_ty == morphe::Type::Array) {
                    auto arr_ofs = envelope.try_get_arr(seed_ofs, "ids"_hk);
                    if (!arr_ofs) {
                        return reject("Invalid 'seed.ids' array");
                    }
                    const uint32_t cnt = envelope.arr_size(*arr_ofs);
                    if (cnt > envelope.size() / sizeof(int64_t) ||
                        !claim_bytes(static_cast<size_t>(cnt) * sizeof(int64_t))) {
                        return reject("'seed.ids' array exceeds envelope budget");
                    }
                    plan.seed_node_ids.reserve(cnt);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        auto iv = envelope.arr_try_get_i64(*arr_ofs, i);
                        if (!iv) {
                            return reject("Non-integer element in 'seed.ids'");
                        }
                        plan.seed_node_ids.push_back(static_cast<uint64_t>(*iv));
                    }
                } else {
                    return reject("Missing or invalid 'seed.ids'");
                }
            } else if (seed_type_sv == "kv_prefix") {
                plan.seed_kind = SeedKind::KvPrefix;
                std::string_view pfx_sv;
                bool pfx_p = false;
                if (!dendron_detail::read_opt_str(envelope, seed_ofs, "prefix"_hk, pfx_sv, pfx_p) ||
                    !pfx_p || pfx_sv.empty() || !claim_bytes(pfx_sv.size())) {
                    return reject("Missing or invalid 'seed.prefix'");
                }
                plan.seed_kv_prefix.assign(pfx_sv.data(), pfx_sv.size());
                int64_t lim_v = 0;
                bool lim_p = false;
                if (!dendron_detail::read_opt_i64(envelope, seed_ofs, "limit"_hk, lim_v, lim_p)) {
                    return reject("Invalid 'seed.limit'");
                }
                if (lim_p) {
                    if (lim_v < 0) return reject("Negative 'seed.limit'");
                    plan.seed_scan_limit = std::min<size_t>(static_cast<size_t>(lim_v), max_scan_limit);
                }
            } else if (seed_type_sv == "prop_index") {
                plan.seed_kind = SeedKind::PropIndex;
                std::string_view sc_sv;
                bool sc_p = false;
                std::string_view attr_sv;
                bool attr_p = false;
                int64_t op_v = 0;
                bool op_p = false;
                if (!dendron_detail::read_opt_str(envelope, seed_ofs, "scope"_hk, sc_sv, sc_p) ||
                    !sc_p || sc_sv.empty() ||
                    !dendron_detail::read_opt_str(envelope, seed_ofs, "attr"_hk, attr_sv, attr_p) ||
                    !attr_p || attr_sv.empty() ||
                    !dendron_detail::read_opt_i64(envelope, seed_ofs, "op"_hk, op_v, op_p) ||
                    !op_p || op_v < 0 || op_v > static_cast<int64_t>(PropertyOp::UnitEq)) {
                    return reject("Invalid 'seed' prop_index fields");
                }
                if (!claim_bytes(sc_sv.size()) || !claim_bytes(attr_sv.size())) {
                    return reject("'seed' prop_index fields exceed budget");
                }
                plan.seed_prop_scope.assign(sc_sv.data(), sc_sv.size());
                plan.seed_prop_query.attr.assign(attr_sv.data(), attr_sv.size());
                plan.seed_prop_query.op = static_cast<PropertyOp>(op_v);

                std::string_view val_sv;
                if (!dendron_detail::read_opt_str(envelope, seed_ofs, "val"_hk, val_sv, present)) {
                    return reject("Invalid 'seed.val'");
                }
                if (present) {
                    if (!claim_bytes(val_sv.size())) return reject("'seed.val' exceeds budget");
                    plan.seed_prop_query.val.assign(val_sv.data(), val_sv.size());
                }

                double num_v = 0.0;
                if (!dendron_detail::read_opt_number(envelope, seed_ofs, "num_min"_hk, num_v, present)) {
                    return reject("Invalid or non-finite 'seed.num_min'");
                }
                if (present) plan.seed_prop_query.num_min = num_v;
                if (!dendron_detail::read_opt_number(envelope, seed_ofs, "num_max"_hk, num_v, present)) {
                    return reject("Invalid or non-finite 'seed.num_max'");
                }
                if (present) plan.seed_prop_query.num_max = num_v;

                bool b_v = true;
                if (!dendron_detail::read_opt_bool(envelope, seed_ofs, "min_inclusive"_hk, b_v, present)) {
                    return reject("Invalid 'seed.min_inclusive'");
                }
                if (present) plan.seed_prop_query.min_inclusive = b_v;
                if (!dendron_detail::read_opt_bool(envelope, seed_ofs, "max_inclusive"_hk, b_v, present)) {
                    return reject("Invalid 'seed.max_inclusive'");
                }
                if (present) plan.seed_prop_query.max_inclusive = b_v;

                int64_t lim_v = 0;
                if (!dendron_detail::read_opt_i64(envelope, seed_ofs, "limit"_hk, lim_v, present)) {
                    return reject("Invalid 'seed.limit'");
                }
                if (present) {
                    if (lim_v < 0) return reject("Negative 'seed.limit'");
                    plan.seed_scan_limit = std::min<size_t>(static_cast<size_t>(lim_v), max_scan_limit);
                } else {
                    plan.seed_scan_limit = std::min<size_t>(100000, max_scan_limit);
                }
            } else {
                return reject("Unknown 'seed.type'");
            }

            // 3. steps (optional array, capped at kMaxSteps)
            size_t steps_ofs = 0;
            if (!dendron_detail::read_opt_arr(envelope, 0, "steps"_hk, steps_ofs, present)) {
                return reject("Invalid 'steps' field");
            }
            if (present) {
                const uint32_t nsteps = envelope.arr_size(steps_ofs);
                if (nsteps > dendron_detail::kMaxSteps) {
                    return reject("Too many traversal steps (max 16)");
                }
                if (!claim_objs(nsteps)) {
                    return reject("'steps' array exceeds envelope budget");
                }
                plan.steps.reserve(nsteps);
                for (uint32_t i = 0; i < nsteps; ++i) {
                    auto st_ofs = envelope.arr_try_get_obj(steps_ofs, i);
                    if (!st_ofs) return reject("Non-object entry in 'steps'");

                    std::string_view dir_sv;
                    bool dir_p = false;
                    std::string_view lbl_sv;
                    bool lbl_p = false;
                    std::string_view as_sv;
                    bool as_p = false;
                    if (!dendron_detail::read_opt_str(envelope, *st_ofs, "dir"_hk, dir_sv, dir_p) || !dir_p ||
                        !dendron_detail::read_opt_str(envelope, *st_ofs, "label"_hk, lbl_sv, lbl_p) || !lbl_p ||
                        !dendron_detail::read_opt_str(envelope, *st_ofs, "as"_hk, as_sv, as_p) || !as_p || as_sv.empty()) {
                        return reject("Invalid step fields in 'steps'");
                    }
                    if (dir_sv != "out" && dir_sv != "in") {
                        return reject("Invalid step 'dir' (expected 'out' or 'in')");
                    }
                    std::string_view from_sv;
                    bool from_p = false;
                    if (!dendron_detail::read_opt_str(envelope, *st_ofs, "from"_hk, from_sv, from_p)) {
                        return reject("Invalid step 'from'");
                    }
                    if (!claim_bytes(lbl_sv.size()) || !claim_bytes(as_sv.size()) ||
                        (from_p && !claim_bytes(from_sv.size()))) {
                        return reject("Step strings exceed envelope budget");
                    }
                    double min_w = -999999.0;
                    bool mw_p = false;
                    if (!dendron_detail::read_opt_number(envelope, *st_ofs, "min_weight"_hk, min_w, mw_p)) {
                        return reject("Invalid or non-finite step 'min_weight'");
                    }
                    StepSpec sp{};
                    sp.is_out = (dir_sv == "out");
                    sp.label.assign(lbl_sv.data(), lbl_sv.size());
                    sp.as_alias.assign(as_sv.data(), as_sv.size());
                    if (from_p && !from_sv.empty()) {
                        sp.from_alias.assign(from_sv.data(), from_sv.size());
                    }
                    sp.min_weight = min_w;
                    plan.steps.push_back(std::move(sp));
                }
            }

            // 4. predicate_l3 (optional Bytes, <= kMaxAstPayloadBytes)
            if (!dendron_detail::read_opt_bytes(envelope, 0, "predicate_l3"_hk, plan.pred_bytes, plan.has_pred)) {
                return reject("Invalid 'predicate_l3' field (expected Bytes)");
            }
            if (plan.has_pred) {
                if (plan.pred_bytes.empty() ||
                    plan.pred_bytes.size() > dendron_detail::kMaxAstPayloadBytes ||
                    !claim_bytes(plan.pred_bytes.size()) ||
                    !dendron_detail::is_valid_lite3_object_bytes(
                        reinterpret_cast<const uint8_t*>(plan.pred_bytes.data()), plan.pred_bytes.size())) {
                    return reject("Malformed or oversized 'predicate_l3' Lite3 buffer");
                }
            }

            // 5. lens_l3 (optional Bytes, <= kMaxAstPayloadBytes)
            if (!dendron_detail::read_opt_bytes(envelope, 0, "lens_l3"_hk, plan.lens_bytes, plan.has_lens)) {
                return reject("Invalid 'lens_l3' field (expected Bytes)");
            }
            if (plan.has_lens) {
                if (plan.lens_bytes.empty() ||
                    plan.lens_bytes.size() > dendron_detail::kMaxAstPayloadBytes ||
                    !claim_bytes(plan.lens_bytes.size()) ||
                    !dendron_detail::is_valid_lite3_object_bytes(
                        reinterpret_cast<const uint8_t*>(plan.lens_bytes.data()), plan.lens_bytes.size())) {
                    return reject("Malformed or oversized 'lens_l3' Lite3 buffer");
                }
            }

            // 6. ctx_l3 (optional Bytes)
            std::span<const std::byte> ctx_bytes{};
            bool has_ctx = false;
            if (!dendron_detail::read_opt_bytes(envelope, 0, "ctx_l3"_hk, ctx_bytes, has_ctx)) {
                return reject("Invalid 'ctx_l3' field (expected Bytes)");
            }
            if (has_ctx && !ctx_bytes.empty()) {
                if (!claim_bytes(ctx_bytes.size()) ||
                    !dendron_detail::is_valid_lite3_object_bytes(
                        reinterpret_cast<const uint8_t*>(ctx_bytes.data()), ctx_bytes.size())) {
                    return reject("Malformed 'ctx_l3' Lite3 buffer");
                }
                plan.ctx_owned_buf = morphe::Buffer(
                    reinterpret_cast<const uint8_t*>(ctx_bytes.data()), ctx_bytes.size());
                plan.ctx_view = plan.ctx_owned_buf.view();
            }

            // 7. projections (optional array)
            size_t proj_ofs = 0;
            if (!dendron_detail::read_opt_arr(envelope, 0, "projections"_hk, proj_ofs, present)) {
                return reject("Invalid 'projections' field");
            }
            if (present) {
                const uint32_t nproj = envelope.arr_size(proj_ofs);
                if (!claim_objs(nproj)) return reject("'projections' exceeds envelope budget");
                plan.projections.reserve(nproj);
                for (uint32_t i = 0; i < nproj; ++i) {
                    auto p_ofs = envelope.arr_try_get_obj(proj_ofs, i);
                    if (!p_ofs) return reject("Non-object entry in 'projections'");

                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!dendron_detail::read_opt_str(envelope, *p_ofs, "alias"_hk, alias_sv, a_p) ||
                        !dendron_detail::read_opt_str(envelope, *p_ofs, "prop"_hk, prop_sv, pr_p) ||
                        !pr_p || prop_sv.empty()) {
                        return reject("Invalid projection entry");
                    }
                    const std::string_view eff_alias =
                        (a_p && !alias_sv.empty()) ? alias_sv : std::string_view(plan.root_alias);
                    if ((a_p && !claim_bytes(alias_sv.size())) || !claim_bytes(prop_sv.size())) {
                        return reject("Projection strings exceed envelope budget");
                    }
                    Query::AggOp agg = Query::AggOp::None;
                    int64_t agg_v = static_cast<int64_t>(Query::AggOp::None);
                    bool agg_p = false;
                    if (!dendron_detail::read_opt_i64(envelope, *p_ofs, "agg"_hk, agg_v, agg_p)) {
                        return reject("Invalid projection 'agg'");
                    }
                    if (agg_p) {
                        if (!dendron_detail::is_valid_agg_i64(agg_v)) {
                            return reject("Out-of-range projection 'agg'");
                        }
                        agg = static_cast<Query::AggOp>(agg_v);
                    }
                    bool dist_v = false;
                    bool dist_p = false;
                    if (!dendron_detail::read_opt_bool(envelope, *p_ofs, "distinct"_hk, dist_v, dist_p)) {
                        return reject("Invalid projection 'distinct'");
                    }
                    ProjSpec ps{};
                    ps.alias.assign(eff_alias.data(), eff_alias.size());
                    ps.prop.assign(prop_sv.data(), prop_sv.size());
                    ps.full_name = ps.alias + "." + ps.prop;
                    ps.agg = agg;
                    ps.distinct = dist_p ? dist_v : false;
                    if (agg != Query::AggOp::None) plan.has_agg = true;
                    plan.projections.push_back(std::move(ps));
                }
            }

            // 8. sorts (optional array)
            size_t sorts_ofs = 0;
            if (!dendron_detail::read_opt_arr(envelope, 0, "sorts"_hk, sorts_ofs, present)) {
                return reject("Invalid 'sorts' field");
            }
            if (present) {
                const uint32_t nsorts = envelope.arr_size(sorts_ofs);
                if (!claim_objs(nsorts)) return reject("'sorts' exceeds envelope budget");
                plan.sorts.reserve(nsorts);
                for (uint32_t i = 0; i < nsorts; ++i) {
                    auto s_ofs = envelope.arr_try_get_obj(sorts_ofs, i);
                    if (!s_ofs) return reject("Non-object entry in 'sorts'");

                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!dendron_detail::read_opt_str(envelope, *s_ofs, "alias"_hk, alias_sv, a_p) ||
                        !dendron_detail::read_opt_str(envelope, *s_ofs, "prop"_hk, prop_sv, pr_p) ||
                        !pr_p || prop_sv.empty()) {
                        return reject("Invalid sort entry");
                    }
                    const std::string_view eff_alias =
                        (a_p && !alias_sv.empty()) ? alias_sv : std::string_view(plan.root_alias);
                    if ((a_p && !claim_bytes(alias_sv.size())) || !claim_bytes(prop_sv.size())) {
                        return reject("Sort strings exceed envelope budget");
                    }
                    bool asc = true;
                    bool asc_p = false;
                    if (!dendron_detail::read_opt_bool(envelope, *s_ofs, "asc"_hk, asc, asc_p)) {
                        return reject("Invalid sort 'asc'");
                    }
                    SortSpec ss{};
                    ss.alias.assign(eff_alias.data(), eff_alias.size());
                    ss.prop.assign(prop_sv.data(), prop_sv.size());
                    ss.key = ss.alias + "." + ss.prop;
                    ss.asc = asc_p ? asc : true;
                    plan.sorts.push_back(std::move(ss));
                }
            }

            // 9. groups (optional array)
            size_t groups_ofs = 0;
            if (!dendron_detail::read_opt_arr(envelope, 0, "groups"_hk, groups_ofs, present)) {
                return reject("Invalid 'groups' field");
            }
            if (present) {
                const uint32_t ngroups = envelope.arr_size(groups_ofs);
                if (!claim_objs(ngroups)) return reject("'groups' exceeds envelope budget");
                plan.groups.reserve(ngroups);
                for (uint32_t i = 0; i < ngroups; ++i) {
                    auto g_ofs = envelope.arr_try_get_obj(groups_ofs, i);
                    if (!g_ofs) return reject("Non-object entry in 'groups'");

                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!dendron_detail::read_opt_str(envelope, *g_ofs, "alias"_hk, alias_sv, a_p) ||
                        !dendron_detail::read_opt_str(envelope, *g_ofs, "prop"_hk, prop_sv, pr_p) ||
                        !pr_p || prop_sv.empty()) {
                        return reject("Invalid group entry");
                    }
                    const std::string_view eff_alias =
                        (a_p && !alias_sv.empty()) ? alias_sv : std::string_view(plan.root_alias);
                    if ((a_p && !claim_bytes(alias_sv.size())) || !claim_bytes(prop_sv.size())) {
                        return reject("Group strings exceed envelope budget");
                    }
                    GroupSpec gs{};
                    gs.alias.assign(eff_alias.data(), eff_alias.size());
                    gs.prop.assign(prop_sv.data(), prop_sv.size());
                    gs.key = gs.alias + "." + gs.prop;
                    plan.groups.push_back(std::move(gs));
                }
            }

            // 10. distinct / limit / offset / flat_rows
            if (!dendron_detail::read_opt_bool(envelope, 0, "distinct"_hk, plan.distinct, present)) {
                return reject("Invalid 'distinct' field");
            }
            int64_t lim_v = 0;
            if (!dendron_detail::read_opt_i64(envelope, 0, "limit"_hk, lim_v, present)) {
                return reject("Invalid 'limit' field");
            }
            if (present) {
                if (lim_v < 0) return reject("Negative 'limit'");
                plan.row_limit = static_cast<size_t>(lim_v);
            }
            int64_t ofs_v = 0;
            if (!dendron_detail::read_opt_i64(envelope, 0, "offset"_hk, ofs_v, present)) {
                return reject("Invalid 'offset' field");
            }
            if (present) {
                if (ofs_v < 0) return reject("Negative 'offset'");
                plan.row_offset = static_cast<size_t>(ofs_v);
            }
            if (!dendron_detail::read_opt_bool(envelope, 0, "flat_rows"_hk, plan.flat_rows, present)) {
                return reject("Invalid 'flat_rows' field");
            }

            // Resolve alias table & slots
            plan.root_slot = plan.intern_alias(plan.root_alias);
            for (auto& st : plan.steps) {
                if (!st.from_alias.empty()) {
                    st.source_slot = plan.find_alias(st.from_alias);
                    if (st.source_slot == SIZE_MAX) {
                        return reject("Step 'from' references unbound alias");
                    }
                }
                st.target_slot = plan.intern_alias(st.as_alias);
                if (plan.alias_names.size() > dendron_detail::kMaxInlineAliases) {
                    return reject("Too many query aliases (max 16)");
                }
            }
            for (auto& p : plan.projections) p.slot = plan.find_alias(p.alias);
            for (auto& s : plan.sorts) s.slot = plan.find_alias(s.alias);
            for (auto& g : plan.groups) g.slot = plan.find_alias(g.alias);
            plan.needs_fields = (!plan.sorts.empty() || !plan.groups.empty() || plan.has_agg);
            return true;
        } catch (const std::exception& e) {
            return reject(e.what());
        } catch (...) {
            return reject("Failed to parse query envelope");
        }
    }

    // ---- Phase 2: Resolve seed frontier ----
    static RpcStatus resolve_frontier(Engine& engine,
                                      const ParsedPlan& plan,
                                      uint32_t principal_id,
                                      std::vector<uint64_t>& frontier,
                                      std::string& err_out) {
        try {
            switch (plan.seed_kind) {
                case SeedKind::Nodes: {
                    frontier = plan.seed_node_ids;
                    break;
                }
                case SeedKind::KvPrefix: {
                    auto kvs = engine.scan_kv_prefix(
                        plan.seed_kv_prefix, "", plan.seed_scan_limit, principal_id);
                    frontier.reserve(kvs.size());
                    for (const auto& [k, v] : kvs) {
                        uint64_t id = 0;
                        if (dendron_detail::try_extract_index_id(k, v, id)) {
                            frontier.push_back(id);
                        }
                    }
                    break;
                }
                case SeedKind::PropIndex: {
                    auto entities = engine.property_index().query(
                        plan.seed_prop_scope, plan.seed_prop_query, plan.seed_scan_limit);
                    frontier.reserve(entities.size());
                    for (const auto& ent : entities) {
                        uint64_t id = 0;
                        if (dendron_detail::try_parse_entity_id(ent, id)) {
                            frontier.push_back(id);
                        }
                    }
                    break;
                }
            }
            std::sort(frontier.begin(), frontier.end());
            frontier.erase(std::unique(frontier.begin(), frontier.end()), frontier.end());
            return RpcStatus::Ok;
        } catch (const std::exception& e) {
            err_out = e.what();
            return RpcStatus::InternalError;
        } catch (...) {
            err_out = "Error resolving query seed frontier";
            return RpcStatus::InternalError;
        }
    }

    // ---- Phase 3: Traverse hops, evaluate BytecodeVM predicate & CompiledLens ----
    static RpcStatus traverse_and_eval(
        Engine& engine,
        const ParsedPlan& plan,
        const std::vector<uint64_t>& frontier,
        const std::shared_ptr<const dendron::BytecodeProgram>& pred_prog,
        const std::shared_ptr<const dendron::CompiledLens>& compiled_lens,
        uint32_t principal_id,
        dendron::ExecLimits limits,
        std::vector<EvalRow>& rows,
        std::string& err_out) {
        const size_t cap = engine.get_settings().prefix_scan_limit;
        const size_t max_paths = std::min<size_t>(dendron_detail::kDefaultMaxIntermediatePaths, cap);
        const size_t max_rows = std::min<size_t>(dendron_detail::kDefaultMaxResultRows, cap);

        const bool can_short_circuit =
            plan.row_limit.has_value() && plan.sorts.empty() && plan.groups.empty() &&
            !plan.has_agg && !plan.distinct;
        size_t short_circuit_target = SIZE_MAX;
        if (can_short_circuit) {
            const size_t ofs_val = plan.row_offset.value_or(0);
            const size_t lim_val = *plan.row_limit;
            if (lim_val <= SIZE_MAX - ofs_val) {
                short_circuit_target = ofs_val + lim_val;
            }
            if (short_circuit_target == 0) {
                return RpcStatus::Ok;
            }
        }

        // Reusable stack-allocated VM frames (zero heap allocations per row in BytecodeVM::run)
        dendron::EvalFrame pred_frame;
        dendron::EvalFrame lens_frame;
        dendron::HostContext host_ctx;
        std::array<Node*, dendron_detail::kMaxInlineAliases> raw_nodes{};
        DendronRowContext row_ctx{};
        row_ctx.engine = &engine;
        row_ctx.alias_names = plan.alias_names.data();
        row_ctx.alias_nodes = raw_nodes.data();
        row_ctx.alias_count = plan.alias_names.size();
        row_ctx.root_slot = plan.root_slot;
        row_ctx.ctx = plan.ctx_view;
        row_ctx.principal_id = principal_id;
        host_ctx.set(kDendronRowContextHostSlot, &row_ctx);

        morphe::Buffer lens_out;
        morphe::Buffer aligned_in_scratch;
        morphe::Buffer empty_obj_buf;
        if (compiled_lens) {
            empty_obj_buf.init_object();
        }

        const size_t nproj = plan.projections.size();
        bool reached_short_circuit = false;

        auto process_candidate_tuple = [&](const std::array<std::shared_ptr<Node>,
                                                            dendron_detail::kMaxInlineAliases>& slots) -> RpcStatus {
            for (size_t i = 0; i < plan.alias_names.size(); ++i) {
                raw_nodes[i] = slots[i].get();
            }

            if (pred_prog) {
                pred_frame.reset();
                const dendron::ExecResult res =
                    dendron::BytecodeVM::run(*pred_prog, pred_frame, host_ctx, limits);
                if (!res.ok()) {
                    if (dendron_detail::is_budget_error(res.error)) {
                        err_out = "Predicate execution budget exceeded";
                        return RpcStatus::BudgetExceeded;
                    }
                    err_out = "Predicate execution runtime error";
                    return RpcStatus::InternalError;
                }
                if (!res.value.as_bool()) {
                    return RpcStatus::Ok;
                }
            }

            if (rows.size() >= max_rows) {
                err_out = "Result row accumulation budget exceeded";
                return RpcStatus::BudgetExceeded;
            }

            morphe::BufferView lens_view{};
            if (compiled_lens) {
                Node* root_node = raw_nodes[plan.root_slot];
                morphe::BufferView in_view =
                    (root_node != nullptr) ? root_node->payload_view() : morphe::BufferView{};
                if (in_view.empty() || !dendron_detail::is_valid_lite3_object_view(in_view)) {
                    in_view = empty_obj_buf.view();
                } else if ((reinterpret_cast<std::uintptr_t>(in_view.data()) %
                            alignof(morphe::PackedNodeLayout)) != 0) {
                    aligned_in_scratch = morphe::Buffer(in_view.data(), in_view.size());
                    in_view = aligned_in_scratch.view();
                }

                lens_frame.reset();
                const dendron::ExecResult lres =
                    compiled_lens->apply(in_view, lens_out, lens_frame, plan.ctx_view);
                if (!lres.ok()) {
                    if (dendron_detail::is_budget_error(lres.error)) {
                        err_out = "Lens execution budget exceeded";
                        return RpcStatus::BudgetExceeded;
                    }
                    err_out = "Lens execution runtime error";
                    return RpcStatus::InternalError;
                }
                lens_view = lens_out.view();
            }

            auto read_field = [&](size_t slot, std::string_view prop,
                                  dendron_detail::CellValue& cell) -> bool {
                if (compiled_lens && slot == plan.root_slot) {
                    return dendron_detail::read_cell_from_view(lens_view, prop, cell);
                }
                if (slot < plan.alias_names.size() && raw_nodes[slot] != nullptr) {
                    return dendron_detail::read_cell_from_node(raw_nodes[slot], prop, cell);
                }
                return false;
            };

            EvalRow row;
            row.projected_values.resize(nproj);
            dendron_detail::CellValue cell;
            for (size_t i = 0; i < nproj; ++i) {
                const auto& p = plan.projections[i];
                if (read_field(p.slot, p.prop, cell)) {
                    row.projected_values[i] = cell.str;
                    if (plan.needs_fields) {
                        row.fields[p.full_name] = cell;
                    }
                }
            }

            if (plan.needs_fields) {
                for (const auto& s : plan.sorts) {
                    if (row.fields.contains(s.key)) continue;
                    if (read_field(s.slot, s.prop, cell)) {
                        row.fields[s.key] = cell;
                    }
                }
                for (const auto& g : plan.groups) {
                    if (row.fields.contains(g.key)) continue;
                    if (read_field(g.slot, g.prop, cell)) {
                        row.fields[g.key] = cell;
                    }
                }
            }

            rows.push_back(std::move(row));
            if (can_short_circuit && rows.size() >= short_circuit_target) {
                reached_short_circuit = true;
            }
            return RpcStatus::Ok;
        };

        try {
            if (plan.steps.empty()) {
                rows.reserve(std::min<size_t>(frontier.size(), std::min(max_rows, short_circuit_target)));
                std::array<std::shared_ptr<Node>, dendron_detail::kMaxInlineAliases> single_slots{};
                for (uint64_t nid : frontier) {
                    auto node = engine.get_node(nid);
                    if (!node || !node->try_load_local(principal_id)) continue;
                    single_slots[plan.root_slot] = std::move(node);
                    const RpcStatus st = process_candidate_tuple(single_slots);
                    if (st != RpcStatus::Ok) return st;
                    if (reached_short_circuit) break;
                }
                return RpcStatus::Ok;
            }

            struct TraversalPath {
                std::array<std::shared_ptr<Node>, dendron_detail::kMaxInlineAliases> slots{};
                size_t last_slot = 0;
            };

            if (frontier.size() > max_paths) {
                err_out = "Initial traversal frontier exceeds intermediate path budget";
                return RpcStatus::BudgetExceeded;
            }

            std::vector<TraversalPath> paths;
            paths.reserve(frontier.size());
            for (uint64_t nid : frontier) {
                auto node = engine.get_node(nid);
                if (!node || !node->try_load_local(principal_id)) continue;
                TraversalPath p;
                p.slots[plan.root_slot] = std::move(node);
                p.last_slot = plan.root_slot;
                paths.push_back(std::move(p));
            }

            std::vector<uint64_t> nbr_buf;
            std::vector<TraversalPath> next_paths;
            for (const auto& step : plan.steps) {
                next_paths.clear();
                next_paths.reserve(std::min(paths.size(), max_paths));
                for (const auto& path : paths) {
                    const size_t src_sl = (step.source_slot == SIZE_MAX) ? path.last_slot : step.source_slot;
                    if (src_sl >= dendron_detail::kMaxInlineAliases || !path.slots[src_sl]) continue;
                    Node* src_node = path.slots[src_sl].get();
                    nbr_buf.clear();
                    if (step.is_out) {
                        src_node->get_neighbors_into(nbr_buf, step.label, step.min_weight, principal_id);
                    } else {
                        src_node->get_in_neighbors_into(nbr_buf, step.label, principal_id);
                    }
                    for (uint64_t dst_id : nbr_buf) {
                        if (next_paths.size() >= max_paths) {
                            err_out = "Multi-hop traversal intermediate path budget exceeded";
                            return RpcStatus::BudgetExceeded;
                        }
                        auto dst_node = engine.get_node(dst_id);
                        if (!dst_node || !dst_node->try_load_local(principal_id)) continue;
                        TraversalPath np = path;
                        np.slots[step.target_slot] = std::move(dst_node);
                        np.last_slot = step.target_slot;
                        next_paths.push_back(std::move(np));
                    }
                }
                paths.swap(next_paths);
                if (paths.empty()) break;
            }

            rows.reserve(std::min<size_t>(paths.size(), std::min(max_rows, short_circuit_target)));
            for (const auto& p : paths) {
                const RpcStatus st = process_candidate_tuple(p.slots);
                if (st != RpcStatus::Ok) return st;
                if (reached_short_circuit) break;
            }
            return RpcStatus::Ok;
        } catch (const std::exception& e) {
            err_out = e.what();
            return RpcStatus::InternalError;
        } catch (...) {
            err_out = "Unexpected error during graph traversal/evaluation";
            return RpcStatus::InternalError;
        }
    }

    // ---- Phase 4: Grouping & Aggregation (length-prefixed keys) ----
    static void apply_grouping(const ParsedPlan& plan, std::vector<EvalRow>& rows) {
        const size_t nproj = plan.projections.size();
        std::unordered_map<std::string, std::vector<EvalRow>> parts;
        std::vector<std::string> order;
        for (auto& r : rows) {
            std::string gk;
            for (const auto& g : plan.groups) {
                if (auto it = r.fields.find(g.key); it != r.fields.end()) {
                    dendron_detail::append_length_prefixed(gk, it->second.str);
                } else {
                    dendron_detail::append_length_prefixed(gk, {});
                }
            }
            auto [pit, ins] = parts.try_emplace(gk);
            if (ins) order.push_back(gk);
            pit->second.push_back(std::move(r));
        }

        std::vector<EvalRow> grouped;
        grouped.reserve(order.size());
        for (const auto& pk : order) {
            const auto& part = parts[pk];
            EvalRow agg_row;
            agg_row.projected_values.resize(nproj);
            for (const auto& g : plan.groups) {
                if (!part.empty()) {
                    if (auto it = part[0].fields.find(g.key); it != part[0].fields.end()) {
                        agg_row.fields[g.key] = it->second;
                    }
                }
            }
            for (size_t i = 0; i < nproj; ++i) {
                const auto& p = plan.projections[i];
                dendron_detail::CellValue cell;
                if (p.agg == Query::AggOp::None) {
                    if (!part.empty()) {
                        if (auto it = part[0].fields.find(p.full_name); it != part[0].fields.end()) {
                            cell = it->second;
                        } else if (i < part[0].projected_values.size()) {
                            cell.kind = dendron_detail::CellValue::Kind::String;
                            cell.str = part[0].projected_values[i];
                        }
                    }
                } else if (p.agg == Query::AggOp::Count) {
                    int64_t cnt = 0;
                    if (p.distinct) {
                        std::unordered_set<std::string_view> dv;
                        for (const auto& r : part) {
                            if (i < r.projected_values.size() && !r.projected_values[i].empty()) {
                                dv.insert(r.projected_values[i]);
                            }
                        }
                        cnt = static_cast<int64_t>(dv.size());
                    } else {
                        cnt = static_cast<int64_t>(part.size());
                    }
                    cell.kind = dendron_detail::CellValue::Kind::Int64;
                    cell.i64 = cnt;
                    dendron_detail::format_i64_into(cnt, cell.str);
                } else {
                    auto acc = telos_abi::morphekvg_pushdown_agg_init();
                    for (const auto& r : part) {
                        if (i >= r.projected_values.size() || r.projected_values[i].empty()) continue;
                        double d = 0.0;
                        const auto& s = r.projected_values[i];
                        auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), d);
                        if (ec == std::errc{} && ptr == s.data() + s.size() && std::isfinite(d)) {
                            acc = telos_abi::morphekvg_pushdown_agg_add(acc, d);
                        }
                    }
                    const double fin = telos_abi::morphekvg_pushdown_agg_finalize(
                        acc, static_cast<uint32_t>(p.agg));
                    cell.kind = dendron_detail::CellValue::Kind::Float64;
                    cell.f64 = fin;
                    dendron_detail::format_f64_into(fin, cell.str);
                }
                agg_row.projected_values[i] = cell.str;
                agg_row.fields[p.full_name] = std::move(cell);
            }
            grouped.push_back(std::move(agg_row));
        }
        rows = std::move(grouped);
    }

    // ---- Phase 5: Distinct (length-prefixed), Strict-Weak Sort & Pagination ----
    static void apply_distinct_sort_page(const ParsedPlan& plan, std::vector<EvalRow>& rows) {
        if (plan.distinct && rows.size() > 1) {
            std::unordered_set<std::string> seen;
            std::vector<EvalRow> uniq;
            uniq.reserve(rows.size());
            for (auto& r : rows) {
                std::string k;
                for (const auto& v : r.projected_values) {
                    dendron_detail::append_length_prefixed(k, v);
                }
                if (seen.insert(std::move(k)).second) {
                    uniq.push_back(std::move(r));
                }
            }
            rows = std::move(uniq);
        }

        if (!plan.sorts.empty() && rows.size() > 1) {
            static const dendron_detail::CellValue kEmptyCell{};
            std::stable_sort(rows.begin(), rows.end(), [&](const EvalRow& a, const EvalRow& b) {
                for (const auto& s : plan.sorts) {
                    const auto ia = a.fields.find(s.key);
                    const auto ib = b.fields.find(s.key);
                    const auto& ca = (ia != a.fields.end()) ? ia->second : kEmptyCell;
                    const auto& cb = (ib != b.fields.end()) ? ib->second : kEmptyCell;
                    const int cmp = dendron_detail::CellValue::compare(ca, cb);
                    if (cmp != 0) {
                        return s.asc ? (cmp < 0) : (cmp > 0);
                    }
                }
                return false;
            });
        }

        const int64_t total = static_cast<int64_t>(rows.size());
        const int64_t ofs = static_cast<int64_t>(std::min<size_t>(
            plan.row_offset.value_or(0),
            static_cast<size_t>(std::numeric_limits<int64_t>::max())));
        const int64_t lim = static_cast<int64_t>(std::min<size_t>(
            plan.row_limit.value_or(0),
            static_cast<size_t>(std::numeric_limits<int64_t>::max())));
        const int64_t end_idx = telos_abi::morphekvg_query_page_end(
            total, ofs, lim, plan.row_limit.has_value());
        if (ofs >= total) {
            rows.clear();
        } else {
            if (end_idx < total) rows.resize(static_cast<size_t>(end_idx));
            if (ofs > 0) rows.erase(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(ofs));
        }
    }

    // ---- Phase 6: Serialize Output with Output Budget Check ----
    static RpcStatus serialize_output(const ParsedPlan& plan,
                                      const std::vector<EvalRow>& rows,
                                      morphe::Buffer& out,
                                      size_t max_output_bytes,
                                      std::string& err_out) {
        using namespace morphe::literals;
        try {
            out.clear();
            out.init_object();
            const size_t rows_ofs = out.set_arr(0, "rows"_hk);
            if (out.size() > max_output_bytes) {
                err_out = "Output buffer budget exceeded";
                return RpcStatus::BudgetExceeded;
            }
            if (plan.flat_rows) {
                for (const auto& r : rows) {
                    const size_t row_ofs = out.arr_append_arr(rows_ofs);
                    for (const auto& val : r.projected_values) {
                        out.arr_append_str(row_ofs, val);
                    }
                    if (out.size() > max_output_bytes) {
                        err_out = "Output buffer budget exceeded";
                        return RpcStatus::BudgetExceeded;
                    }
                }
            } else {
                for (const auto& r : rows) {
                    const size_t row_obj = out.arr_append_obj(rows_ofs);
                    const size_t proj_arr = out.set_arr(row_obj, "proj"_hk);
                    for (const auto& val : r.projected_values) {
                        out.arr_append_str(proj_arr, val);
                    }
                    if (out.size() > max_output_bytes) {
                        err_out = "Output buffer budget exceeded";
                        return RpcStatus::BudgetExceeded;
                    }
                }
            }
            return RpcStatus::Ok;
        } catch (const std::exception& e) {
            err_out = e.what();
            return RpcStatus::InternalError;
        } catch (...) {
            err_out = "Unexpected error serializing query output";
            return RpcStatus::InternalError;
        }
    }

    // ========================================================================
    // Single-Owner Thread-Safe Bounded LRU Cache
    // ========================================================================

    struct PredicateKeyView {
        uint64_t hash = 0;
        std::string_view bytes;

        bool operator==(const PredicateKeyView& o) const noexcept {
            return hash == o.hash && bytes == o.bytes;
        }
    };

    struct PredicateKey {
        uint64_t hash = 0;
        std::string bytes;

        PredicateKeyView view() const noexcept {
            return PredicateKeyView{hash, bytes};
        }
    };

    struct PredicateKeyViewHash {
        size_t operator()(const PredicateKeyView& k) const noexcept {
            return static_cast<size_t>(k.hash);
        }
    };

    struct LensKeyView {
        uint64_t hash = 0;
        std::string_view bytes;
        uint32_t max_steps = 0;
        uint16_t max_depth = 0;
        uint32_t max_loop_iterations = 0;

        bool operator==(const LensKeyView& o) const noexcept {
            return hash == o.hash &&
                   max_steps == o.max_steps &&
                   max_depth == o.max_depth &&
                   max_loop_iterations == o.max_loop_iterations &&
                   bytes == o.bytes;
        }
    };

    struct LensKey {
        uint64_t hash = 0;
        std::string bytes;
        uint32_t max_steps = 0;
        uint16_t max_depth = 0;
        uint32_t max_loop_iterations = 0;

        LensKeyView view() const noexcept {
            return LensKeyView{hash, bytes, max_steps, max_depth, max_loop_iterations};
        }
    };

    struct LensKeyViewHash {
        size_t operator()(const LensKeyView& k) const noexcept {
            return static_cast<size_t>(k.hash);
        }
    };

    // Owning Key lives strictly inside `lru`; `map` holds non-owning KeyView
    // referencing the stable std::list node's `key.bytes`.
    // Member order guarantees `map` is destroyed BEFORE `lru`.
    template <typename Key, typename KeyView, typename Value, typename ViewHash>
    struct BoundedLruCache {
        explicit BoundedLruCache(size_t cap) : capacity(cap) {}

        ~BoundedLruCache() {
            map.clear();
            lru.clear();
        }

        struct NodeEntry {
            Key key;
            Value value;
        };
        using LruList = std::list<NodeEntry>;

        Value get(const KeyView& kv) {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(kv);
            if (it == map.end()) {
                misses.fetch_add(1, std::memory_order_relaxed);
                return Value{};
            }
            if (it->second != lru.begin()) {
                lru.splice(lru.begin(), lru, it->second);
            }
            hits.fetch_add(1, std::memory_order_relaxed);
            return it->second->value;
        }

        void put(Key&& k, Value val) {
            if (capacity == 0) return;
            std::lock_guard<std::mutex> lk(mu);
            if (auto it = map.find(k.view()); it != map.end()) {
                it->second->value = std::move(val);
                if (it->second != lru.begin()) {
                    lru.splice(lru.begin(), lru, it->second);
                }
                return;
            }
            if (lru.size() >= capacity) {
                auto victim = std::prev(lru.end());
                map.erase(victim->key.view());
                lru.erase(victim);
            }
            lru.push_front(NodeEntry{std::move(k), std::move(val)});
            try {
                map.emplace(lru.front().key.view(), lru.begin());
            } catch (...) {
                lru.pop_front();
                throw;
            }
        }

        void clear() {
            std::lock_guard<std::mutex> lk(mu);
            map.clear();
            lru.clear();
        }

        size_t capacity = 512;
        mutable std::mutex mu;
        LruList lru;
        std::unordered_map<KeyView, typename LruList::iterator, ViewHash> map;
        std::atomic<uint64_t> hits{0};
        std::atomic<uint64_t> misses{0};
    };

    static uint64_t hash_lens_key(std::string_view bytes, const dendron::ExecLimits& lim) noexcept {
        const uint64_t h = XXH3_64bits(bytes.data(), bytes.size());
        const uint64_t lim_words[2] = {
            (static_cast<uint64_t>(lim.max_steps) << 32) | static_cast<uint64_t>(lim.max_depth),
            static_cast<uint64_t>(lim.max_loop_iterations),
        };
        return h ^ XXH3_64bits(lim_words, sizeof(lim_words));
    }

    std::shared_ptr<const dendron::BytecodeProgram> get_or_compile_predicate(
        std::span<const std::byte> bytes,
        std::string& err_out) {
        const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const bool cacheable = (bytes.size() <= dendron_detail::kMaxCacheablePayloadBytes);
        const uint64_t h = cacheable ? XXH3_64bits(sv.data(), sv.size()) : 0;
        if (cacheable) {
            if (auto cached = pred_cache_.get(PredicateKeyView{h, sv})) {
                return cached;
            }
        }

        morphe::Buffer aligned_buf(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
        dendron::DecodeOptions dec_opts{};
        dec_opts.verify_fingerprint = true;
        dec_opts.validate_on_decode = true;
        dec_opts.record_spans = false;

        auto dec_res = dendron::decode_lite3(aligned_buf, *row_schema_, dec_opts);
        if (!dec_res.ok()) {
            err_out = dendron_detail::format_diagnostics(
                dec_res.diagnostics(), "Failed to decode predicate_l3");
            return nullptr;
        }

        dendron::PassManager pm;
        pm.add_transform(&dendron::constant_fold);
        pm.add_transform(&dendron::normalize_in_sets);
        pm.enable_bind_locals(true);
        auto sealed_res = pm.run(dec_res.value(), *row_schema_);
        if (!sealed_res.ok()) {
            err_out = dendron_detail::format_diagnostics(
                sealed_res.diagnostics(), "Failed to validate/optimize predicate_l3");
            return nullptr;
        }
        auto mod = std::move(sealed_res.value());
        if (mod->roots.size() != 1) {
            err_out = "predicate_l3 module must have exactly one root node";
            return nullptr;
        }
        const dendron::NodeId root_id = mod->roots[0];
        if (root_id >= mod->nodes.size() ||
            mod->nodes[root_id].category != dendron::NodeCategory::Expr) {
            err_out = "predicate_l3 root node must be an Expr";
            return nullptr;
        }

        auto prog_res = dendron::compile_bytecode(mod, root_id, *row_schema_, *row_engine_);
        if (!prog_res.ok()) {
            err_out = dendron_detail::format_diagnostics(
                prog_res.diagnostics(), "Failed to compile predicate_l3 bytecode");
            return nullptr;
        }

        auto prog = std::move(prog_res.value());
        if (cacheable) {
            pred_cache_.put(PredicateKey{h, std::string(sv.data(), sv.size())}, prog);
        }
        return prog;
    }

    std::shared_ptr<const dendron::CompiledLens> get_or_compile_lens(
        std::span<const std::byte> bytes,
        const dendron::ExecLimits& limits,
        std::string& err_out) {
        const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const bool cacheable = (bytes.size() <= dendron_detail::kMaxCacheablePayloadBytes);
        const uint64_t h = cacheable ? hash_lens_key(sv, limits) : 0;
        if (cacheable) {
            if (auto cached = lens_cache_.get(LensKeyView{
                    h, sv, limits.max_steps, limits.max_depth, limits.max_loop_iterations})) {
                return cached;
            }
        }

        morphe::Buffer aligned_buf(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
        dendron::DecodeOptions dec_opts{};
        dec_opts.verify_fingerprint = true;
        dec_opts.validate_on_decode = true;
        dec_opts.record_spans = false;

        auto dec_res = dendron::decode_lite3(aligned_buf, *lens_schema_, dec_opts);
        if (!dec_res.ok()) {
            err_out = dendron_detail::format_diagnostics(
                dec_res.diagnostics(), "Failed to decode lens_l3");
            return nullptr;
        }

        auto lens_res = dendron::CompiledLens::compile(dec_res.value(), lens_schema_, limits);
        if (!lens_res.ok()) {
            err_out = dendron_detail::format_diagnostics(
                lens_res.diagnostics(), "Failed to compile lens_l3");
            return nullptr;
        }

        auto lens = std::move(lens_res.value());
        if (cacheable) {
            lens_cache_.put(
                LensKey{h, std::string(sv.data(), sv.size()),
                        limits.max_steps, limits.max_depth, limits.max_loop_iterations},
                lens);
        }
        return lens;
    }

    std::shared_ptr<const dendron::Schema> row_schema_;
    std::shared_ptr<const dendron::ExecutionEngine> row_engine_;
    std::shared_ptr<const dendron::Schema> lens_schema_;

    BoundedLruCache<PredicateKey, PredicateKeyView,
                    std::shared_ptr<const dendron::BytecodeProgram>,
                    PredicateKeyViewHash>
        pred_cache_;
    BoundedLruCache<LensKey, LensKeyView,
                    std::shared_ptr<const dendron::CompiledLens>,
                    LensKeyViewHash>
        lens_cache_;
};

} // namespace morphekvg

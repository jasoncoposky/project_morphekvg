#pragma once

#include "morphekvg/morphekvg.hpp"
#include <morphekv/store.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace morphekvg {

enum class PropertyOp : uint8_t {
    Eq = 0,
    Prefix = 1,
    Contains = 2,
    Gt = 3,
    Gte = 4,
    Lt = 5,
    Lte = 6,
    Between = 7,
    UnitEq = 8,
};

struct PropertyQuery {
    std::string attr;
    PropertyOp op = PropertyOp::Eq;
    std::string val;
    double num_min = -std::numeric_limits<double>::infinity();
    double num_max = std::numeric_limits<double>::infinity();
    bool min_inclusive = true;
    bool max_inclusive = true;
};

/**
 * @brief B+Tree-backed Secondary Property Index over MorpheKV.
 *
 * Uses Z3-verified `morphekvg_prop_index.telos` for branchless order-preserving
 * IEEE-754 sortable double hex16 encoding (zero `snprintf`) and `{scope}`-colocated
 * key synthesis (`pidxs:`, `pidxn:`, `pidxu:`, `pidxdel:`).
 */
class PropertyIndex {
public:
    explicit PropertyIndex(morphekv::Engine* store) noexcept : store_(store) {}

    [[nodiscard]] static std::string encode_sortable_double(double value) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        char buf[16];
        telos_abi::morphekvg_pidx_encode_sortable_hex16(bits, as_mut_slice(buf, 16), 0);
        return std::string(buf, 16);
    }

    [[nodiscard]] static double decode_sortable_double(std::string_view hex16) noexcept {
        if (hex16.size() != 16) return 0.0;
        const uint64_t raw = telos_abi::morphekvg_pidx_decode_sortable_hex16(as_slice(hex16), 0);
        double val = 0.0;
        std::memcpy(&val, &raw, sizeof(val));
        return val;
    }

    [[nodiscard]] static std::optional<double> try_parse_double(std::string_view sv) {
        if (sv.empty()) return std::nullopt;
        char stack_buf[64];
        const char* cstr = nullptr;
        std::string heap_buf;
        if (sv.size() < sizeof(stack_buf)) {
            std::memcpy(stack_buf, sv.data(), sv.size());
            stack_buf[sv.size()] = '\0';
            cstr = stack_buf;
        } else {
            heap_buf.assign(sv.data(), sv.size());
            cstr = heap_buf.c_str();
        }
        char* end = nullptr;
        const double v = std::strtod(cstr, &end);
        if (end != cstr + sv.size() || !std::isfinite(v)) return std::nullopt;
        return v;
    }

    void put(std::string_view scope, std::string_view attr, std::string_view val,
             std::string_view entity_key, std::string_view unit = {}) {
        if (!store_ || scope.empty() || attr.empty() || entity_key.empty()) return;

        std::string sk = build_prefix(0, scope, attr);
        sk.reserve(sk.size() + val.size() + 1 + entity_key.size());
        sk.append(val);
        sk.push_back(':');
        sk.append(entity_key);
        store_->put(std::move(sk), "{}", morphekv::INTERNAL_UID);

        if (auto num = try_parse_double(val)) {
            uint64_t bits = 0;
            std::memcpy(&bits, &(*num), sizeof(bits));
            char stack_k[512];
            const int64_t n = telos_abi::morphekvg_pidx_build_num_key(
                as_slice(scope), as_slice(attr), bits, as_slice(entity_key),
                as_mut_slice(stack_k, sizeof(stack_k)));
            if (n > 0) {
                store_->put(std::string(stack_k, static_cast<size_t>(n)), "{}", morphekv::INTERNAL_UID);
            } else {
                std::string nk = build_prefix(1, scope, attr);
                nk += encode_sortable_double(*num);
                nk.push_back(':');
                nk.append(entity_key);
                store_->put(std::move(nk), "{}", morphekv::INTERNAL_UID);
            }
        }

        if (!unit.empty()) {
            std::string uk = build_prefix(2, scope, attr);
            uk.reserve(uk.size() + unit.size() + 1 + entity_key.size());
            uk.append(unit);
            uk.push_back(':');
            uk.append(entity_key);
            store_->put(std::move(uk), "{}", morphekv::INTERNAL_UID);
        }
    }

    void remove(std::string_view scope, std::string_view attr, std::string_view val,
                std::string_view entity_key, std::string_view unit = {}) {
        if (!store_ || scope.empty() || attr.empty() || entity_key.empty()) return;

        std::string sk = build_prefix(0, scope, attr);
        sk.append(val);
        sk.push_back(':');
        sk.append(entity_key);
        store_->del(sk, morphekv::INTERNAL_UID);

        if (auto num = try_parse_double(val)) {
            uint64_t bits = 0;
            std::memcpy(&bits, &(*num), sizeof(bits));
            char stack_k[512];
            const int64_t n = telos_abi::morphekvg_pidx_build_num_key(
                as_slice(scope), as_slice(attr), bits, as_slice(entity_key),
                as_mut_slice(stack_k, sizeof(stack_k)));
            if (n > 0) {
                store_->del(std::string(stack_k, static_cast<size_t>(n)), morphekv::INTERNAL_UID);
            } else {
                std::string nk = build_prefix(1, scope, attr);
                nk += encode_sortable_double(*num);
                nk.push_back(':');
                nk.append(entity_key);
                store_->del(nk, morphekv::INTERNAL_UID);
            }
        }

        if (!unit.empty()) {
            std::string uk = build_prefix(2, scope, attr);
            uk.append(unit);
            uk.push_back(':');
            uk.append(entity_key);
            store_->del(uk, morphekv::INTERNAL_UID);
        }
    }

    void put_tombstone(std::string_view overlay_scope, std::string_view attr,
                       std::string_view val, std::string_view entity_key) {
        if (!store_ || overlay_scope.empty() || attr.empty() || entity_key.empty()) return;
        std::string tk = build_prefix(3, overlay_scope, attr);
        tk.append(val);
        tk.push_back(':');
        tk.append(entity_key);
        store_->put(std::move(tk), "{}", morphekv::INTERNAL_UID);
    }

    [[nodiscard]] std::vector<std::string> query_eq(std::string_view scope, std::string_view attr,
                                                    std::string_view val, size_t limit = 1000) const {
        if (!store_ || scope.empty() || attr.empty() || limit == 0) return {};
        std::string pfx = build_prefix(0, scope, attr);
        pfx.append(val);
        pfx.push_back(':');
        auto keys = store_->get_prefix_keys_all_shards(pfx, "", limit, morphekv::INTERNAL_UID);
        std::vector<std::string> out;
        out.reserve(keys.size());
        for (const auto& k : keys) {
            if (k.size() > pfx.size()) out.emplace_back(k.data() + pfx.size(), k.size() - pfx.size());
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> query_prefix(std::string_view scope, std::string_view attr,
                                                        std::string_view val_prefix, size_t limit = 1000) const {
        if (!store_ || scope.empty() || attr.empty() || limit == 0) return {};
        std::string base = build_prefix(0, scope, attr);
        const size_t base_len = base.size();
        base.append(val_prefix);
        auto keys = store_->get_prefix_keys_all_shards(base, "", limit, morphekv::INTERNAL_UID);
        std::vector<std::string> out;
        out.reserve(keys.size());
        for (const auto& k : keys) {
            if (k.size() <= base_len) continue;
            std::string_view rest(k.data() + base_len, k.size() - base_len);
            const size_t colon = rest.find(':');
            if (colon != std::string_view::npos) out.emplace_back(rest.substr(colon + 1));
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> query_numeric_range(std::string_view scope, std::string_view attr,
                                                               double min_val, bool min_inclusive,
                                                               double max_val, bool max_inclusive,
                                                               size_t limit = 1000) const {
        if (!store_ || scope.empty() || attr.empty() || limit == 0) return {};
        const std::string pfx = build_prefix(1, scope, attr);
        const std::string min_hex = std::isfinite(min_val) ? encode_sortable_double(min_val) : "0000000000000000";
        const std::string max_hex = std::isfinite(max_val) ? encode_sortable_double(max_val) : "ffffffffffffffff";

        std::string cursor = pfx + min_hex;
        std::vector<std::string> out;
        out.reserve(std::min<size_t>(limit, 256));

        while (out.size() < limit) {
            const size_t batch_lim = std::max<size_t>(64, (limit - out.size()) * 2);
            auto keys = store_->get_prefix_keys_all_shards(pfx, cursor, batch_lim, morphekv::INTERNAL_UID);
            if (keys.empty()) break;

            bool hit_upper = false;
            for (const auto& k : keys) {
                if (k.size() <= pfx.size() + 17) continue;
                const std::string_view hex16(k.data() + pfx.size(), 16);
                if (hex16 > max_hex || (!max_inclusive && hex16 == max_hex)) {
                    hit_upper = true;
                    break;
                }
                if (hex16 < min_hex || (!min_inclusive && hex16 == min_hex)) continue;
                out.emplace_back(k.data() + pfx.size() + 17, k.size() - pfx.size() - 17);
                if (out.size() >= limit) break;
            }
            if (hit_upper || keys.size() < batch_lim) break;
            cursor = keys.back();
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> query_unit(std::string_view scope, std::string_view attr,
                                                      std::string_view unit, size_t limit = 1000) const {
        if (!store_ || scope.empty() || attr.empty() || unit.empty() || limit == 0) return {};
        std::string pfx = build_prefix(2, scope, attr);
        pfx.append(unit);
        pfx.push_back(':');
        auto keys = store_->get_prefix_keys_all_shards(pfx, "", limit, morphekv::INTERNAL_UID);
        std::vector<std::string> out;
        out.reserve(keys.size());
        for (const auto& k : keys) {
            if (k.size() > pfx.size()) out.emplace_back(k.data() + pfx.size(), k.size() - pfx.size());
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> query(std::string_view scope, const PropertyQuery& q,
                                                 size_t limit = 1000) const {
        switch (q.op) {
            case PropertyOp::Eq: return query_eq(scope, q.attr, q.val, limit);
            case PropertyOp::Prefix: return query_prefix(scope, q.attr, q.val, limit);
            case PropertyOp::UnitEq: return query_unit(scope, q.attr, q.val, limit);
            case PropertyOp::Gt:
                return query_numeric_range(scope, q.attr, q.num_min, false,
                                           std::numeric_limits<double>::infinity(), true, limit);
            case PropertyOp::Gte:
                return query_numeric_range(scope, q.attr, q.num_min, true,
                                           std::numeric_limits<double>::infinity(), true, limit);
            case PropertyOp::Lt:
                return query_numeric_range(scope, q.attr, -std::numeric_limits<double>::infinity(), true,
                                           q.num_max, false, limit);
            case PropertyOp::Lte:
                return query_numeric_range(scope, q.attr, -std::numeric_limits<double>::infinity(), true,
                                           q.num_max, true, limit);
            case PropertyOp::Between:
                return query_numeric_range(scope, q.attr, q.num_min, q.min_inclusive,
                                           q.num_max, q.max_inclusive, limit);
            case PropertyOp::Contains: {
                if (!store_ || scope.empty() || q.attr.empty() || limit == 0) return {};
                const std::string pfx = build_prefix(0, scope, q.attr);
                auto keys = store_->get_prefix_keys_all_shards(pfx, "", limit * 4, morphekv::INTERNAL_UID);
                std::vector<std::string> out;
                for (const auto& k : keys) {
                    if (k.size() <= pfx.size()) continue;
                    std::string_view rest(k.data() + pfx.size(), k.size() - pfx.size());
                    const size_t colon = rest.find(':');
                    if (colon == std::string_view::npos) continue;
                    if (rest.substr(0, colon).find(q.val) != std::string_view::npos) {
                        out.emplace_back(rest.substr(colon + 1));
                        if (out.size() >= limit) break;
                    }
                }
                return out;
            }
        }
        return {};
    }

    [[nodiscard]] std::vector<std::string> query_merged(std::string_view base_scope,
                                                        std::string_view overlay_scope,
                                                        const PropertyQuery& q,
                                                        size_t limit = 1000) const {
        std::vector<std::string> base = base_scope.empty()
                                            ? std::vector<std::string>{}
                                            : query(base_scope, q, limit);
        if (overlay_scope.empty()) {
            if (q.op != PropertyOp::Eq && q.op != PropertyOp::UnitEq) {
                std::sort(base.begin(), base.end());
                base.erase(std::unique(base.begin(), base.end()), base.end());
            }
            if (base.size() > limit) base.resize(limit);
            return base;
        }

        std::vector<std::string> tkeys;
        if (store_) {
            const std::string tpfx = build_prefix(3, overlay_scope, q.attr);
            tkeys = store_->get_prefix_keys_all_shards(tpfx, "", limit * 4, morphekv::INTERNAL_UID);
        }
        std::vector<std::string> ovl = query(overlay_scope, q, limit);

        // Fast path: untouched overlay (zero tombstones and zero overlay entries) -> zero std::set heap churn
        if (tkeys.empty() && ovl.empty()) {
            if (q.op != PropertyOp::Eq && q.op != PropertyOp::UnitEq) {
                std::sort(base.begin(), base.end());
                base.erase(std::unique(base.begin(), base.end()), base.end());
            }
            if (base.size() > limit) base.resize(limit);
            return base;
        }

        std::set<std::string> merged;
        for (auto& e : base) merged.insert(std::move(e));
        if (!tkeys.empty()) {
            const std::string tpfx = build_prefix(3, overlay_scope, q.attr);
            for (const auto& tk : tkeys) {
                if (tk.size() <= tpfx.size()) continue;
                std::string_view rest(tk.data() + tpfx.size(), tk.size() - tpfx.size());
                const size_t colon = rest.find(':');
                if (colon != std::string_view::npos) {
                    merged.erase(std::string(rest.substr(colon + 1)));
                }
            }
        }
        for (auto& e : ovl) merged.insert(std::move(e));
        std::vector<std::string> out;
        out.reserve(std::min(merged.size(), limit));
        for (auto& e : merged) {
            out.push_back(std::move(e));
            if (out.size() >= limit) break;
        }
        return out;
    }

private:
    static std::string build_prefix(uint32_t kind, std::string_view scope, std::string_view attr) {
        char stack_buf[256];
        const int64_t n = telos_abi::morphekvg_pidx_build_prefix(
            kind, as_slice(scope), as_slice(attr), as_mut_slice(stack_buf, sizeof(stack_buf)));
        if (n > 0) return std::string(stack_buf, static_cast<size_t>(n));
        const size_t cap = scope.size() + attr.size() + 16;
        std::string out(cap, '\0');
        const int64_t m = telos_abi::morphekvg_pidx_build_prefix(
            kind, as_slice(scope), as_slice(attr), as_mut_slice(out.data(), out.size()));
        if (m <= 0) return {};
        out.resize(static_cast<size_t>(m));
        return out;
    }

    morphekv::Engine* store_{nullptr};
};

} // namespace morphekvg

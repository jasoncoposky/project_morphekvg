#pragma once

#include "morphekvg/engine.hpp"

#include <charconv>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace morphekvg {

enum class AggKind : uint32_t {
    Count = 0,
    Sum = 1,
    Avg = 2,
    Min = 3,
    Max = 4,
};

struct AggMetricSpec {
    std::string name;
    AggKind kind = AggKind::Count;
    std::string value_field;
};

struct AggMetricValue {
    telos_abi::MorphekvgAggAcc raw = telos_abi::morphekvg_pushdown_agg_init();

    void add_sample(double v) noexcept {
        raw = telos_abi::morphekvg_pushdown_agg_add(raw, v);
    }

    void merge_from(const AggMetricValue& other) noexcept {
        raw = telos_abi::morphekvg_pushdown_agg_merge(raw, other.raw);
    }

    [[nodiscard]] double value(AggKind kind) const noexcept {
        return telos_abi::morphekvg_pushdown_agg_finalize(raw, static_cast<uint32_t>(kind));
    }
};

struct ShardScanRequest {
    std::string prefix;
    std::string start_key;
    size_t limit = 1000;
    uint32_t principal_id = INTERNAL_UID;
    std::function<bool(morphe::BufferView)> predicate;
};

struct ShardScanResult {
    std::vector<std::pair<std::string, morphe::Buffer>> rows;
    uint64_t records_scanned = 0;
    uint64_t records_matched = 0;
};

struct ShardAggRequest {
    std::string prefix;
    std::string start_key;
    uint32_t principal_id = INTERNAL_UID;
    std::function<bool(morphe::BufferView)> predicate;
    std::string group_by_field;
    std::vector<AggMetricSpec> metrics;
};

struct ShardAggResult {
    std::map<std::string, std::map<std::string, double>> groups;
    std::map<std::string, std::map<std::string, AggMetricValue>> partial_groups;
    uint64_t records_scanned = 0;
    uint64_t records_matched = 0;

    [[nodiscard]] morphe::Buffer to_morphe_buffer(bool partial = false) const {
        using namespace morphe::literals;
        morphe::Buffer buf;
        buf.init_object();
        buf.set_i64(0, "records_scanned"_hk, static_cast<int64_t>(records_scanned));
        buf.set_i64(0, "records_matched"_hk, static_cast<int64_t>(records_matched));
        buf.set_bool(0, "partial"_hk, partial);
        const size_t gofs = buf.set_obj(0, "groups"_hk);
        if (partial) {
            for (const auto& [gk, m] : partial_groups) {
                const size_t g_entry = buf.set_obj(gofs, morphe::HashedKey(gk));
                for (const auto& [mn, acc] : m) {
                    const size_t aofs = buf.set_obj(g_entry, morphe::HashedKey(mn));
                    buf.set_i64(aofs, "count"_hk, static_cast<int64_t>(acc.raw.count));
                    buf.set_f64(aofs, "sum"_hk, acc.raw.sum);
                    buf.set_f64(aofs, "min_val"_hk, acc.raw.min_val);
                    buf.set_f64(aofs, "max_val"_hk, acc.raw.max_val);
                    buf.set_bool(aofs, "has_value"_hk, acc.raw.has_value);
                }
            }
        } else {
            for (const auto& [gk, m] : groups) {
                const size_t g_entry = buf.set_obj(gofs, morphe::HashedKey(gk));
                for (const auto& [mn, val] : m) {
                    buf.set_f64(g_entry, morphe::HashedKey(mn), val);
                }
            }
        }
        return buf;
    }

    [[nodiscard]] static bool merge_partial_buffers(std::span<const morphe::BufferView> partials,
                                                    const std::vector<AggMetricSpec>& metrics,
                                                    ShardAggResult& out) {
        using namespace morphe::literals;
        out = ShardAggResult{};
        for (const auto& pv : partials) {
            if (pv.size() < morphe::config::node_size) return false;
            out.records_scanned += static_cast<uint64_t>(pv.try_get_i64(0, "records_scanned"_hk).value_or(0));
            out.records_matched += static_cast<uint64_t>(pv.try_get_i64(0, "records_matched"_hk).value_or(0));
            auto gofs = pv.try_get_obj(0, "groups"_hk);
            if (!gofs) continue;
            for (auto git = pv.begin(*gofs), gend = pv.end(*gofs); git != gend; ++git) {
                if (git->value_type != morphe::Type::Object) continue;
                const std::string gk(git->key);
                const size_t g_entry = git->value_offset + 1;
                for (const auto& spec : metrics) {
                    auto aofs = pv.try_get_obj(g_entry, morphe::HashedKey(spec.name));
                    if (!aofs) continue;
                    AggMetricValue inc;
                    inc.raw.count = static_cast<uint64_t>(pv.try_get_i64(*aofs, "count"_hk).value_or(0));
                    inc.raw.sum = pv.try_get_f64(*aofs, "sum"_hk).value_or(0.0);
                    inc.raw.min_val = pv.try_get_f64(*aofs, "min_val"_hk).value_or(0.0);
                    inc.raw.max_val = pv.try_get_f64(*aofs, "max_val"_hk).value_or(0.0);
                    inc.raw.has_value = pv.try_get_bool(*aofs, "has_value"_hk).value_or(false);
                    out.partial_groups[gk][spec.name].merge_from(inc);
                }
            }
        }
        for (const auto& [gk, m] : out.partial_groups) {
            for (const auto& spec : metrics) {
                auto it = m.find(spec.name);
                if (it != m.end()) out.groups[gk][spec.name] = it->second.value(spec.kind);
            }
        }
        return true;
    }
};

/**
 * @brief Zero-copy shard pushdown scanner & grouped aggregator backed by `morphekvg_pushdown.telos`.
 */
class ShardPushdown {
public:
    [[nodiscard]] static ShardScanResult scan(Engine& engine, const ShardScanRequest& req) {
        ShardScanResult res;
        auto kvs = engine.scan_kv_prefix(req.prefix, req.start_key, req.limit * 4, req.principal_id);
        for (auto& [k, vbuf] : kvs) {
            ++res.records_scanned;
            if (vbuf.size() < morphe::config::node_size) continue;
            if (!req.predicate || req.predicate(vbuf.view())) {
                ++res.records_matched;
                res.rows.emplace_back(std::move(k), std::move(vbuf));
                if (res.rows.size() >= req.limit) break;
            }
        }
        return res;
    }

    [[nodiscard]] static ShardAggResult aggregate(Engine& engine, const ShardAggRequest& req) {
        ShardAggResult res;
        auto kvs = engine.scan_kv_prefix(req.prefix, req.start_key,
                                         engine.get_settings().prefix_scan_limit, req.principal_id);
        const morphe::HashedKey group_hk(req.group_by_field);
        std::vector<morphe::HashedKey> metric_hks;
        metric_hks.reserve(req.metrics.size());
        for (const auto& m : req.metrics) metric_hks.emplace_back(m.value_field);

        for (const auto& [_, vbuf] : kvs) {
            ++res.records_scanned;
            if (vbuf.size() < morphe::config::node_size) continue;
            const morphe::BufferView bv = vbuf.view();
            if (req.predicate && !req.predicate(bv)) continue;
            ++res.records_matched;

            std::string gk;
            if (!req.group_by_field.empty()) {
                if (auto sv = bv.try_get_str(0, group_hk)) gk.assign(sv->data(), sv->size());
                else if (auto iv = bv.try_get_i64(0, group_hk)) gk = std::to_string(*iv);
            }
            auto& bucket = res.partial_groups[gk];
            for (size_t i = 0; i < req.metrics.size(); ++i) {
                const auto& spec = req.metrics[i];
                if (spec.kind == AggKind::Count && spec.value_field.empty()) {
                    bucket[spec.name].add_sample(1.0);
                    continue;
                }
                if (auto fv = bv.try_get_f64(0, metric_hks[i])) {
                    bucket[spec.name].add_sample(*fv);
                } else if (auto iv = bv.try_get_i64(0, metric_hks[i])) {
                    bucket[spec.name].add_sample(static_cast<double>(*iv));
                }
            }
        }

        for (const auto& [gk, m] : res.partial_groups) {
            for (const auto& spec : req.metrics) {
                auto it = m.find(spec.name);
                if (it != m.end()) res.groups[gk][spec.name] = it->second.value(spec.kind);
            }
        }
        return res;
    }
};

} // namespace morphekvg

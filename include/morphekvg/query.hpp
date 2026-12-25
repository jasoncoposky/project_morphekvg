#pragma once

#include "morphekvg/engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace morphekvg {

struct ResultRow {
    std::unordered_map<std::string, std::string> fields;
    std::vector<std::string> projected_values;
    std::vector<std::string> projected_names;
    std::vector<std::shared_ptr<Node>> nodes;
};

/**
 * @brief Fluent Graph Traversal & Aggregation Query Engine backed by Z3-verified Telos predicates.
 */
class Query {
public:
    enum class Op : uint32_t { Eq = 0, Ne = 1, Gt = 2, Ge = 3, Lt = 4, Le = 5, Like = 6, NotLike = 7 };
    enum class LogicalOp : uint8_t { And = 0, Or = 1 };
    enum class AggOp : uint32_t { None = 99, Count = 0, Sum = 1, Avg = 2, Min = 3, Max = 4 };

    struct Filter {
        std::string alias;
        std::string key;
        Op op = Op::Eq;
        std::string value;
        uint32_t key_hash = 0;
        bool has_i64 = false;
        bool has_f64 = false;
        int64_t i64_val = 0;
        double f64_val = 0.0;
    };

    struct FilterGroup;
    struct FilterNode {
        std::variant<Filter, std::shared_ptr<FilterGroup>> node;
        LogicalOp prepended_op = LogicalOp::And;
    };

    struct FilterGroup {
        std::vector<FilterNode> nodes;

        FilterGroup& where(std::string_view alias, std::string_view key, Op op, std::string_view value) {
            nodes.push_back({make_filter(alias, key, op, value), LogicalOp::And});
            return *this;
        }
        FilterGroup& or_where(std::string_view alias, std::string_view key, Op op, std::string_view value) {
            nodes.push_back({make_filter(alias, key, op, value), LogicalOp::Or});
            return *this;
        }
        FilterGroup& where_group(std::function<void(FilterGroup&)> cb) {
            auto sub = std::make_shared<FilterGroup>();
            cb(*sub);
            nodes.push_back({std::move(sub), LogicalOp::And});
            return *this;
        }
        FilterGroup& or_where_group(std::function<void(FilterGroup&)> cb) {
            auto sub = std::make_shared<FilterGroup>();
            cb(*sub);
            nodes.push_back({std::move(sub), LogicalOp::Or});
            return *this;
        }
    };

    class OutEdgeBuilder {
    public:
        OutEdgeBuilder(Query& q, std::string_view label, double min_weight)
            : q_(q), label_(label), weight_(min_weight) {}
        Query& as(std::string_view dest_alias) {
            q_.steps_.push_back(OutStep{std::move(label_), weight_, std::string(dest_alias), q_.current_source_alias_});
            q_.current_source_alias_.clear();
            return q_;
        }
    private:
        Query& q_;
        std::string label_;
        double weight_;
    };

    class InEdgeBuilder {
    public:
        InEdgeBuilder(Query& q, std::string_view label) : q_(q), label_(label) {}
        Query& as(std::string_view dest_alias) {
            q_.steps_.push_back(InStep{std::move(label_), std::string(dest_alias), q_.current_source_alias_});
            q_.current_source_alias_.clear();
            return q_;
        }
    private:
        Query& q_;
        std::string label_;
    };

    explicit Query(Engine* engine) noexcept : engine_(engine) {}

    Query& match(std::string_view node_alias) {
        initial_match_ = MatchStep{std::string(node_alias)};
        root_alias_ = std::string(node_alias);
        return *this;
    }

    Query& match_id(uint64_t id, std::string_view alias = "a") {
        starting_nodes_.push_back(id);
        initial_match_ = MatchStep{std::string(alias)};
        root_alias_ = std::string(alias);
        return *this;
    }

    Query& where(std::string_view alias, std::string_view key, Op op, std::string_view value) {
        root_filters_.where(alias, key, op, value);
        return *this;
    }
    Query& or_where(std::string_view alias, std::string_view key, Op op, std::string_view value) {
        root_filters_.or_where(alias, key, op, value);
        return *this;
    }
    Query& where_eq(std::string_view alias, std::string_view key, std::string_view value) {
        return where(alias, key, Op::Eq, value);
    }
    Query& where_group(std::function<void(FilterGroup&)> cb) {
        root_filters_.where_group(std::move(cb));
        return *this;
    }
    Query& or_where_group(std::function<void(FilterGroup&)> cb) {
        root_filters_.or_where_group(std::move(cb));
        return *this;
    }

    OutEdgeBuilder out(std::string_view edge_label, double min_weight = -999999.0) {
        return OutEdgeBuilder(*this, edge_label, min_weight);
    }
    InEdgeBuilder in(std::string_view edge_label) {
        return InEdgeBuilder(*this, edge_label);
    }
    Query& from(std::string_view alias) {
        current_source_alias_.assign(alias.data(), alias.size());
        return *this;
    }

    Query& return_(std::string_view alias, std::string_view property,
                   AggOp agg = AggOp::None, bool distinct = false) {
        projections_.push_back(ReturnStep{std::string(alias), std::string(property), agg, distinct});
        return *this;
    }

    Query& order_by(std::string_view alias, std::string_view property, bool ascending = true) {
        sorts_.push_back(SortStep{std::string(alias), std::string(property), ascending});
        return *this;
    }
    Query& group_by(std::string_view alias, std::string_view property) {
        groups_.push_back(GroupStep{std::string(alias), std::string(property)});
        return *this;
    }
    Query& distinct(bool enable = true) noexcept { distinct_ = enable; return *this; }
    Query& limit(size_t lim) noexcept { limit_ = lim; return *this; }
    Query& offset(size_t ofs) noexcept { offset_ = ofs; return *this; }
    Query& set_principal_id(uint32_t uid) noexcept { principal_id_ = uid; return *this; }
    Query& set_flat_rows(bool enable = true) noexcept { flat_rows_ = enable; return *this; }

    [[nodiscard]] std::vector<ResultRow> execute() {
        std::vector<ResultRow> results;
        if (!engine_) return results;

        std::vector<uint64_t> frontier = resolve_frontier();
        if (frontier.empty()) return results;

        bool has_agg = false;
        for (const auto& p : projections_) {
            if (p.agg != AggOp::None) { has_agg = true; break; }
        }
        const bool needs_fields = (!sorts_.empty() || !groups_.empty() || has_agg);
        const bool populate_fields = needs_fields || !flat_rows_;

        // Precompute alias table & slots
        std::vector<std::string> alias_names;
        auto intern_alias = [&](std::string_view a) -> size_t {
            for (size_t i = 0; i < alias_names.size(); ++i) {
                if (alias_names[i] == a) return i;
            }
            alias_names.emplace_back(a);
            return alias_names.size() - 1;
        };
        auto find_alias = [&](std::string_view a) -> size_t {
            for (size_t i = 0; i < alias_names.size(); ++i) {
                if (alias_names[i] == a) return i;
            }
            return SIZE_MAX;
        };

        const size_t root_slot = intern_alias(root_alias_);
        struct ResolvedStep {
            bool is_out = true;
            std::string_view label;
            double min_weight = -999999.0;
            size_t source_slot = SIZE_MAX;
            size_t target_slot = 0;
        };
        std::vector<ResolvedStep> rsteps;
        rsteps.reserve(steps_.size());
        for (const auto& st : steps_) {
            if (const auto* o = std::get_if<OutStep>(&st)) {
                const size_t ss = o->source_alias.empty() ? SIZE_MAX : intern_alias(o->source_alias);
                const size_t ts = intern_alias(o->target_alias);
                rsteps.push_back({true, o->label, o->min_weight, ss, ts});
            } else if (const auto* in_s = std::get_if<InStep>(&st)) {
                const size_t ss = in_s->source_alias.empty() ? SIZE_MAX : intern_alias(in_s->source_alias);
                const size_t ts = intern_alias(in_s->target_alias);
                rsteps.push_back({false, in_s->label, -999999.0, ss, ts});
            }
        }

        const size_t nproj = projections_.size();
        std::vector<std::string> proj_full_names(nproj);
        std::vector<morphe::HashedKey> proj_hks(nproj);
        std::vector<size_t> proj_slots(nproj);
        for (size_t i = 0; i < nproj; ++i) {
            proj_full_names[i] = projections_[i].alias + "." + projections_[i].property;
            proj_hks[i] = morphe::HashedKey(projections_[i].property);
            proj_slots[i] = find_alias(projections_[i].alias);
        }

        std::vector<std::string> sort_keys(sorts_.size());
        std::vector<morphe::HashedKey> sort_hks(sorts_.size());
        std::vector<size_t> sort_slots(sorts_.size());
        for (size_t i = 0; i < sorts_.size(); ++i) {
            sort_keys[i] = sorts_[i].alias + "." + sorts_[i].property;
            sort_hks[i] = morphe::HashedKey(sorts_[i].property);
            sort_slots[i] = find_alias(sorts_[i].alias);
        }

        std::vector<std::string> group_keys(groups_.size());
        std::vector<morphe::HashedKey> group_hks(groups_.size());
        std::vector<size_t> group_slots(groups_.size());
        for (size_t i = 0; i < groups_.size(); ++i) {
            group_keys[i] = groups_[i].alias + "." + groups_[i].property;
            group_hks[i] = morphe::HashedKey(groups_[i].property);
            group_slots[i] = find_alias(groups_[i].alias);
        }

        // Compact TraversalPath (16 inline slots, zero heap alloc for typical joins)
        constexpr size_t kInlineSlots = 16;
        struct TraversalPath {
            std::array<std::shared_ptr<Node>, 16> slots{};
            size_t last_slot = 0;
        };

        auto eval_filters_on_path = [&](const TraversalPath& path) -> uint32_t {
            if (root_filters_.nodes.empty()) return 1u; // True
            return eval_group(root_filters_, [&](std::string_view alias) -> Node* {
                const size_t sl = find_alias(alias);
                if (sl < kInlineSlots && path.slots[sl]) return path.slots[sl].get();
                return nullptr;
            });
        };

        std::vector<TraversalPath> paths;
        paths.reserve(frontier.size());
        for (uint64_t nid : frontier) {
            auto node = engine_->get_node(nid);
            if (!node || !node->try_load_local(principal_id_)) continue;
            TraversalPath p;
            p.slots[root_slot] = std::move(node);
            p.last_slot = root_slot;
            if (eval_filters_on_path(p) == 0u) continue;
            paths.push_back(std::move(p));
        }

        // Expand traversal hops
        std::vector<uint64_t> nbr_buf;
        std::vector<TraversalPath> next_paths;
        for (const auto& step : rsteps) {
            next_paths.clear();
            next_paths.reserve(paths.size());
            for (const auto& path : paths) {
                const size_t src_sl = (step.source_slot == SIZE_MAX) ? path.last_slot : step.source_slot;
                if (src_sl >= kInlineSlots || !path.slots[src_sl]) continue;
                Node* src_node = path.slots[src_sl].get();
                nbr_buf.clear();
                if (step.is_out) {
                    src_node->get_neighbors_into(nbr_buf, step.label, step.min_weight, principal_id_);
                } else {
                    src_node->get_in_neighbors_into(nbr_buf, step.label, principal_id_);
                }
                for (uint64_t dst_id : nbr_buf) {
                    auto dst_node = engine_->get_node(dst_id);
                    if (!dst_node || !dst_node->try_load_local(principal_id_)) continue;
                    TraversalPath np = path;
                    if (step.target_slot < kInlineSlots) {
                        np.slots[step.target_slot] = std::move(dst_node);
                        np.last_slot = step.target_slot;
                    }
                    if (eval_filters_on_path(np) == 0u) continue;
                    next_paths.push_back(std::move(np));
                }
            }
            paths.swap(next_paths);
            if (paths.empty()) break;
        }

        // Project rows
        results.reserve(paths.size());
        for (const auto& p : paths) {
            if (!root_filters_.nodes.empty() && eval_filters_on_path(p) != 1u) continue;
            ResultRow row;
            row.projected_values.resize(nproj);
            if (!flat_rows_) row.projected_names = proj_full_names;
            for (size_t i = 0; i < nproj; ++i) {
                const size_t sl = proj_slots[i];
                if (sl < kInlineSlots && p.slots[sl]) {
                    format_attr_into(p.slots[sl].get(), proj_hks[i], row.projected_values[i]);
                    if (populate_fields) row.fields[proj_full_names[i]] = row.projected_values[i];
                }
            }
            if (needs_fields) {
                for (size_t i = 0; i < sorts_.size(); ++i) {
                    const size_t sl = sort_slots[i];
                    if (sl < kInlineSlots && p.slots[sl] && !row.fields.contains(sort_keys[i])) {
                        std::string v;
                        format_attr_into(p.slots[sl].get(), sort_hks[i], v);
                        row.fields[sort_keys[i]] = std::move(v);
                    }
                }
                for (size_t i = 0; i < groups_.size(); ++i) {
                    const size_t sl = group_slots[i];
                    if (sl < kInlineSlots && p.slots[sl] && !row.fields.contains(group_keys[i])) {
                        std::string v;
                        format_attr_into(p.slots[sl].get(), group_hks[i], v);
                        row.fields[group_keys[i]] = std::move(v);
                    }
                }
            }
            results.push_back(std::move(row));
        }

        if (!groups_.empty() || has_agg) {
            results = apply_grouping(std::move(results), proj_full_names, group_keys);
        }

        if (distinct_ && results.size() > 1) {
            std::unordered_set<std::string> seen;
            std::vector<ResultRow> uniq;
            uniq.reserve(results.size());
            for (auto& r : results) {
                std::string k;
                for (const auto& v : r.projected_values) { k += v; k.push_back('\x1F'); }
                if (seen.insert(std::move(k)).second) uniq.push_back(std::move(r));
            }
            results = std::move(uniq);
        }

        if (!sorts_.empty() && results.size() > 1) {
            std::stable_sort(results.begin(), results.end(), [&](const ResultRow& a, const ResultRow& b) {
                for (size_t i = 0; i < sorts_.size(); ++i) {
                    auto ia = a.fields.find(sort_keys[i]);
                    auto ib = b.fields.find(sort_keys[i]);
                    const std::string_view va = (ia != a.fields.end()) ? ia->second : std::string_view{};
                    const std::string_view vb = (ib != b.fields.end()) ? ib->second : std::string_view{};
                    if (va != vb) return sorts_[i].ascending ? (va < vb) : (va > vb);
                }
                return false;
            });
        }

        // Verified pagination clamping via morphekvg_query_page_end
        const int64_t total = static_cast<int64_t>(results.size());
        const int64_t ofs = static_cast<int64_t>(offset_.value_or(0));
        const int64_t end_idx = telos_abi::morphekvg_query_page_end(
            total, ofs, static_cast<int64_t>(limit_.value_or(0)), limit_.has_value());
        if (ofs >= total) {
            results.clear();
        } else {
            if (end_idx < total) results.resize(static_cast<size_t>(end_idx));
            if (ofs > 0) results.erase(results.begin(), results.begin() + static_cast<std::ptrdiff_t>(ofs));
        }

        return results;
    }

    [[nodiscard]] morphe::Buffer execute_to_buffer() {
        using namespace morphe::literals;
        auto rows = execute();
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "rows"_hk);
        for (const auto& r : rows) {
            const size_t obj = buf.arr_append_obj(arr);
            for (size_t i = 0; i < r.projected_values.size(); ++i) {
                const std::string col = (i < r.projected_names.size())
                                            ? r.projected_names[i]
                                            : ("col_" + std::to_string(i));
                buf.set_str(obj, morphe::HashedKey(col), r.projected_values[i]);
            }
        }
        return buf;
    }

private:
    struct MatchStep { std::string alias; };
    struct OutStep { std::string label; double min_weight; std::string target_alias; std::string source_alias; };
    struct InStep { std::string label; std::string target_alias; std::string source_alias; };
    using Step = std::variant<OutStep, InStep>;
    struct ReturnStep { std::string alias; std::string property; AggOp agg; bool distinct; };
    struct SortStep { std::string alias; std::string property; bool ascending; };
    struct GroupStep { std::string alias; std::string property; };

    static Filter make_filter(std::string_view alias, std::string_view key, Op op, std::string_view value) {
        Filter f;
        f.alias.assign(alias.data(), alias.size());
        f.key.assign(key.data(), key.size());
        f.op = op;
        f.value.assign(value.data(), value.size());
        f.key_hash = morphe::utils::djb2_hash(key);
        if (!value.empty()) {
            int64_t iv = 0;
            auto [pi, eci] = std::from_chars(value.data(), value.data() + value.size(), iv);
            if (eci == std::errc{} && pi == value.data() + value.size()) {
                f.has_i64 = true;
                f.i64_val = iv;
                f.has_f64 = true;
                f.f64_val = static_cast<double>(iv);
            } else {
                double fv = 0.0;
                auto [pf, ecf] = std::from_chars(value.data(), value.data() + value.size(), fv);
                if (ecf == std::errc{} && pf == value.data() + value.size()) {
                    f.has_f64 = true;
                    f.f64_val = fv;
                }
            }
        }
        return f;
    }

    static bool format_attr_into(Node* node, morphe::HashedKey hk, std::string& out) {
        const auto v = node->try_get_attr(hk);
        if (std::holds_alternative<std::monostate>(v)) return false;
        if (const auto* sv = std::get_if<std::string_view>(&v)) { out.assign(sv->data(), sv->size()); return true; }
        if (const auto* iv = std::get_if<int64_t>(&v)) {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), *iv);
            if (ec == std::errc{}) out.assign(buf, static_cast<size_t>(ptr - buf));
            else out = std::to_string(*iv);
            return true;
        }
        if (const auto* fv = std::get_if<double>(&v)) { out = std::to_string(*fv); return true; }
        if (const auto* bv = std::get_if<bool>(&v)) { out = *bv ? "true" : "false"; return true; }
        return false;
    }

    static bool eval_filter_node(Node* node, const Filter& f) {
        const auto attr = node->try_get_attr(morphe::HashedKey(f.key, f.key_hash));
        if (std::holds_alternative<std::monostate>(attr)) return false;
        if (const auto* iv = std::get_if<int64_t>(&attr)) {
            if (f.has_i64 && static_cast<uint32_t>(f.op) <= 5u) {
                return telos_abi::morphekvg_query_cmp_i64(static_cast<uint32_t>(f.op), *iv, f.i64_val);
            }
            if (f.has_f64 && static_cast<uint32_t>(f.op) <= 5u) {
                return telos_abi::morphekvg_query_cmp_f64(static_cast<uint32_t>(f.op), static_cast<double>(*iv), f.f64_val);
            }
        }
        if (const auto* fv = std::get_if<double>(&attr)) {
            if (f.has_f64 && static_cast<uint32_t>(f.op) <= 5u) {
                return telos_abi::morphekvg_query_cmp_f64(static_cast<uint32_t>(f.op), *fv, f.f64_val);
            }
        }
        if (const auto* bv = std::get_if<bool>(&attr)) {
            const std::string_view bsv = *bv ? "true" : "false";
            if (f.op == Op::Eq) return telos_abi::morphekvg_query_icase_eq(as_slice(bsv), as_slice(f.value));
            if (f.op == Op::Ne) return !telos_abi::morphekvg_query_icase_eq(as_slice(bsv), as_slice(f.value));
        }
        if (const auto* sv = std::get_if<std::string_view>(&attr)) {
            switch (f.op) {
                case Op::Eq: return *sv == f.value;
                case Op::Ne: return *sv != f.value;
                case Op::Gt: return *sv > f.value;
                case Op::Ge: return *sv >= f.value;
                case Op::Lt: return *sv < f.value;
                case Op::Le: return *sv <= f.value;
                case Op::Like: return match_like(*sv, f.value);
                case Op::NotLike: return !match_like(*sv, f.value);
            }
        }
        return false;
    }

    static bool match_like(std::string_view s, std::string_view pat) {
        if (pat.empty()) return s.empty();
        if (pat.back() == '%' && pat.find('%') == pat.size() - 1) {
            return telos_abi::morphekvg_query_icase_starts_with(as_slice(s), as_slice(pat.substr(0, pat.size() - 1)));
        }
        if (pat.front() == '%' && pat.back() == '%' && pat.size() >= 2) {
            const std::string_view sub = pat.substr(1, pat.size() - 2);
            return s.find(sub) != std::string_view::npos;
        }
        return telos_abi::morphekvg_query_icase_eq(as_slice(s), as_slice(pat));
    }

    template <typename LookupFn>
    static uint32_t eval_group(const FilterGroup& g, LookupFn&& lookup) {
        if (g.nodes.empty()) return 1u;
        uint32_t res = 1u;
        bool first = true;
        for (const auto& n : g.nodes) {
            uint32_t v = 2u;
            if (const auto* f = std::get_if<Filter>(&n.node)) {
                if (Node* nd = lookup(f->alias)) v = eval_filter_node(nd, *f) ? 1u : 0u;
            } else if (const auto* sub = std::get_if<std::shared_ptr<FilterGroup>>(&n.node)) {
                v = (*sub) ? eval_group(**sub, lookup) : 1u;
            }
            if (first) { res = v; first = false; }
            else if (n.prepended_op == LogicalOp::Or) res = telos_abi::morphekvg_query_tb_or(res, v);
            else res = telos_abi::morphekvg_query_tb_and(res, v);
        }
        return res;
    }

    std::vector<uint64_t> resolve_frontier() const {
        if (!starting_nodes_.empty()) {
            auto out = starting_nodes_;
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        }
        std::vector<uint64_t> out;
        auto kvs = engine_->scan_kv_prefix("n:{", "", engine_->get_settings().prefix_scan_limit, principal_id_);
        out.reserve(kvs.size());
        for (const auto& [k, _] : kvs) {
            if (telos_abi::morphekvg_engine_is_node_key(as_slice(k))) {
                uint64_t id = 0;
                auto [ptr, ec] = std::from_chars(k.data() + 3, k.data() + 19, id, 16);
                if (ec == std::errc{} && ptr == k.data() + 19) out.push_back(id);
            }
        }
        return out;
    }

    std::vector<ResultRow> apply_grouping(std::vector<ResultRow> rows,
                                          const std::vector<std::string>& proj_names,
                                          const std::vector<std::string>& group_keys) const {
        std::unordered_map<std::string, std::vector<ResultRow>> parts;
        std::vector<std::string> order;
        for (auto& r : rows) {
            std::string gk;
            for (const auto& col : group_keys) {
                auto it = r.fields.find(col);
                if (it != r.fields.end()) gk += it->second;
                gk.push_back('|');
            }
            auto [pit, ins] = parts.try_emplace(gk);
            if (ins) order.push_back(gk);
            pit->second.push_back(std::move(r));
        }

        std::vector<ResultRow> out;
        out.reserve(order.size());
        for (const auto& pk : order) {
            const auto& part = parts[pk];
            ResultRow agg_row;
            agg_row.projected_values.resize(projections_.size());
            if (!flat_rows_) agg_row.projected_names = proj_names;
            for (const auto& col : group_keys) {
                if (!part.empty()) {
                    if (auto it = part[0].fields.find(col); it != part[0].fields.end()) {
                        agg_row.fields[col] = it->second;
                    }
                }
            }
            for (size_t i = 0; i < projections_.size(); ++i) {
                const auto& p = projections_[i];
                std::string val;
                if (p.agg == AggOp::None) {
                    if (!part.empty() && i < part[0].projected_values.size()) val = part[0].projected_values[i];
                } else if (p.agg == AggOp::Count) {
                    if (p.distinct) {
                        std::unordered_set<std::string_view> dv;
                        for (const auto& r : part) {
                            if (i < r.projected_values.size() && !r.projected_values[i].empty()) {
                                dv.insert(r.projected_values[i]);
                            }
                        }
                        val = std::to_string(dv.size());
                    } else {
                        val = std::to_string(part.size());
                    }
                } else {
                    auto acc = telos_abi::morphekvg_pushdown_agg_init();
                    for (const auto& r : part) {
                        if (i >= r.projected_values.size() || r.projected_values[i].empty()) continue;
                        double d = 0.0;
                        const auto& s = r.projected_values[i];
                        auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), d);
                        if (ec == std::errc{} && ptr == s.data() + s.size()) {
                            acc = telos_abi::morphekvg_pushdown_agg_add(acc, d);
                        }
                    }
                    const double fin = telos_abi::morphekvg_pushdown_agg_finalize(acc, static_cast<uint32_t>(p.agg));
                    char num_buf[64];
                    auto [ptr, ec] = std::to_chars(num_buf, num_buf + sizeof(num_buf), fin);
                    val = (ec == std::errc{}) ? std::string(num_buf, static_cast<size_t>(ptr - num_buf))
                                              : std::to_string(fin);
                }
                agg_row.projected_values[i] = val;
                agg_row.fields[proj_names[i]] = std::move(val);
            }
            out.push_back(std::move(agg_row));
        }
        return out;
    }

    Engine* engine_{nullptr};
    uint32_t principal_id_{INTERNAL_UID};
    std::vector<uint64_t> starting_nodes_;
    std::string root_alias_{"__root"};
    bool flat_rows_{false};
    std::optional<MatchStep> initial_match_;
    std::vector<Step> steps_;
    FilterGroup root_filters_;
    std::vector<ReturnStep> projections_;
    std::vector<SortStep> sorts_;
    std::vector<GroupStep> groups_;
    bool distinct_{false};
    std::optional<size_t> limit_;
    std::optional<size_t> offset_;
    std::string current_source_alias_;
};

} // namespace morphekvg

#pragma once

#include "morphekvg/engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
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

    Query& start_index_prefix(std::string prefix) {
        if (prefix.empty()) {
            start_index_prefix_.reset();
        } else {
            start_index_prefix_ = std::move(prefix);
        }
        return *this;
    }

    Query& start_property_query(std::string scope, PropertyQuery q, size_t limit = 100000) {
        start_prop_query_ = PropertyStartSpec{std::move(scope), std::move(q), limit};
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

    void execute_to_flat_buffer(morphe::Buffer& out) {
        using namespace morphe::literals;
        struct FlatRowsGuard {
            bool& flag;
            bool prev;
            ~FlatRowsGuard() { flag = prev; }
        } guard{flat_rows_, flat_rows_};
        flat_rows_ = true;
        auto rows = execute();
        out.clear();
        out.init_object();
        const size_t rows_ofs = out.set_arr(0, "rows"_hk);
        for (const auto& r : rows) {
            const size_t row_ofs = out.arr_append_arr(rows_ofs);
            for (const auto& val : r.projected_values) {
                out.arr_append_str(row_ofs, val);
            }
        }
    }

    [[nodiscard]] static bool resume(Engine& engine,
                                     const std::vector<uint64_t>& starting_nodes,
                                     morphe::BufferView plan,
                                     morphe::Buffer& out,
                                     uint32_t principal_id = INTERNAL_UID) {
        using namespace morphe::literals;
        out.clear();
        if (plan.empty() || plan.data() == nullptr || plan.size() < morphe::config::node_size) {
            return false;
        }
        morphe::PackedNodeLayout root_packed{};
        std::memcpy(&root_packed, plan.data(), sizeof(root_packed));
        const morphe::NodeView root_nv(&root_packed);
        if (root_nv.type() != morphe::Type::Object ||
            root_nv.key_count() > morphe::config::node_key_count ||
            root_nv.size() > plan.size()) {
            return false;
        }

        try {
            const size_t max_objs = plan.size() / morphe::config::node_size;
            size_t decoded_objs = 0;
            auto claim_objs = [&](uint32_t count) noexcept -> bool {
                if (count > max_objs || count > max_objs - decoded_objs) return false;
                decoded_objs += count;
                return true;
            };
            size_t decoded_bytes = 0;
            auto claim_bytes = [&](size_t n) noexcept -> bool {
                if (n > plan.size() || n > plan.size() - decoded_bytes) return false;
                decoded_bytes += n;
                return true;
            };

            Query q(&engine);
            q.set_principal_id(principal_id);

            // 1. root_alias (default "a")
            std::string_view root_alias = "a";
            bool present = false;
            if (!read_opt_str(plan, 0, "root_alias"_hk, root_alias, present)) {
                return false;
            }
            if (present) {
                if (root_alias.empty() || !claim_bytes(root_alias.size())) return false;
            }
            q.match(root_alias);
            if (!starting_nodes.empty()) {
                q.starting_nodes_ = starting_nodes;
            }

            // 2. start_index_prefix (optional)
            std::string_view idx_prefix;
            if (!read_opt_str(plan, 0, "start_index_prefix"_hk, idx_prefix, present)) {
                return false;
            }
            if (present && !idx_prefix.empty()) {
                if (!claim_bytes(idx_prefix.size())) return false;
                q.start_index_prefix(std::string(idx_prefix));
            }

            // 3. prop_query (optional)
            size_t pq_ofs = 0;
            if (!read_opt_obj(plan, 0, "prop_query"_hk, pq_ofs, present)) {
                return false;
            }
            if (present) {
                std::string_view scope_sv;
                bool sc_present = false;
                std::string_view attr_sv;
                bool attr_present = false;
                int64_t op_v = 0;
                bool op_present = false;
                if (!read_opt_str(plan, pq_ofs, "scope"_hk, scope_sv, sc_present) || !sc_present || scope_sv.empty() ||
                    !read_opt_str(plan, pq_ofs, "attr"_hk, attr_sv, attr_present) || !attr_present || attr_sv.empty() ||
                    !read_opt_i64(plan, pq_ofs, "op"_hk, op_v, op_present) || !op_present ||
                    op_v < 0 || op_v > static_cast<int64_t>(PropertyOp::UnitEq)) {
                    return false;
                }
                if (!claim_bytes(scope_sv.size()) || !claim_bytes(attr_sv.size())) {
                    return false;
                }
                PropertyQuery pq{};
                pq.attr.assign(attr_sv.data(), attr_sv.size());
                pq.op = static_cast<PropertyOp>(op_v);

                std::string_view val_sv;
                if (!read_opt_str(plan, pq_ofs, "val"_hk, val_sv, present)) return false;
                if (present) {
                    if (!claim_bytes(val_sv.size())) return false;
                    pq.val.assign(val_sv.data(), val_sv.size());
                }

                double num_v = 0.0;
                if (!read_opt_number(plan, pq_ofs, "num_min"_hk, num_v, present)) return false;
                if (present) pq.num_min = num_v;
                if (!read_opt_number(plan, pq_ofs, "num_max"_hk, num_v, present)) return false;
                if (present) pq.num_max = num_v;

                bool b_v = true;
                if (!read_opt_bool(plan, pq_ofs, "min_inclusive"_hk, b_v, present)) return false;
                if (present) pq.min_inclusive = b_v;
                if (!read_opt_bool(plan, pq_ofs, "max_inclusive"_hk, b_v, present)) return false;
                if (present) pq.max_inclusive = b_v;

                const size_t max_scan_limit = std::min<size_t>(
                    engine.get_settings().prefix_scan_limit,
                    std::numeric_limits<size_t>::max() / 4);
                size_t pq_limit = std::min<size_t>(100000, max_scan_limit);
                int64_t lim_v = 0;
                if (!read_opt_i64(plan, pq_ofs, "limit"_hk, lim_v, present)) return false;
                if (present) {
                    if (lim_v < 0) return false;
                    pq_limit = std::min<size_t>(static_cast<size_t>(lim_v), max_scan_limit);
                }
                q.start_property_query(std::string(scope_sv), std::move(pq), pq_limit);
            }

            // 4. steps (optional array)
            size_t steps_ofs = 0;
            if (!read_opt_arr(plan, 0, "steps"_hk, steps_ofs, present)) {
                return false;
            }
            if (present) {
                const uint32_t nsteps = plan.arr_size(steps_ofs);
                if (!claim_objs(nsteps)) return false;
                for (uint32_t i = 0; i < nsteps; ++i) {
                    auto st_ofs = plan.arr_try_get_obj(steps_ofs, i);
                    if (!st_ofs) return false;

                    std::string_view dir_sv;
                    bool dir_p = false;
                    std::string_view lbl_sv;
                    bool lbl_p = false;
                    std::string_view as_sv;
                    bool as_p = false;
                    if (!read_opt_str(plan, *st_ofs, "dir"_hk, dir_sv, dir_p) || !dir_p ||
                        !read_opt_str(plan, *st_ofs, "label"_hk, lbl_sv, lbl_p) || !lbl_p ||
                        !read_opt_str(plan, *st_ofs, "as"_hk, as_sv, as_p) || !as_p || as_sv.empty()) {
                        return false;
                    }
                    std::string_view from_sv;
                    bool from_p = false;
                    if (!read_opt_str(plan, *st_ofs, "from"_hk, from_sv, from_p)) {
                        return false;
                    }
                    if (!claim_bytes(lbl_sv.size()) || !claim_bytes(as_sv.size()) ||
                        (from_p && !claim_bytes(from_sv.size()))) {
                        return false;
                    }
                    double min_w = -999999.0;
                    bool mw_p = false;
                    if (!read_opt_number(plan, *st_ofs, "min_weight"_hk, min_w, mw_p)) {
                        return false;
                    }
                    if (from_p && !from_sv.empty()) {
                        q.from(from_sv);
                    }
                    if (dir_sv == "out") {
                        q.out(lbl_sv, min_w).as(as_sv);
                    } else if (dir_sv == "in") {
                        q.in(lbl_sv).as(as_sv);
                    } else {
                        return false;
                    }
                }
            }

            // 5. filters (optional recursive group object)
            size_t filters_ofs = 0;
            if (!read_opt_obj(plan, 0, "filters"_hk, filters_ofs, present)) {
                return false;
            }
            if (present) {
                if (!decode_filter_group(plan, filters_ofs, q.root_filters_, 0, claim_objs, claim_bytes)) {
                    return false;
                }
            }

            // 6. projections (optional array)
            size_t proj_ofs = 0;
            if (!read_opt_arr(plan, 0, "projections"_hk, proj_ofs, present)) {
                return false;
            }
            if (present) {
                const uint32_t nproj = plan.arr_size(proj_ofs);
                if (!claim_objs(nproj)) return false;
                for (uint32_t i = 0; i < nproj; ++i) {
                    auto p_ofs = plan.arr_try_get_obj(proj_ofs, i);
                    if (!p_ofs) return false;
                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!read_opt_str(plan, *p_ofs, "alias"_hk, alias_sv, a_p) || !a_p || alias_sv.empty() ||
                        !read_opt_str(plan, *p_ofs, "prop"_hk, prop_sv, pr_p) || !pr_p || prop_sv.empty()) {
                        return false;
                    }
                    if (!claim_bytes(alias_sv.size()) || !claim_bytes(prop_sv.size())) {
                        return false;
                    }
                    AggOp agg = AggOp::None;
                    int64_t agg_v = static_cast<int64_t>(AggOp::None);
                    bool agg_p = false;
                    if (!read_opt_i64(plan, *p_ofs, "agg"_hk, agg_v, agg_p)) {
                        return false;
                    }
                    if (agg_p) {
                        if (!is_valid_agg_i64(agg_v)) return false;
                        agg = static_cast<AggOp>(agg_v);
                    }
                    bool dist_v = false;
                    bool dist_p = false;
                    if (!read_opt_bool(plan, *p_ofs, "distinct"_hk, dist_v, dist_p)) {
                        return false;
                    }
                    q.return_(alias_sv, prop_sv, agg, dist_p ? dist_v : false);
                }
            }

            // 7. sorts (optional array)
            size_t sorts_ofs = 0;
            if (!read_opt_arr(plan, 0, "sorts"_hk, sorts_ofs, present)) {
                return false;
            }
            if (present) {
                const uint32_t nsorts = plan.arr_size(sorts_ofs);
                if (!claim_objs(nsorts)) return false;
                for (uint32_t i = 0; i < nsorts; ++i) {
                    auto s_ofs = plan.arr_try_get_obj(sorts_ofs, i);
                    if (!s_ofs) return false;
                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!read_opt_str(plan, *s_ofs, "alias"_hk, alias_sv, a_p) || !a_p || alias_sv.empty() ||
                        !read_opt_str(plan, *s_ofs, "prop"_hk, prop_sv, pr_p) || !pr_p || prop_sv.empty()) {
                        return false;
                    }
                    if (!claim_bytes(alias_sv.size()) || !claim_bytes(prop_sv.size())) {
                        return false;
                    }
                    bool asc = true;
                    bool asc_p = false;
                    if (!read_opt_bool(plan, *s_ofs, "asc"_hk, asc, asc_p)) {
                        return false;
                    }
                    q.order_by(alias_sv, prop_sv, asc_p ? asc : true);
                }
            }

            // 8. groups (optional array)
            size_t groups_ofs = 0;
            if (!read_opt_arr(plan, 0, "groups"_hk, groups_ofs, present)) {
                return false;
            }
            if (present) {
                const uint32_t ngroups = plan.arr_size(groups_ofs);
                if (!claim_objs(ngroups)) return false;
                for (uint32_t i = 0; i < ngroups; ++i) {
                    auto g_ofs = plan.arr_try_get_obj(groups_ofs, i);
                    if (!g_ofs) return false;
                    std::string_view alias_sv;
                    bool a_p = false;
                    std::string_view prop_sv;
                    bool pr_p = false;
                    if (!read_opt_str(plan, *g_ofs, "alias"_hk, alias_sv, a_p) || !a_p || alias_sv.empty() ||
                        !read_opt_str(plan, *g_ofs, "prop"_hk, prop_sv, pr_p) || !pr_p || prop_sv.empty()) {
                        return false;
                    }
                    if (!claim_bytes(alias_sv.size()) || !claim_bytes(prop_sv.size())) {
                        return false;
                    }
                    q.group_by(alias_sv, prop_sv);
                }
            }

            // 9. distinct (optional bool)
            bool distinct_v = false;
            if (!read_opt_bool(plan, 0, "distinct"_hk, distinct_v, present)) {
                return false;
            }
            if (present) {
                q.distinct(distinct_v);
            }

            // 10. limit (optional i64 >= 0)
            int64_t lim_v = 0;
            if (!read_opt_i64(plan, 0, "limit"_hk, lim_v, present)) {
                return false;
            }
            if (present) {
                if (lim_v < 0) return false;
                q.limit(static_cast<size_t>(lim_v));
            }

            // 11. offset (optional i64 >= 0)
            int64_t ofs_v = 0;
            if (!read_opt_i64(plan, 0, "offset"_hk, ofs_v, present)) {
                return false;
            }
            if (present) {
                if (ofs_v < 0) return false;
                q.offset(static_cast<size_t>(ofs_v));
            }

            // 12. flat_rows (optional bool, default true)
            bool flat_rows = true;
            if (!read_opt_bool(plan, 0, "flat_rows"_hk, flat_rows, present)) {
                return false;
            }

            if (flat_rows) {
                q.execute_to_flat_buffer(out);
            } else {
                q.set_flat_rows(false);
                auto rows = q.execute();
                out.clear();
                out.init_object();
                const size_t rows_ofs = out.set_arr(0, "rows"_hk);
                for (const auto& r : rows) {
                    const size_t row_obj = out.arr_append_obj(rows_ofs);
                    const size_t proj_arr = out.set_arr(row_obj, "proj"_hk);
                    for (const auto& val : r.projected_values) {
                        out.arr_append_str(proj_arr, val);
                    }
                }
            }
            return true;
        } catch (...) {
            out.clear();
            return false;
        }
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

    struct PropertyStartSpec {
        std::string scope;
        PropertyQuery query;
        size_t limit{100000};
    };

    static constexpr int kMaxFilterDepth = 32;

    static bool is_valid_agg_i64(int64_t v) noexcept {
        return (v >= 0 && v <= 4) || v == static_cast<int64_t>(AggOp::None);
    }

    static bool read_opt_str(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    static bool read_opt_i64(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    static bool read_opt_number(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    static bool read_opt_bool(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    static bool read_opt_obj(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    static bool read_opt_arr(morphe::BufferView bv, size_t ofs, const morphe::HashedKey& hk,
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

    template <typename ClaimObjFn, typename ClaimByteFn>
    static bool decode_filter_group(morphe::BufferView plan,
                                    size_t group_ofs,
                                    FilterGroup& out_group,
                                    int depth,
                                    ClaimObjFn& claim_objs,
                                    ClaimByteFn& claim_bytes) {
        using namespace morphe::literals;
        if (depth > kMaxFilterDepth) return false;

        std::string_view grp_sv;
        bool grp_p = false;
        if (!read_opt_str(plan, group_ofs, "group"_hk, grp_sv, grp_p) || !grp_p) {
            return false;
        }
        LogicalOp logic = LogicalOp::And;
        if (grp_sv == "and" || grp_sv == "AND") {
            logic = LogicalOp::And;
        } else if (grp_sv == "or" || grp_sv == "OR") {
            logic = LogicalOp::Or;
        } else {
            return false;
        }

        size_t items_ofs = 0;
        bool items_p = false;
        if (!read_opt_arr(plan, group_ofs, "items"_hk, items_ofs, items_p) || !items_p) {
            return false;
        }
        const uint32_t count = plan.arr_size(items_ofs);
        if (!claim_objs(count)) return false;

        out_group.nodes.reserve(out_group.nodes.size() + count);
        for (uint32_t i = 0; i < count; ++i) {
            auto item_ofs = plan.arr_try_get_obj(items_ofs, i);
            if (!item_ofs) return false;

            const bool has_group = (plan.get_type_noexcept(*item_ofs, "group"_hk) != morphe::Type::Invalid);
            const bool has_items = (plan.get_type_noexcept(*item_ofs, "items"_hk) != morphe::Type::Invalid);
            if (has_group || has_items) {
                auto sub = std::make_shared<FilterGroup>();
                if (!decode_filter_group(plan, *item_ofs, *sub, depth + 1, claim_objs, claim_bytes)) {
                    return false;
                }
                out_group.nodes.push_back(FilterNode{std::move(sub), logic});
            } else {
                std::string_view alias_sv;
                bool a_p = false;
                std::string_view key_sv;
                bool k_p = false;
                int64_t op_v = 0;
                bool op_p = false;
                std::string_view val_sv;
                bool v_p = false;
                if (!read_opt_str(plan, *item_ofs, "alias"_hk, alias_sv, a_p) || !a_p || alias_sv.empty() ||
                    !read_opt_str(plan, *item_ofs, "key"_hk, key_sv, k_p) || !k_p || key_sv.empty() ||
                    !read_opt_i64(plan, *item_ofs, "op"_hk, op_v, op_p) || !op_p || op_v < 0 || op_v > 7 ||
                    !read_opt_str(plan, *item_ofs, "val"_hk, val_sv, v_p) || !v_p) {
                    return false;
                }
                if (!claim_bytes(alias_sv.size()) || !claim_bytes(key_sv.size()) || !claim_bytes(val_sv.size())) {
                    return false;
                }
                out_group.nodes.push_back(FilterNode{
                    make_filter(alias_sv, key_sv, static_cast<Op>(op_v), val_sv), logic});
            }
        }
        return true;
    }

    static bool is_hex_digit(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static bool try_parse_hex16(std::string_view sv, uint64_t& out_id) noexcept {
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

    static bool try_parse_braced_or_hex16(std::string_view sv, uint64_t& out_id) noexcept {
        if (sv.size() == 16) return try_parse_hex16(sv, out_id);
        if (sv.size() == 18 && sv.front() == '{' && sv.back() == '}') {
            return try_parse_hex16(sv.substr(1, 16), out_id);
        }
        return false;
    }

    static bool try_parse_dec_u64(std::string_view sv, uint64_t& out_id) noexcept {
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

    static bool try_parse_entity_id(std::string_view sv, uint64_t& out_id) noexcept {
        if (try_parse_braced_or_hex16(sv, out_id)) return true;
        return try_parse_dec_u64(sv, out_id);
    }

    static bool try_extract_index_id(std::string_view key, const morphe::Buffer& val_buf,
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

    std::vector<uint64_t> resolve_frontier() const {
        if (!starting_nodes_.empty()) {
            auto out = starting_nodes_;
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        }
        if (start_index_prefix_.has_value() && !start_index_prefix_->empty()) {
            auto kvs = engine_->scan_kv_prefix(
                *start_index_prefix_, "", engine_->get_settings().prefix_scan_limit, principal_id_);
            std::vector<uint64_t> out;
            out.reserve(kvs.size());
            for (const auto& [k, v] : kvs) {
                uint64_t id = 0;
                if (try_extract_index_id(k, v, id)) {
                    out.push_back(id);
                }
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        }
        if (start_prop_query_.has_value()) {
            const size_t max_scan_limit = std::min<size_t>(
                engine_->get_settings().prefix_scan_limit,
                std::numeric_limits<size_t>::max() / 4);
            const size_t eff_limit = std::min(start_prop_query_->limit, max_scan_limit);
            auto entities = engine_->property_index().query(
                start_prop_query_->scope, start_prop_query_->query, eff_limit);
            std::vector<uint64_t> out;
            out.reserve(entities.size());
            for (const auto& ent : entities) {
                uint64_t id = 0;
                if (try_parse_entity_id(ent, id)) {
                    out.push_back(id);
                }
            }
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
    std::optional<std::string> start_index_prefix_;
    std::optional<PropertyStartSpec> start_prop_query_;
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

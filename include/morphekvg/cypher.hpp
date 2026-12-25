#pragma once

#include "morphekvg/engine.hpp"
#include "morphekvg/query.hpp"

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace morphekvg {

/**
 * @brief Zero-regex Embedded OpenCypher Parser backed by Z3-verified `morphekvg_cypher.telos`.
 *
 * Parses `MATCH (src {k: 'v'})-[e:LABEL]->(dst {k: 'v'}) [WHERE e.weight >= 0.5] RETURN dst.prop[, ...]`
 * directly into a `morphekvg::Query` plan without `std::regex` overhead.
 */
class CypherParser {
public:
    explicit CypherParser(Engine* engine) noexcept : engine_(engine) {}

    [[nodiscard]] std::vector<ResultRow> execute(std::string_view query_text) const {
        if (!engine_) return {};
        const auto s = as_slice(query_text);
        const int64_t n = static_cast<int64_t>(query_text.size());

        int64_t pos = telos_abi::morphekvg_cypher_skip_ws(s, 0);
        if (!consume_kw(query_text, pos, "MATCH")) {
            throw std::runtime_error("Cypher Syntax Error: Expected MATCH clause.");
        }

        std::string_view src_alias, src_props;
        parse_node_pattern(query_text, s, pos, src_alias, src_props);

        // Parse -[edge_alias:LABEL]->
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        if (pos + 2 > n || query_text[pos] != '-' || query_text[pos + 1] != '[') {
            throw std::runtime_error("Cypher Syntax Error: Expected '-[edge:LABEL]->'.");
        }
        pos += 2;
        const int64_t rbr = telos_abi::morphekvg_cypher_find_byte(s, pos, ']');
        if (rbr < 0 || rbr + 2 >= n || query_text[rbr + 1] != '-' || query_text[rbr + 2] != '>') {
            throw std::runtime_error("Cypher Syntax Error: Unterminated edge pattern.");
        }
        const std::string_view edge_inner = query_text.substr(static_cast<size_t>(pos), static_cast<size_t>(rbr - pos));
        const size_t colon = edge_inner.find(':');
        if (colon == std::string_view::npos) {
            throw std::runtime_error("Cypher Syntax Error: Missing ':' in edge pattern.");
        }
        const std::string_view edge_alias = trim(edge_inner.substr(0, colon));
        const std::string_view edge_label = trim(edge_inner.substr(colon + 1));
        pos = rbr + 3;

        std::string_view tgt_alias, tgt_props;
        parse_node_pattern(query_text, s, pos, tgt_alias, tgt_props);

        Query q(engine_);
        q.match(src_alias);
        apply_inline_props(q, src_alias, src_props);

        // Optional WHERE clause
        double min_weight = engine_->get_settings().default_min_weight;
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        if (consume_kw(query_text, pos, "WHERE")) {
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            const std::string_view w_alias = read_ident(query_text, pos);
            if (pos >= n || query_text[pos] != '.') {
                throw std::runtime_error("Cypher Syntax Error: Expected alias.prop in WHERE.");
            }
            ++pos;
            const std::string_view w_prop = read_ident(query_text, pos);
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            const int64_t op_start = pos;
            while (pos < n && (query_text[pos] == '=' || query_text[pos] == '!' ||
                               query_text[pos] == '<' || query_text[pos] == '>')) {
                ++pos;
            }
            const std::string_view op_sv = query_text.substr(static_cast<size_t>(op_start),
                                                             static_cast<size_t>(pos - op_start));
            const uint32_t op_code = telos_abi::morphekvg_cypher_parse_cmp_op(as_slice(op_sv));
            if (op_code > 5u) {
                throw std::runtime_error("Cypher Syntax Error: Unsupported WHERE operator.");
            }
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            std::string_view w_val;
            if (pos < n && query_text[pos] == '\'') {
                ++pos;
                const int64_t end_q = telos_abi::morphekvg_cypher_find_byte(s, pos, '\'');
                if (end_q < 0) throw std::runtime_error("Cypher Syntax Error: Unterminated string literal.");
                w_val = query_text.substr(static_cast<size_t>(pos), static_cast<size_t>(end_q - pos));
                pos = end_q + 1;
            } else {
                const int64_t v_start = pos;
                while (pos < n && !telos_abi::morphekvg_cypher_is_ws(static_cast<uint8_t>(query_text[pos]))) ++pos;
                w_val = query_text.substr(static_cast<size_t>(v_start), static_cast<size_t>(pos - v_start));
            }
            if (w_alias == edge_alias && w_prop == "weight") {
                double parsed = min_weight;
                auto [ptr, ec] = std::from_chars(w_val.data(), w_val.data() + w_val.size(), parsed);
                if (ec == std::errc{} && ptr == w_val.data() + w_val.size()) min_weight = parsed;
            } else {
                q.where(w_alias, w_prop, static_cast<Query::Op>(op_code), w_val);
            }
        }

        q.out(edge_label, min_weight).as(tgt_alias);
        apply_inline_props(q, tgt_alias, tgt_props);

        // RETURN clause
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        if (!consume_kw(query_text, pos, "RETURN")) {
            throw std::runtime_error("Cypher Syntax Error: Missing RETURN clause.");
        }
        size_t ret_count = 0;
        while (pos < n) {
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos >= n || query_text[pos] == ';') break;
            const std::string_view r_alias = read_ident(query_text, pos);
            if (r_alias.empty() || pos >= n || query_text[pos] != '.') {
                throw std::runtime_error("Cypher Syntax Error: Invalid RETURN item.");
            }
            ++pos;
            const std::string_view r_prop = read_ident(query_text, pos);
            if (r_prop.empty()) throw std::runtime_error("Cypher Syntax Error: Missing RETURN property.");
            q.return_(r_alias, r_prop);
            ++ret_count;
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos < n && query_text[pos] == ',') ++pos;
        }
        if (ret_count == 0) {
            throw std::runtime_error("Cypher Syntax Error: Empty RETURN clause.");
        }

        return q.execute();
    }

private:
    static std::string_view trim(std::string_view sv) noexcept {
        while (!sv.empty() && telos_abi::morphekvg_cypher_is_ws(static_cast<uint8_t>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && telos_abi::morphekvg_cypher_is_ws(static_cast<uint8_t>(sv.back()))) sv.remove_suffix(1);
        return sv;
    }

    static bool consume_kw(std::string_view src, int64_t& pos, std::string_view kw) noexcept {
        if (pos < 0 || static_cast<size_t>(pos) + kw.size() > src.size()) return false;
        const std::string_view slice = src.substr(static_cast<size_t>(pos), kw.size());
        if (!telos_abi::morphekvg_query_icase_eq(as_slice(slice), as_slice(kw))) return false;
        const size_t after = static_cast<size_t>(pos) + kw.size();
        if (after < src.size() && telos_abi::morphekvg_cypher_is_ident_char(static_cast<uint8_t>(src[after]))) {
            return false;
        }
        pos = static_cast<int64_t>(after);
        return true;
    }

    static std::string_view read_ident(std::string_view src, int64_t& pos) noexcept {
        const int64_t start = pos;
        const int64_t n = static_cast<int64_t>(src.size());
        while (pos < n && telos_abi::morphekvg_cypher_is_ident_char(static_cast<uint8_t>(src[pos]))) ++pos;
        return src.substr(static_cast<size_t>(start), static_cast<size_t>(pos - start));
    }

    static void parse_node_pattern(std::string_view src, telos_abi::telos_slice_u8 s, int64_t& pos,
                                   std::string_view& alias_out, std::string_view& props_out) {
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        if (pos >= static_cast<int64_t>(src.size()) || src[pos] != '(') {
            throw std::runtime_error("Cypher Syntax Error: Expected '(' in node pattern.");
        }
        ++pos;
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        alias_out = read_ident(src, pos);
        if (alias_out.empty()) throw std::runtime_error("Cypher Syntax Error: Missing node alias.");
        pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        props_out = {};
        if (pos < static_cast<int64_t>(src.size()) && src[pos] == '{') {
            ++pos;
            const int64_t rb = telos_abi::morphekvg_cypher_find_byte(s, pos, '}');
            if (rb < 0) throw std::runtime_error("Cypher Syntax Error: Unterminated '{...}' properties.");
            props_out = src.substr(static_cast<size_t>(pos), static_cast<size_t>(rb - pos));
            pos = rb + 1;
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
        }
        if (pos >= static_cast<int64_t>(src.size()) || src[pos] != ')') {
            throw std::runtime_error("Cypher Syntax Error: Expected ')' closing node pattern.");
        }
        ++pos;
    }

    static void apply_inline_props(Query& q, std::string_view alias, std::string_view props) {
        if (props.empty()) return;
        const auto s = as_slice(props);
        int64_t pos = 0;
        const int64_t n = static_cast<int64_t>(props.size());
        while (pos < n) {
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos >= n) break;
            const std::string_view k = read_ident(props, pos);
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos >= n || props[pos] != ':') break;
            ++pos;
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos < n && props[pos] == '\'') {
                ++pos;
                const int64_t eq = telos_abi::morphekvg_cypher_find_byte(s, pos, '\'');
                if (eq < 0) break;
                const std::string_view v = props.substr(static_cast<size_t>(pos), static_cast<size_t>(eq - pos));
                q.where_eq(alias, k, v);
                pos = eq + 1;
            }
            pos = telos_abi::morphekvg_cypher_skip_ws(s, pos);
            if (pos < n && props[pos] == ',') ++pos;
        }
    }

    Engine* engine_;
};

} // namespace morphekvg

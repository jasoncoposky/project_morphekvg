#pragma once

#include "morphekvg/morphekvg.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace morphekvg {

enum class MutationOp : uint8_t {
    PutRaw = 0,
    PutNode = 1,
    AddEdge = 2,
    DelRaw = 3,
    DelNode = 4,
    DelEdge = 5,
    IncNodeInt = 6,
    CasRaw = 7
};

struct MutationItem {
    MutationOp op = MutationOp::PutRaw;
    std::string_view key;
    std::string_view value;
    uint64_t src = 0;
    uint64_t dst = 0;
    std::string_view label;
    double weight = 1.0;
    int64_t int_delta = 0;
    uint64_t expected_hash = 0;
    int64_t ttl_ms = 0;
};

class MutationBatch {
public:
    MutationBatch() { clear(); }

    void clear() {
        using namespace morphe::literals;
        buf_.clear();
        buf_.init_object();
        arr_ofs_ = buf_.set_arr(0, "m"_hk);
        count_ = 0;
    }

    void put_raw(std::string_view key, std::string_view value) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::PutRaw));
        buf_.set_str(ofs, "k"_hk, key);
        buf_.set_str(ofs, "v"_hk, value);
        ++count_;
    }

    void cas_raw(std::string_view key, std::string_view value, uint64_t expected_hash, int64_t ttl_ms = 0) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::CasRaw));
        buf_.set_str(ofs, "k"_hk, key);
        buf_.set_str(ofs, "v"_hk, value);
        buf_.set_i64(ofs, "eh"_hk, static_cast<int64_t>(expected_hash));
        if (ttl_ms > 0) buf_.set_i64(ofs, "ttl"_hk, ttl_ms);
        ++count_;
    }

    void cas_raw(std::string_view key, const morphe::Buffer& value, uint64_t expected_hash, int64_t ttl_ms = 0) {
        cas_raw(key, std::string_view(reinterpret_cast<const char*>(value.data()), value.size()),
                expected_hash, ttl_ms);
    }

    void put_node(uint64_t node_id, std::string_view payload) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::PutNode));
        buf_.set_i64(ofs, "s"_hk, static_cast<int64_t>(node_id));
        buf_.set_str(ofs, "v"_hk, payload);
        ++count_;
    }

    void put_node(uint64_t node_id, const morphe::Buffer& payload) {
        put_node(node_id, std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()));
    }

    void add_edge(uint64_t src, std::string_view label, double weight, uint64_t dst,
                  std::string_view payload = "") {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::AddEdge));
        buf_.set_i64(ofs, "s"_hk, static_cast<int64_t>(src));
        buf_.set_i64(ofs, "d"_hk, static_cast<int64_t>(dst));
        buf_.set_str(ofs, "l"_hk, label);
        buf_.set_f64(ofs, "w"_hk, weight);
        if (!payload.empty()) buf_.set_str(ofs, "v"_hk, payload);
        ++count_;
    }

    void add_index(std::string_view key, std::string_view value_hex) {
        put_raw(key, value_hex);
    }

    void inc_node_int(uint64_t node_id, std::string_view key, int64_t delta) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::IncNodeInt));
        buf_.set_i64(ofs, "s"_hk, static_cast<int64_t>(node_id));
        buf_.set_str(ofs, "k"_hk, key);
        buf_.set_i64(ofs, "i"_hk, delta);
        ++count_;
    }

    void del_raw(std::string_view key) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::DelRaw));
        buf_.set_str(ofs, "k"_hk, key);
        ++count_;
    }

    void del_node(uint64_t node_id) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::DelNode));
        buf_.set_i64(ofs, "s"_hk, static_cast<int64_t>(node_id));
        ++count_;
    }

    void del_edge(uint64_t src, std::string_view label, double weight, uint64_t dst) {
        using namespace morphe::literals;
        const size_t ofs = buf_.arr_append_obj(arr_ofs_);
        buf_.set_i64(ofs, "op"_hk, static_cast<int64_t>(MutationOp::DelEdge));
        buf_.set_i64(ofs, "s"_hk, static_cast<int64_t>(src));
        buf_.set_i64(ofs, "d"_hk, static_cast<int64_t>(dst));
        buf_.set_str(ofs, "l"_hk, label);
        buf_.set_f64(ofs, "w"_hk, weight);
        ++count_;
    }

    [[nodiscard]] static size_t item_count(const morphe::Buffer& buf) {
        using namespace morphe::literals;
        if (buf.size() < morphe::config::node_size) return 0;
        if (auto arr_ofs = buf.try_get_arr(0, "m"_hk)) {
            if (*arr_ofs + morphe::config::node_size <= buf.size()) {
                morphe::NodeView nv(reinterpret_cast<const morphe::PackedNodeLayout*>(buf.data() + *arr_ofs));
                return nv.size();
            }
        }
        if (auto c = buf.try_get_i64(0, "c"_hk)) return static_cast<size_t>(*c);
        return 0;
    }

    [[nodiscard]] static MutationItem read_item_at_offset(const morphe::Buffer& buf, size_t ofs) noexcept {
        using namespace morphe::literals;
        MutationItem item;
        const morphe::BufferView bv = buf.view();
        if (auto op = bv.try_get_i64(ofs, "op"_hk)) {
            if (telos_abi::morphekvg_batch_is_valid_op(static_cast<uint32_t>(*op))) {
                item.op = static_cast<MutationOp>(*op);
            }
        }
        auto read_src = [&]() noexcept {
            if (auto s = bv.try_get_i64(ofs, "s"_hk)) item.src = static_cast<uint64_t>(*s);
            else if (auto sl = bv.try_get_i64(ofs, "src"_hk)) item.src = static_cast<uint64_t>(*sl);
        };
        auto read_dst = [&]() noexcept {
            if (auto d = bv.try_get_i64(ofs, "d"_hk)) item.dst = static_cast<uint64_t>(*d);
            else if (auto dl = bv.try_get_i64(ofs, "dst"_hk)) item.dst = static_cast<uint64_t>(*dl);
        };
        auto read_label = [&]() noexcept {
            if (auto l = bv.try_get_str(ofs, "l"_hk)) item.label = *l;
            else if (auto ll = bv.try_get_str(ofs, "lbl"_hk)) item.label = *ll;
        };

        switch (item.op) {
            case MutationOp::PutRaw:
                if (auto k = bv.try_get_str(ofs, "k"_hk)) item.key = *k;
                if (auto v = bv.try_get_str(ofs, "v"_hk)) item.value = *v;
                break;
            case MutationOp::CasRaw:
                if (auto k = bv.try_get_str(ofs, "k"_hk)) item.key = *k;
                if (auto v = bv.try_get_str(ofs, "v"_hk)) item.value = *v;
                if (auto eh = bv.try_get_i64(ofs, "eh"_hk)) item.expected_hash = static_cast<uint64_t>(*eh);
                if (auto ttl = bv.try_get_i64(ofs, "ttl"_hk)) item.ttl_ms = *ttl;
                break;
            case MutationOp::PutNode:
                read_src();
                if (auto v = bv.try_get_str(ofs, "v"_hk)) item.value = *v;
                break;
            case MutationOp::AddEdge:
                read_src();
                read_dst();
                read_label();
                if (auto w = bv.try_get_f64(ofs, "w"_hk)) item.weight = *w;
                if (auto v = bv.try_get_str(ofs, "v"_hk)) item.value = *v;
                break;
            case MutationOp::IncNodeInt:
                read_src();
                if (auto k = bv.try_get_str(ofs, "k"_hk)) item.key = *k;
                if (auto inc = bv.try_get_i64(ofs, "i"_hk)) item.int_delta = *inc;
                break;
            case MutationOp::DelRaw:
                if (auto k = bv.try_get_str(ofs, "k"_hk)) item.key = *k;
                break;
            case MutationOp::DelNode:
                read_src();
                break;
            case MutationOp::DelEdge:
                read_src();
                read_dst();
                read_label();
                if (auto w = bv.try_get_f64(ofs, "w"_hk)) item.weight = *w;
                break;
        }
        return item;
    }

    [[nodiscard]] static MutationItem read_item(const morphe::Buffer& buf, size_t index) {
        using namespace morphe::literals;
        const size_t arr_ofs = buf.get_arr(0, "m"_hk);
        const size_t ofs = buf.arr_get_obj(arr_ofs, static_cast<uint32_t>(index));
        return read_item_at_offset(buf, ofs);
    }

    [[nodiscard]] MutationItem get(size_t index) const { return read_item(buf_, index); }
    [[nodiscard]] const morphe::Buffer& get_buffer() const noexcept { return buf_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }

private:
    morphe::Buffer buf_;
    size_t arr_ofs_{0};
    size_t count_{0};
};

} // namespace morphekvg

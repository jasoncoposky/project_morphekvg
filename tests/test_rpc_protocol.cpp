#include "morphekvg/rpc_protocol.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace morphekvg;

namespace {

constexpr std::array<RpcOpcode, 14> kAllOpcodes = {
    RpcOpcode::Health,
    RpcOpcode::GetNode,
    RpcOpcode::PutNode,
    RpcOpcode::DelNode,
    RpcOpcode::ExecBatch,
    RpcOpcode::OutNeighbors,
    RpcOpcode::InNeighbors,
    RpcOpcode::GetRawKey,
    RpcOpcode::PrefixScan,
    RpcOpcode::PropIndexScan,
    RpcOpcode::AtomicIncr,
    RpcOpcode::MultiRead,
    RpcOpcode::ResumeQuery,
    RpcOpcode::DendronQuery,
};

uint32_t read_u32_le_raw(const char* p) {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    return static_cast<uint32_t>(u[0]) |
           (static_cast<uint32_t>(u[1]) << 8) |
           (static_cast<uint32_t>(u[2]) << 16) |
           (static_cast<uint32_t>(u[3]) << 24);
}

uint16_t read_u16_le_raw(const char* p) {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    return static_cast<uint16_t>(static_cast<uint16_t>(u[0]) |
                                 (static_cast<uint16_t>(u[1]) << 8));
}

uint64_t read_u64_le_raw(const char* p) {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    return static_cast<uint64_t>(u[0]) |
           (static_cast<uint64_t>(u[1]) << 8) |
           (static_cast<uint64_t>(u[2]) << 16) |
           (static_cast<uint64_t>(u[3]) << 24) |
           (static_cast<uint64_t>(u[4]) << 32) |
           (static_cast<uint64_t>(u[5]) << 40) |
           (static_cast<uint64_t>(u[6]) << 48) |
           (static_cast<uint64_t>(u[7]) << 56);
}

void write_u32_le_raw(char* p, uint32_t v) {
    auto* u = reinterpret_cast<uint8_t*>(p);
    u[0] = static_cast<uint8_t>(v & 0xFFu);
    u[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    u[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    u[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u16_le_raw(char* p, uint16_t v) {
    auto* u = reinterpret_cast<uint8_t*>(p);
    u[0] = static_cast<uint8_t>(v & 0xFFu);
    u[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void forge_array_size(std::vector<uint8_t>& raw, size_t arr_ofs, uint32_t forged_size) {
    ASSERT_LE(arr_ofs + sizeof(morphe::PackedNodeLayout), raw.size());
    auto* node = reinterpret_cast<morphe::PackedNodeLayout*>(raw.data() + arr_ofs);
    node->size_kc = ((forged_size << NODE_SIZE_SHIFT) & NODE_SIZE_MASK) |
                    (node->size_kc & NODE_KEY_COUNT_MASK);
}

} // namespace

TEST(MorpheKVGRpcProtocol, All14OpcodesRoundTripAndInvalidOpcodeRejection) {
    size_t valid_count = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool is_valid = is_valid_rpc_opcode(static_cast<uint8_t>(b));
        bool expected = false;
        for (auto op : kAllOpcodes) {
            if (static_cast<uint8_t>(op) == static_cast<uint8_t>(b)) {
                expected = true;
                break;
            }
        }
        EXPECT_EQ(is_valid, expected) << "opcode byte=" << b;
        if (is_valid) ++valid_count;
    }
    EXPECT_EQ(valid_count, 14u);

    const std::string bin_payload("abc\0def\xff\x01", 9);
    for (size_t i = 0; i < kAllOpcodes.size(); ++i) {
        RpcHeader hdr{};
        hdr.opcode = kAllOpcodes[i];
        hdr.flags = static_cast<uint8_t>(i & 0xFFu);
        hdr.cluster_id = static_cast<uint32_t>(1000u + i);
        hdr.payload_len = 999999u; // encode_rpc_frame uses payload.size()
        hdr.request_id = 0xFEDCBA9876543210ULL ^ static_cast<uint64_t>(i * 17u);

        const std::string_view payload = (i % 2 == 0) ? std::string_view{} : std::string_view(bin_payload);
        const std::string frame = encode_rpc_frame(hdr, payload);
        ASSERT_EQ(frame.size(), kRpcHeaderSize + payload.size());

        // Verify exact little-endian wire layout for all 24 header bytes
        EXPECT_EQ(read_u32_le_raw(frame.data() + 0), kRpcMagic);
        EXPECT_EQ(read_u16_le_raw(frame.data() + 4), kRpcVersion);
        EXPECT_EQ(static_cast<uint8_t>(frame[6]), static_cast<uint8_t>(hdr.opcode));
        EXPECT_EQ(static_cast<uint8_t>(frame[7]), hdr.flags);
        EXPECT_EQ(read_u32_le_raw(frame.data() + 8), hdr.cluster_id);
        EXPECT_EQ(read_u32_le_raw(frame.data() + 12), static_cast<uint32_t>(payload.size()));
        EXPECT_EQ(read_u64_le_raw(frame.data() + 16), hdr.request_id);

        RpcHeader dec{};
        std::string_view dec_payload;
        ASSERT_TRUE(decode_rpc_frame(frame, dec, dec_payload));
        EXPECT_EQ(dec.opcode, hdr.opcode);
        EXPECT_EQ(dec.flags, hdr.flags);
        EXPECT_EQ(dec.cluster_id, hdr.cluster_id);
        EXPECT_EQ(dec.payload_len, payload.size());
        EXPECT_EQ(dec.request_id, hdr.request_id);
        EXPECT_EQ(dec_payload, payload);
    }

    // Invalid opcode rejected by encode and decode
    RpcHeader bad_hdr{};
    bad_hdr.opcode = static_cast<RpcOpcode>('Z');
    bad_hdr.cluster_id = 1;
    bad_hdr.request_id = 1;
    EXPECT_TRUE(encode_rpc_frame(bad_hdr, "hello").empty());

    std::string valid = encode_rpc_frame(RpcHeader{RpcOpcode::Health, 0, 1, 0, 1}, "");
    ASSERT_EQ(valid.size(), kRpcHeaderSize);
    valid[6] = 'Z';
    RpcHeader out{};
    std::string_view out_payload;
    EXPECT_FALSE(decode_rpc_frame(valid, out, out_payload));
}

TEST(MorpheKVGRpcProtocol, RejectBadMagicVersionTruncatedAndOversized) {
    const std::string base = encode_rpc_frame(
        RpcHeader{RpcOpcode::GetNode, 0, 7, 0, 12345}, "payload-bytes");
    ASSERT_EQ(base.size(), kRpcHeaderSize + 13u);

    RpcHeader out{};
    std::string_view out_payload;

    // 1. Bad magic
    {
        std::string f = base;
        write_u32_le_raw(f.data(), 0xDEADBEEFu);
        EXPECT_FALSE(decode_rpc_frame(f, out, out_payload));
    }

    // 2. Bad version (0 and 2)
    {
        std::string f = base;
        write_u16_le_raw(f.data() + 4, 0u);
        EXPECT_FALSE(decode_rpc_frame(f, out, out_payload));
        write_u16_le_raw(f.data() + 4, 2u);
        EXPECT_FALSE(decode_rpc_frame(f, out, out_payload));
    }

    // 3. Truncated header (0..23 bytes)
    for (size_t n = 0; n < kRpcHeaderSize; ++n) {
        EXPECT_FALSE(decode_rpc_frame(std::string_view(base.data(), n), out, out_payload));
    }

    // 4. Truncated payload (frame shorter than 24 + payload_len)
    EXPECT_FALSE(decode_rpc_frame(std::string_view(base.data(), base.size() - 1), out, out_payload));
    EXPECT_FALSE(decode_rpc_frame(std::string_view(base.data(), kRpcHeaderSize), out, out_payload));

    // 5. Trailing garbage (frame longer than 24 + payload_len)
    {
        std::string f = base;
        f.push_back('x');
        EXPECT_FALSE(decode_rpc_frame(f, out, out_payload));
    }

    // 6. Oversized payload_len > 64 MiB
    {
        EXPECT_TRUE(telos_abi::morphekvg_rpc_validate_bounds(
            kRpcMaxPayloadBytes, kRpcMaxPayloadBytes,
            static_cast<int64_t>(kRpcHeaderSize) + static_cast<int64_t>(kRpcMaxPayloadBytes)));
        EXPECT_FALSE(telos_abi::morphekvg_rpc_validate_bounds(
            kRpcMaxPayloadBytes + 1u, kRpcMaxPayloadBytes,
            static_cast<int64_t>(kRpcHeaderSize) + static_cast<int64_t>(kRpcMaxPayloadBytes) + 1));

        std::array<uint8_t, kRpcHeaderSize> hdr_buf{};
        EXPECT_EQ(telos_abi::morphekvg_rpc_encode_header(
                      static_cast<uint8_t>(RpcOpcode::PutNode), 0, 1,
                      kRpcMaxPayloadBytes + 1u, 99,
                      as_mut_slice(hdr_buf.data(), hdr_buf.size())),
                  -1);

        // Forge oversized payload_len in header
        std::string f = base;
        write_u32_le_raw(f.data() + 12, kRpcMaxPayloadBytes + 1u);
        EXPECT_FALSE(decode_rpc_frame(f, out, out_payload));

        // C++ encode_rpc_frame rejects > 64 MiB payload without truncation
        std::string huge(static_cast<size_t>(kRpcMaxPayloadBytes) + 1u, 'a');
        EXPECT_TRUE(encode_rpc_frame(RpcHeader{RpcOpcode::PutNode, 0, 1, 0, 1}, huge).empty());
    }
}

TEST(MorpheKVGRpcProtocol, ResponseStatusPacking) {
    constexpr std::array<RpcStatus, 6> kStatuses = {
        RpcStatus::Ok,
        RpcStatus::NotFound,
        RpcStatus::InvalidFrame,
        RpcStatus::BudgetExceeded,
        RpcStatus::InternalError,
        RpcStatus::Unauthorized,
    };

    for (size_t i = 0; i < kStatuses.size(); ++i) {
        const uint64_t req_id = 0x100000000ULL + i * 31u;
        const std::string body = "resp-" + std::to_string(i);
        const std::string frame = encode_rpc_response(
            RpcOpcode::GetNode, kStatuses[i], 42u, req_id, body);
        ASSERT_EQ(frame.size(), kRpcHeaderSize + body.size());

        RpcStatus dec_status = RpcStatus::InternalError;
        uint64_t dec_req_id = 0;
        std::string_view dec_payload;
        ASSERT_TRUE(decode_rpc_response(frame, dec_status, dec_req_id, dec_payload));
        EXPECT_EQ(dec_status, kStatuses[i]);
        EXPECT_EQ(dec_req_id, req_id);
        EXPECT_EQ(dec_payload, body);
    }

    // Invalid status value in flags byte is rejected by decode_rpc_response
    std::string bad_resp = encode_rpc_frame(
        RpcHeader{RpcOpcode::Health, 6u, 1u, 0u, 77u}, "");
    ASSERT_FALSE(bad_resp.empty());
    RpcStatus st = RpcStatus::Ok;
    uint64_t rid = 0;
    std::string_view pl;
    EXPECT_FALSE(decode_rpc_response(bad_resp, st, rid, pl));
}

TEST(MorpheKVGRpcProtocol, MultiReadRequestAndResponseRoundTripAll5Kinds) {
    const std::vector<GraphReadOp> ops = {
        GraphReadOp{GraphReadKind::NodePayload, 0xABCD000000000001ULL, "", -999999.0, 1},
        GraphReadOp{GraphReadKind::OutNeighbors, 42ULL, "KNOWS", 0.75, 250},
        GraphReadOp{GraphReadKind::InNeighbors, 99ULL, "CONTAINS", -12.5, 500},
        GraphReadOp{GraphReadKind::RawKey, 0ULL, std::string("raw:\0key", 8), 0.0, 1},
        GraphReadOp{GraphReadKind::PrefixScan, 0ULL, "meta:scope:", 1.0, std::numeric_limits<size_t>::max()},
    };

    morphe::Buffer req_buf;
    serialize_multi_read_request(ops, req_buf);

    std::vector<GraphReadOp> dec_ops;
    ASSERT_TRUE(deserialize_multi_read_request(req_buf.view(), dec_ops));
    ASSERT_EQ(dec_ops.size(), ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        EXPECT_EQ(dec_ops[i].kind, ops[i].kind);
        EXPECT_EQ(dec_ops[i].node_id, ops[i].node_id);
        EXPECT_EQ(dec_ops[i].key_or_label, ops[i].key_or_label);
        EXPECT_DOUBLE_EQ(dec_ops[i].min_weight, ops[i].min_weight);
        const size_t expected_limit = std::min<size_t>(
            ops[i].limit, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
        EXPECT_EQ(dec_ops[i].limit, expected_limit);
    }

    // Empty request list round-trip
    morphe::Buffer empty_req;
    serialize_multi_read_request(std::span<const GraphReadOp>{}, empty_req);
    ASSERT_TRUE(deserialize_multi_read_request(empty_req.view(), dec_ops));
    EXPECT_TRUE(dec_ops.empty());

    // Multi-read responses matching all 5 kinds (including binary NUL bytes & high-bit node IDs)
    std::vector<GraphReadResult> results(5);
    results[0].found = true;
    results[0].bytes = std::string("\x01\x00\x02\xffpayload", 11);

    results[1].found = true;
    results[1].neighbors = {1ULL, 0x8000000000000002ULL, 0xFFFFFFFFFFFFFFFFULL};

    results[2].found = false; // missing / empty neighbors

    results[3].found = true;
    results[3].bytes = "raw-value";

    results[4].found = true;
    results[4].kv_entries = {
        {"meta:scope:a", std::string("val\0a", 5)},
        {"meta:scope:b", ""},
    };

    morphe::Buffer resp_buf;
    serialize_multi_read_response(results, resp_buf);

    std::vector<GraphReadResult> dec_results;
    ASSERT_TRUE(deserialize_multi_read_response(resp_buf.view(), dec_results));
    ASSERT_EQ(dec_results.size(), results.size());
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(dec_results[i].found, results[i].found);
        EXPECT_EQ(dec_results[i].bytes, results[i].bytes);
        EXPECT_EQ(dec_results[i].neighbors, results[i].neighbors);
        EXPECT_EQ(dec_results[i].kv_entries, results[i].kv_entries);
    }

    // Corrupted / empty bufferView returns false
    EXPECT_FALSE(deserialize_multi_read_request(morphe::BufferView{}, dec_ops));
    EXPECT_FALSE(deserialize_multi_read_response(morphe::BufferView{}, dec_results));
}

TEST(MorpheKVGRpcProtocol, PropertyIndexScanRoundTripAllOps) {
    struct Case {
        std::string scope;
        PropertyQuery q;
        size_t limit;
    };

    const std::vector<Case> cases = {
        {"scope_eq", PropertyQuery{"color", PropertyOp::Eq, "blue"}, 100},
        {"scope_pfx", PropertyQuery{"path", PropertyOp::Prefix, "/data/"}, 250},
        {"scope_cnt", PropertyQuery{"desc", PropertyOp::Contains, "sensor"}, 50},
        {"scope_gt", PropertyQuery{"temp", PropertyOp::Gt, "", 10.5, std::numeric_limits<double>::infinity(), false, true}, 1000},
        {"scope_gte", PropertyQuery{"temp", PropertyOp::Gte, "", -40.0, std::numeric_limits<double>::infinity(), true, true}, 500},
        {"scope_lt", PropertyQuery{"size", PropertyOp::Lt, "", -std::numeric_limits<double>::infinity(), 4096.0, true, false}, 75},
        {"scope_lte", PropertyQuery{"size", PropertyOp::Lte, "", -std::numeric_limits<double>::infinity(), 0.0, true, true}, 75},
        {"scope_bet_tt", PropertyQuery{"score", PropertyOp::Between, "", 1.25, 9.75, true, true}, 300},
        {"scope_bet_tf", PropertyQuery{"score", PropertyOp::Between, "", 1.25, 9.75, true, false}, 301},
        {"scope_bet_ft", PropertyQuery{"score", PropertyOp::Between, "", 1.25, 9.75, false, true}, 302},
        {"scope_bet_ff", PropertyQuery{"score", PropertyOp::Between, "", -100.5, 100.5, false, false}, 303},
        {"scope_unit", PropertyQuery{"mass", PropertyOp::UnitEq, "kg"}, 42},
        {"scope_sizemax", PropertyQuery{"count", PropertyOp::Gte, "", 0.0, std::numeric_limits<double>::infinity(), true, true}, std::numeric_limits<size_t>::max()},
        {std::string("sc\0bin\xff", 7), PropertyQuery{std::string("at\0tr", 5), PropertyOp::Eq, std::string("va\0l\x01", 5)}, 12},
    };

    for (const auto& c : cases) {
        morphe::Buffer buf;
        serialize_prop_index_scan(c.scope, c.q, c.limit, buf);

        std::string dec_scope;
        PropertyQuery dec_q{};
        size_t dec_limit = 0;
        ASSERT_TRUE(deserialize_prop_index_scan(buf.view(), dec_scope, dec_q, dec_limit));
        EXPECT_EQ(dec_scope, c.scope);
        EXPECT_EQ(dec_q.attr, c.q.attr);
        EXPECT_EQ(dec_q.op, c.q.op);
        EXPECT_EQ(dec_q.val, c.q.val);
        if (std::isinf(c.q.num_min)) {
            EXPECT_TRUE(std::isinf(dec_q.num_min));
            EXPECT_EQ(std::signbit(dec_q.num_min), std::signbit(c.q.num_min));
        } else {
            EXPECT_DOUBLE_EQ(dec_q.num_min, c.q.num_min);
        }
        if (std::isinf(c.q.num_max)) {
            EXPECT_TRUE(std::isinf(dec_q.num_max));
            EXPECT_EQ(std::signbit(dec_q.num_max), std::signbit(c.q.num_max));
        } else {
            EXPECT_DOUBLE_EQ(dec_q.num_max, c.q.num_max);
        }
        EXPECT_EQ(dec_q.min_inclusive, c.q.min_inclusive);
        EXPECT_EQ(dec_q.max_inclusive, c.q.max_inclusive);
        const size_t expected_limit = std::min<size_t>(
            c.limit, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
        EXPECT_EQ(dec_limit, expected_limit);
    }

    // Reject empty / invalid buffer
    std::string bad_scope;
    PropertyQuery bad_q{};
    size_t bad_limit = 0;
    EXPECT_FALSE(deserialize_prop_index_scan(morphe::BufferView{}, bad_scope, bad_q, bad_limit));

    // Reject out-of-range PropertyOp
    morphe::Buffer invalid_op_buf;
    {
        using namespace morphe::literals;
        invalid_op_buf.init_object();
        invalid_op_buf.set_bytes(0, "sc"_hk, rpc_detail::as_bytes("s"));
        invalid_op_buf.set_bytes(0, "a"_hk, rpc_detail::as_bytes("a"));
        invalid_op_buf.set_i64(0, "op"_hk, 99);
        invalid_op_buf.set_i64(0, "l"_hk, 10);
    }
    EXPECT_FALSE(deserialize_prop_index_scan(invalid_op_buf.view(), bad_scope, bad_q, bad_limit));
}

TEST(MorpheKVGRpcProtocol, RejectForgedArrSizeAndMalformedDtos) {
    using namespace morphe::literals;

    // (a) Forged huge arr_size on "ops", "res", and "kv" must return false without OOM
    {
        const std::vector<GraphReadOp> ops = {
            GraphReadOp{GraphReadKind::NodePayload, 1ULL, "", 0.0, 1},
        };
        morphe::Buffer buf;
        serialize_multi_read_request(ops, buf);
        std::vector<uint8_t> raw(buf.data(), buf.data() + buf.size());
        auto arr_ofs = morphe::BufferView(raw.data(), raw.size()).try_get_arr(0, "ops"_hk);
        ASSERT_TRUE(arr_ofs.has_value());
        forge_array_size(raw, *arr_ofs, 0x03FFFFFFu);

        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(morphe::BufferView(raw.data(), raw.size()), dec_ops));
        EXPECT_TRUE(dec_ops.empty());
    }
    {
        std::vector<GraphReadResult> res(1);
        res[0].found = true;
        res[0].kv_entries = {{"k1", "v1"}};
        morphe::Buffer buf;
        serialize_multi_read_response(res, buf);

        // Forge huge "res" array size
        {
            std::vector<uint8_t> raw(buf.data(), buf.data() + buf.size());
            auto res_ofs = morphe::BufferView(raw.data(), raw.size()).try_get_arr(0, "res"_hk);
            ASSERT_TRUE(res_ofs.has_value());
            forge_array_size(raw, *res_ofs, 0x03FFFFFFu);

            std::vector<GraphReadResult> dec_res;
            EXPECT_FALSE(deserialize_multi_read_response(morphe::BufferView(raw.data(), raw.size()), dec_res));
            EXPECT_TRUE(dec_res.empty());
        }

        // Forge huge nested "kv" array size
        {
            std::vector<uint8_t> raw(buf.data(), buf.data() + buf.size());
            morphe::BufferView bv(raw.data(), raw.size());
            auto res_ofs = bv.try_get_arr(0, "res"_hk);
            ASSERT_TRUE(res_ofs.has_value());
            auto obj0 = bv.arr_try_get_obj(*res_ofs, 0);
            ASSERT_TRUE(obj0.has_value());
            auto kv_ofs = bv.try_get_arr(*obj0, "kv"_hk);
            ASSERT_TRUE(kv_ofs.has_value());
            forge_array_size(raw, *kv_ofs, 0x03FFFFFFu);

            std::vector<GraphReadResult> dec_res;
            EXPECT_FALSE(deserialize_multi_read_response(morphe::BufferView(raw.data(), raw.size()), dec_res));
            EXPECT_TRUE(dec_res.empty());
        }
    }

    // (b) "n" bytes with length % 8 != 0 rejected
    for (size_t bad_len : {size_t{1}, size_t{5}, size_t{9}}) {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "res"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_bool(obj, "f"_hk, true);
        std::string bad_bytes(bad_len, '\x42');
        buf.set_bytes(obj, "n"_hk, rpc_detail::as_bytes(bad_bytes));

        std::vector<GraphReadResult> dec_res;
        EXPECT_FALSE(deserialize_multi_read_response(buf.view(), dec_res)) << "bad_len=" << bad_len;
    }

    // (c) Out-of-range GraphReadKind (-1, 5) rejected
    for (int64_t bad_kind : {int64_t{-1}, int64_t{5}, int64_t{99}}) {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, bad_kind);

        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops)) << "bad_kind=" << bad_kind;
    }

    // (d) Negative limit (-1) rejected in multi-read request and property-index scan
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, 0);
        buf.set_i64(obj, "l"_hk, -1);

        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        buf.set_bytes(0, "sc"_hk, rpc_detail::as_bytes("s"));
        buf.set_bytes(0, "a"_hk, rpc_detail::as_bytes("a"));
        buf.set_i64(0, "op"_hk, 0);
        buf.set_i64(0, "l"_hk, -1);

        std::string sc;
        PropertyQuery q{};
        size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }

    // (e) Wrong field type on optional fields rejected across all 3 deserializers
    // Multi-read request: "l" as string, "w" as string, "n" as string, "s" as i64
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, 0);
        buf.set_str(obj, "l"_hk, "not-an-int");
        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, 1);
        buf.set_str(obj, "w"_hk, "not-a-double");
        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, 0);
        buf.set_str(obj, "n"_hk, "not-a-node-id");
        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "ops"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_i64(obj, "k"_hk, 3);
        buf.set_i64(obj, "s"_hk, 123);
        std::vector<GraphReadOp> dec_ops;
        EXPECT_FALSE(deserialize_multi_read_request(buf.view(), dec_ops));
    }

    // Multi-read response: "b" as i64, "n" as string, "kv" as i64
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "res"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_bool(obj, "f"_hk, true);
        buf.set_i64(obj, "b"_hk, 42);
        std::vector<GraphReadResult> dec_res;
        EXPECT_FALSE(deserialize_multi_read_response(buf.view(), dec_res));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "res"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_bool(obj, "f"_hk, true);
        buf.set_str(obj, "n"_hk, "12345678");
        std::vector<GraphReadResult> dec_res;
        EXPECT_FALSE(deserialize_multi_read_response(buf.view(), dec_res));
    }
    {
        morphe::Buffer buf;
        buf.init_object();
        const size_t arr = buf.set_arr(0, "res"_hk);
        const size_t obj = buf.arr_append_obj(arr);
        buf.set_bool(obj, "f"_hk, true);
        buf.set_i64(obj, "kv"_hk, 7);
        std::vector<GraphReadResult> dec_res;
        EXPECT_FALSE(deserialize_multi_read_response(buf.view(), dec_res));
    }

    // Property-index scan: "v" as i64, "mn" as string, "mx" as bool, "mni" as i64, "mxi" as string
    auto make_base_pidx = []() {
        morphe::Buffer b;
        b.init_object();
        b.set_bytes(0, "sc"_hk, rpc_detail::as_bytes("s"));
        b.set_bytes(0, "a"_hk, rpc_detail::as_bytes("a"));
        b.set_i64(0, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
        b.set_i64(0, "l"_hk, 10);
        return b;
    };
    {
        morphe::Buffer buf = make_base_pidx();
        buf.set_i64(0, "v"_hk, 123);
        std::string sc; PropertyQuery q{}; size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }
    {
        morphe::Buffer buf = make_base_pidx();
        buf.set_str(0, "mn"_hk, "bad");
        std::string sc; PropertyQuery q{}; size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }
    {
        morphe::Buffer buf = make_base_pidx();
        buf.set_bool(0, "mx"_hk, true);
        std::string sc; PropertyQuery q{}; size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }
    {
        morphe::Buffer buf = make_base_pidx();
        buf.set_i64(0, "mni"_hk, 1);
        std::string sc; PropertyQuery q{}; size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }
    {
        morphe::Buffer buf = make_base_pidx();
        buf.set_str(0, "mxi"_hk, "true");
        std::string sc; PropertyQuery q{}; size_t lim = 0;
        EXPECT_FALSE(deserialize_prop_index_scan(buf.view(), sc, q, lim));
    }
}

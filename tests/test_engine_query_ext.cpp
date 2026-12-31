#include "morphekvg/engine.hpp"
#include "morphekvg/query.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace morphekvg;
using namespace morphe::literals;

namespace {

std::string hex16(uint64_t id) {
    char buf[16];
    const int64_t n = telos_abi::morphekvg_key_format_hex64(id, as_mut_slice(buf, sizeof(buf)), 0);
    EXPECT_EQ(n, 16);
    return std::string(buf, 16);
}

void forge_array_size(std::vector<uint8_t>& raw, size_t arr_ofs, uint32_t forged_size) {
    ASSERT_LE(arr_ofs + sizeof(morphe::PackedNodeLayout), raw.size());
    auto* node = reinterpret_cast<morphe::PackedNodeLayout*>(raw.data() + arr_ofs);
    node->size_kc = ((forged_size << NODE_SIZE_SHIFT) & NODE_SIZE_MASK) |
                    (node->size_kc & NODE_KEY_COUNT_MASK);
}

} // namespace

TEST(MorpheKVGEngineQueryExt, AtomicIncrConcurrentAndPersistent) {
    const std::string dir = "/tmp/test_morphekvg_ext_atomic_incr";
    std::filesystem::remove_all(dir);

    constexpr size_t kThreads = 8;
    constexpr size_t kItersPerThread = 250;
    constexpr size_t kExpectedTotal = kThreads * kItersPerThread;

    {
        Engine eng(dir, 1);

        std::vector<std::vector<int64_t>> thread_ids(kThreads);
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (size_t t = 0; t < kThreads; ++t) {
            thread_ids[t].reserve(kItersPerThread);
            workers.emplace_back([&, t]() {
                for (size_t i = 0; i < kItersPerThread; ++i) {
                    thread_ids[t].push_back(eng.atomic_incr("seq:data_id", 1));
                }
            });
        }
        for (auto& w : workers) w.join();

        std::vector<int64_t> all_ids;
        all_ids.reserve(kExpectedTotal);
        for (const auto& v : thread_ids) {
            all_ids.insert(all_ids.end(), v.begin(), v.end());
        }
        ASSERT_EQ(all_ids.size(), kExpectedTotal);
        std::sort(all_ids.begin(), all_ids.end());
        for (size_t i = 0; i < kExpectedTotal; ++i) {
            EXPECT_EQ(all_ids[i], static_cast<int64_t>(i + 1));
        }

        // Custom positive, negative, and zero deltas
        EXPECT_EQ(eng.atomic_incr("seq:custom", 10), 10);
        EXPECT_EQ(eng.atomic_incr("seq:custom", -3), 7);
        EXPECT_EQ(eng.atomic_incr("seq:custom", -20), -13);
        EXPECT_EQ(eng.atomic_incr("seq:custom", 0), -13);
        EXPECT_EQ(eng.atomic_incr("seq:custom", 5), -8);

        // Signed overflow protection (no UB)
        EXPECT_EQ(eng.atomic_incr("seq:edge_max", std::numeric_limits<int64_t>::max() - 1),
                  std::numeric_limits<int64_t>::max() - 1);
        EXPECT_EQ(eng.atomic_incr("seq:edge_max", 1), std::numeric_limits<int64_t>::max());
        EXPECT_THROW((void)eng.atomic_incr("seq:edge_max", 1), std::overflow_error);
        EXPECT_EQ(eng.atomic_incr("seq:edge_max", 0), std::numeric_limits<int64_t>::max());

        EXPECT_EQ(eng.atomic_incr("seq:edge_min", std::numeric_limits<int64_t>::min() + 1),
                  std::numeric_limits<int64_t>::min() + 1);
        EXPECT_EQ(eng.atomic_incr("seq:edge_min", -1), std::numeric_limits<int64_t>::min());
        EXPECT_THROW((void)eng.atomic_incr("seq:edge_min", -1), std::overflow_error);

        // Empty key rejection
        EXPECT_THROW((void)eng.atomic_incr("", 1), std::invalid_argument);

        // ACL enforcement: non-privileged principal needs BOTH READ and WRITE (or ADMIN)
        constexpr uint32_t kWriteOnlyUid = 1001;
        constexpr uint32_t kReadOnlyUid = 1002;
        constexpr uint32_t kReadWriteUid = 1003;
        auto& creds = eng.get_store()->credentials();
        creds.register_user(kWriteOnlyUid, "writer", "pub-w");
        creds.set_acl(kWriteOnlyUid, "seq:acl:", morphekv::Permission::WRITE);
        creds.register_user(kReadOnlyUid, "reader", "pub-r");
        creds.set_acl(kReadOnlyUid, "seq:acl:", morphekv::Permission::READ);
        creds.register_user(kReadWriteUid, "rw", "pub-rw");
        creds.set_acl(kReadWriteUid, "seq:acl:",
                      static_cast<morphekv::Permission>(
                          static_cast<uint8_t>(morphekv::Permission::READ) |
                          static_cast<uint8_t>(morphekv::Permission::WRITE)));

        EXPECT_THROW((void)eng.atomic_incr("seq:acl:cnt", 1, kWriteOnlyUid), std::runtime_error);
        EXPECT_THROW((void)eng.atomic_incr("seq:acl:cnt", 1, kReadOnlyUid), std::runtime_error);
        EXPECT_EQ(eng.atomic_incr("seq:acl:cnt", 5, kReadWriteUid), 5);
        EXPECT_EQ(eng.atomic_incr("seq:acl:cnt", 2, kReadWriteUid), 7);

        eng.flush();
    }

    // Reopen on same temp dir and verify WAL persistence
    {
        Engine eng(dir, 1);
        EXPECT_EQ(eng.atomic_incr("seq:data_id", 1), static_cast<int64_t>(kExpectedTotal + 1));
        EXPECT_EQ(eng.atomic_incr("seq:custom", 8), 0);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGEngineQueryExt, RawHelpersAndWeightedNeighbors) {
    const std::string dir = "/tmp/test_morphekvg_ext_raw_neighbors";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);

        // 1. get_node_payload_raw
        EXPECT_FALSE(eng.get_node_payload_raw(100).has_value());
        eng.put_node(100, R"({"name":"alpha","score":42})");
        auto raw_node = eng.get_node_payload_raw(100);
        ASSERT_TRUE(raw_node.has_value());
        ASSERT_GE(raw_node->size(), morphe::config::node_size);
        morphe::BufferView nv(reinterpret_cast<const uint8_t*>(raw_node->data()), raw_node->size());
        EXPECT_EQ(nv.try_get_str(0, "name"_hk), "alpha");
        EXPECT_EQ(nv.try_get_i64(0, "score"_hk), 42);

        eng.del_node(100);
        EXPECT_FALSE(eng.get_node_payload_raw(100).has_value());

        // 2. get_raw_key with exact binary bytes (embedded NUL and high bytes)
        EXPECT_FALSE(eng.get_raw_key("raw:bin:1").has_value());
        const std::string bin_val("raw\0bytes\xff\x01\x7f", 12);
        eng.get_store()->put("raw:bin:1", bin_val, INTERNAL_UID);
        auto fetched = eng.get_raw_key("raw:bin:1");
        ASSERT_TRUE(fetched.has_value());
        EXPECT_EQ(*fetched, bin_val);

        // 3. get_out_neighbors_weighted & get_in_neighbors_weighted
        eng.add_edge(1, "LINKS", 0.25, 10);
        eng.add_edge(1, "LINKS", 0.70, 11);
        eng.add_edge(1, "LINKS", 0.95, 12);
        eng.add_edge(1, "OTHER", 5.00, 13);
        eng.add_edge(2, "LINKS", 0.60, 11);
        eng.add_edge(3, "LINKS", 0.80, 11);
        eng.add_edge(4, "OTHER", 1.50, 11);

        // Unknown label returns empty
        EXPECT_TRUE(eng.get_out_neighbors_weighted(1, "MISSING").empty());
        EXPECT_TRUE(eng.get_in_neighbors_weighted(11, "MISSING").empty());

        // Outgoing filtered by label and min_weight = 0.70 (exact boundary included!)
        auto out_hi = eng.get_out_neighbors_weighted(1, "LINKS", 0.70);
        ASSERT_EQ(out_hi.size(), 2u);
        std::map<uint64_t, float> out_map(out_hi.begin(), out_hi.end());
        ASSERT_TRUE(out_map.contains(11));
        ASSERT_TRUE(out_map.contains(12));
        EXPECT_FLOAT_EQ(out_map[11], 0.70f);
        EXPECT_FLOAT_EQ(out_map[12], 0.95f);

        // Outgoing all weights for LINKS
        auto out_all = eng.get_out_neighbors_weighted(1, "LINKS");
        EXPECT_EQ(out_all.size(), 3u);

        // Outgoing wildcard label
        auto out_wild = eng.get_out_neighbors_weighted(1, "", 0.5);
        EXPECT_EQ(out_wild.size(), 3u); // 11, 12, 13

        // Extreme min_weight clamping (finite beyond float range & NaN)
        EXPECT_EQ(eng.get_out_neighbors_weighted(1, "LINKS", -1e300).size(), 3u);
        EXPECT_TRUE(eng.get_out_neighbors_weighted(1, "LINKS", 1e300).empty());
        EXPECT_TRUE(eng.get_out_neighbors_weighted(1, "LINKS", std::numeric_limits<double>::quiet_NaN()).empty());

        // Incoming filtered by label
        auto in_links = eng.get_in_neighbors_weighted(11, "LINKS");
        ASSERT_EQ(in_links.size(), 3u);
        std::map<uint64_t, float> in_map(in_links.begin(), in_links.end());
        EXPECT_FLOAT_EQ(in_map[1], 0.70f);
        EXPECT_FLOAT_EQ(in_map[2], 0.60f);
        EXPECT_FLOAT_EQ(in_map[3], 0.80f);

        // Deleted edges excluded
        eng.del_edge(1, "LINKS", 0.70, 11);
        auto out_after_del = eng.get_out_neighbors_weighted(1, "LINKS", 0.70);
        ASSERT_EQ(out_after_del.size(), 1u);
        EXPECT_EQ(out_after_del[0].first, 12u);

        auto in_after_del = eng.get_in_neighbors_weighted(11, "LINKS");
        ASSERT_EQ(in_after_del.size(), 2u);
        std::set<uint64_t> in_ids;
        for (const auto& [src, _] : in_after_del) in_ids.insert(src);
        EXPECT_EQ(in_ids, (std::set<uint64_t>{2u, 3u}));
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGEngineQueryExt, FlatRowExecutionAndResumePlan) {
    const std::string dir = "/tmp/test_morphekvg_ext_flat_resume";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);

        // Seed 5 item nodes + 2 tag nodes
        eng.put_node(1, R"({"name":"item_a","tier":"gold","score":100,"active":true})");
        eng.put_node(2, R"({"name":"item_b","tier":"silver","score":50,"active":true})");
        eng.put_node(3, R"({"name":"item_c","tier":"gold","score":20,"active":true})");
        eng.put_node(4, R"({"name":"item_d","tier":"bronze","score":90,"active":false})");
        eng.put_node(5, R"({"name":"item_e","tier":"gold","score":80,"active":true})");
        eng.put_node(50, R"({"tag":"core"})");
        eng.put_node(51, R"({"tag":"edge"})");

        eng.add_edge(1, "TAGGED", 1.0, 50);
        eng.add_edge(2, "TAGGED", 1.0, 50);
        eng.add_edge(3, "TAGGED", 1.0, 51);
        eng.add_edge(4, "TAGGED", 1.0, 50);
        eng.add_edge(5, "TAGGED", 1.0, 50);

        // Seed raw index under "idx:item:grpA:" covering all 4 supported ID encodings:
        // - hex16 value (node 1)
        // - decimal value (node 2)
        // - :hex16 key suffix with {} value (node 3)
        // - :{hex16} key suffix with {} value (node 4)
        // - duplicate entry for node 5 (testing dedup)
        eng.get_store()->put("idx:item:grpA:k1", hex16(1), INTERNAL_UID);
        eng.get_store()->put("idx:item:grpA:k2", "2", INTERNAL_UID);
        eng.get_store()->put("idx:item:grpA:" + hex16(3), "{}", INTERNAL_UID);
        eng.get_store()->put("idx:item:grpA:{" + hex16(4) + "}", "{}", INTERNAL_UID);
        eng.get_store()->put("idx:item:grpA:k5a", hex16(5), INTERNAL_UID);
        eng.get_store()->put("idx:item:grpA:k5b", "5", INTERNAL_UID);
        // Unrelated group
        eng.put_node(6, R"({"name":"item_f","tier":"gold","score":999,"active":true})");
        eng.get_store()->put("idx:item:grpB:k6", hex16(6), INTERNAL_UID);

        // Build Lite3 query plan:
        // Frontier: start_index_prefix "idx:item:grpA:" -> nodes {1,2,3,4,5}
        // Filter: active == "true" AND (tier == "gold" OR score >= 50)
        // Matching nodes: 1 (item_a, gold, 100), 2 (item_b, silver, 50), 3 (item_c, gold, 20), 5 (item_e, gold, 80)
        // (Node 4 excluded by active == false; Node 6 excluded by prefix)
        // Sort by name asc -> [item_a, item_b, item_c, item_e]
        // Offset 1, Limit 2 -> [item_b, item_c]
        auto build_plan = [](bool flat_rows) {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "item");
            plan.set_str(0, "start_index_prefix"_hk, "idx:item:grpA:");

            // Nested filters: AND( item.active == "true", OR( item.tier == "gold", item.score >= 50 ) )
            const size_t f_root = plan.set_obj(0, "filters"_hk);
            plan.set_str(f_root, "group"_hk, "and");
            const size_t f_items = plan.set_arr(f_root, "items"_hk);

            const size_t f1 = plan.arr_append_obj(f_items);
            plan.set_str(f1, "alias"_hk, "item");
            plan.set_str(f1, "key"_hk, "active");
            plan.set_i64(f1, "op"_hk, static_cast<int64_t>(Query::Op::Eq));
            plan.set_str(f1, "val"_hk, "true");

            const size_t f_sub = plan.arr_append_obj(f_items);
            plan.set_str(f_sub, "group"_hk, "or");
            const size_t sub_items = plan.set_arr(f_sub, "items"_hk);

            const size_t s1 = plan.arr_append_obj(sub_items);
            plan.set_str(s1, "alias"_hk, "item");
            plan.set_str(s1, "key"_hk, "tier");
            plan.set_i64(s1, "op"_hk, static_cast<int64_t>(Query::Op::Eq));
            plan.set_str(s1, "val"_hk, "gold");

            const size_t s2 = plan.arr_append_obj(sub_items);
            plan.set_str(s2, "alias"_hk, "item");
            plan.set_str(s2, "key"_hk, "score");
            plan.set_i64(s2, "op"_hk, static_cast<int64_t>(Query::Op::Ge));
            plan.set_str(s2, "val"_hk, "50");

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "item");
            plan.set_str(p0, "prop"_hk, "name");
            const size_t p1 = plan.arr_append_obj(projs);
            plan.set_str(p1, "alias"_hk, "item");
            plan.set_str(p1, "prop"_hk, "score");

            const size_t sorts = plan.set_arr(0, "sorts"_hk);
            const size_t st0 = plan.arr_append_obj(sorts);
            plan.set_str(st0, "alias"_hk, "item");
            plan.set_str(st0, "prop"_hk, "name");
            plan.set_bool(st0, "asc"_hk, true);

            plan.set_i64(0, "offset"_hk, 1);
            plan.set_i64(0, "limit"_hk, 2);
            plan.set_bool(0, "flat_rows"_hk, flat_rows);
            return plan;
        };

        // Case A: flat_rows = true -> {"rows": [["item_b", "50"], ["item_c", "20"]]}
        {
            morphe::Buffer plan = build_plan(true);
            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {}, plan.view(), out));

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 2u);

            auto r0 = bv.arr_try_get_arr(*rows_ofs, 0);
            ASSERT_TRUE(r0.has_value());
            ASSERT_EQ(bv.arr_size(*r0), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*r0, 0), "item_b");
            EXPECT_EQ(bv.arr_try_get_str(*r0, 1), "50");

            auto r1 = bv.arr_try_get_arr(*rows_ofs, 1);
            ASSERT_TRUE(r1.has_value());
            ASSERT_EQ(bv.arr_size(*r1), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*r1, 0), "item_c");
            EXPECT_EQ(bv.arr_try_get_str(*r1, 1), "20");
        }

        // Case B: flat_rows = false -> {"rows": [{"proj": ["item_b", "50"]}, {"proj": ["item_c", "20"]}]}
        {
            morphe::Buffer plan = build_plan(false);
            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {}, plan.view(), out));

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 2u);

            auto r0_obj = bv.arr_try_get_obj(*rows_ofs, 0);
            ASSERT_TRUE(r0_obj.has_value());
            auto r0_proj = bv.try_get_arr(*r0_obj, "proj"_hk);
            ASSERT_TRUE(r0_proj.has_value());
            ASSERT_EQ(bv.arr_size(*r0_proj), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*r0_proj, 0), "item_b");
            EXPECT_EQ(bv.arr_try_get_str(*r0_proj, 1), "50");

            auto r1_obj = bv.arr_try_get_obj(*rows_ofs, 1);
            ASSERT_TRUE(r1_obj.has_value());
            auto r1_proj = bv.try_get_arr(*r1_obj, "proj"_hk);
            ASSERT_TRUE(r1_proj.has_value());
            ASSERT_EQ(bv.arr_size(*r1_proj), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*r1_proj, 0), "item_c");
            EXPECT_EQ(bv.arr_try_get_str(*r1_proj, 1), "20");
        }

        // Case C: starting_nodes precedence + traversal step + group_by + aggregation
        {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "item");
            plan.set_str(0, "start_index_prefix"_hk, "idx:item:grpB:"); // ignored because starting_nodes non-empty

            const size_t steps = plan.set_arr(0, "steps"_hk);
            const size_t st0 = plan.arr_append_obj(steps);
            plan.set_str(st0, "dir"_hk, "out");
            plan.set_str(st0, "label"_hk, "TAGGED");
            plan.set_str(st0, "as"_hk, "t");
            plan.set_str(st0, "from"_hk, "item");
            plan.set_f64(st0, "min_weight"_hk, 0.5);

            const size_t groups = plan.set_arr(0, "groups"_hk);
            const size_t g0 = plan.arr_append_obj(groups);
            plan.set_str(g0, "alias"_hk, "t");
            plan.set_str(g0, "prop"_hk, "tag");

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "t");
            plan.set_str(p0, "prop"_hk, "tag");
            const size_t p1 = plan.arr_append_obj(projs);
            plan.set_str(p1, "alias"_hk, "item");
            plan.set_str(p1, "prop"_hk, "score");
            plan.set_i64(p1, "agg"_hk, static_cast<int64_t>(Query::AggOp::Sum));

            const size_t sorts = plan.set_arr(0, "sorts"_hk);
            const size_t s0 = plan.arr_append_obj(sorts);
            plan.set_str(s0, "alias"_hk, "t");
            plan.set_str(s0, "prop"_hk, "tag");
            plan.set_bool(s0, "asc"_hk, true);

            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {1u, 2u, 3u}, plan.view(), out));

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 2u);

            auto r0 = bv.arr_try_get_arr(*rows_ofs, 0);
            ASSERT_TRUE(r0.has_value());
            EXPECT_EQ(bv.arr_try_get_str(*r0, 0), "core");
            EXPECT_EQ(bv.arr_try_get_str(*r0, 1), "150"); // 100 + 50

            auto r1 = bv.arr_try_get_arr(*rows_ofs, 1);
            ASSERT_TRUE(r1.has_value());
            EXPECT_EQ(bv.arr_try_get_str(*r1, 0), "edge");
            EXPECT_EQ(bv.arr_try_get_str(*r1, 1), "20");
        }

        // Case D: dir="in" traversal + distinct=true + unaligned BufferView sub-slice + principal_id forwarding
        {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "t");
            const size_t steps = plan.set_arr(0, "steps"_hk);
            const size_t st0 = plan.arr_append_obj(steps);
            plan.set_str(st0, "dir"_hk, "in");
            plan.set_str(st0, "label"_hk, "TAGGED");
            plan.set_str(st0, "as"_hk, "item");

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "item");
            plan.set_str(p0, "prop"_hk, "tier");

            const size_t sorts = plan.set_arr(0, "sorts"_hk);
            const size_t s0 = plan.arr_append_obj(sorts);
            plan.set_str(s0, "alias"_hk, "item");
            plan.set_str(s0, "prop"_hk, "tier");
            plan.set_bool(s0, "asc"_hk, true);

            plan.set_bool(0, "distinct"_hk, true);

            // Place plan at a 1-byte misaligned offset to test alignment-safe root validation
            std::vector<uint8_t> unaligned(plan.size() + 3, 0xAA);
            std::memcpy(unaligned.data() + 1, plan.data(), plan.size());
            morphe::BufferView unaligned_view(unaligned.data() + 1, plan.size());

            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {50u}, unaligned_view, out, INTERNAL_UID));
            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            // Nodes pointing to 50: 1(gold), 2(silver), 4(bronze), 5(gold) -> distinct tiers sorted: bronze, gold, silver
            ASSERT_EQ(bv.arr_size(*rows_ofs), 3u);
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 0), 0), "bronze");
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 1), 0), "gold");
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 2), 0), "silver");

            // Principal with no READ ACL on node keys sees 0 rows when forwarded through resume
            constexpr uint32_t kNoAccessUid = 2001;
            eng.get_store()->credentials().register_user(kNoAccessUid, "nobody", "pub-n");
            morphe::Buffer denied_out;
            ASSERT_TRUE(Query::resume(eng, {50u}, unaligned_view, denied_out, kNoAccessUid));
            auto denied_rows = denied_out.view().try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(denied_rows.has_value());
            EXPECT_EQ(denied_out.view().arr_size(*denied_rows), 0u);
        }

        // Case E: execute_to_flat_buffer restores flat_rows_ flag
        {
            Query q(&eng);
            q.match_id(1, "item").return_("item", "name");
            morphe::Buffer flat_out;
            q.execute_to_flat_buffer(flat_out);
            auto rows = q.execute();
            ASSERT_EQ(rows.size(), 1u);
            EXPECT_EQ(rows[0].projected_names, (std::vector<std::string>{"item.name"}));
            EXPECT_EQ(rows[0].fields["item.name"], "item_a");
        }
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGEngineQueryExt, PropertyIndexFrontierQuery) {
    const std::string dir = "/tmp/test_morphekvg_ext_prop_frontier";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);

        eng.put_node(10, R"({"name":"small","quota":10,"unit":"KB"})");
        eng.put_node(20, R"({"name":"medium","quota":50,"unit":"MB"})");
        eng.put_node(30, R"({"name":"large","quota":100,"unit":"MB"})");

        auto pidx = eng.property_index();
        // Mix 16-char hex entity key and decimal entity key
        pidx.put("scopeA", "quota", "10", hex16(10), "KB");
        pidx.put("scopeA", "quota", "50", "20", "MB");
        pidx.put("scopeA", "quota", "100", hex16(30), "MB");

        // 1. Direct fluent start_property_query: Between 20..80 -> node 20 ("medium")
        {
            PropertyQuery pq;
            pq.attr = "quota";
            pq.op = PropertyOp::Between;
            pq.num_min = 20.0;
            pq.num_max = 80.0;
            pq.min_inclusive = true;
            pq.max_inclusive = true;

            Query q(&eng);
            morphe::Buffer out;
            q.match("n")
             .start_property_query("scopeA", pq, 100)
             .return_("n", "name")
             .return_("n", "quota")
             .order_by("n", "name", true)
             .execute_to_flat_buffer(out);

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 1u);
            auto r0 = bv.arr_try_get_arr(*rows_ofs, 0);
            ASSERT_TRUE(r0.has_value());
            EXPECT_EQ(bv.arr_try_get_str(*r0, 0), "medium");
            EXPECT_EQ(bv.arr_try_get_str(*r0, 1), "50");
        }

        // 2. Direct fluent start_property_query: UnitEq "MB" -> nodes 20 ("medium") and 30 ("large")
        {
            PropertyQuery pq;
            pq.attr = "quota";
            pq.op = PropertyOp::UnitEq;
            pq.val = "MB";

            Query q(&eng);
            morphe::Buffer out;
            q.match("n")
             .start_property_query("scopeA", pq, 100)
             .return_("n", "name")
             .order_by("n", "name", true)
             .execute_to_flat_buffer(out);

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 0), 0), "large");
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 1), 0), "medium");
        }

        // 3. Query::resume with "prop_query" (Between 20..80)
        {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "n");
            const size_t pq_ofs = plan.set_obj(0, "prop_query"_hk);
            plan.set_str(pq_ofs, "scope"_hk, "scopeA");
            plan.set_str(pq_ofs, "attr"_hk, "quota");
            plan.set_i64(pq_ofs, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
            plan.set_f64(pq_ofs, "num_min"_hk, 20.0);
            plan.set_f64(pq_ofs, "num_max"_hk, 80.0);
            plan.set_bool(pq_ofs, "min_inclusive"_hk, true);
            plan.set_bool(pq_ofs, "max_inclusive"_hk, true);
            plan.set_i64(pq_ofs, "limit"_hk, 1000);

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "n");
            plan.set_str(p0, "prop"_hk, "name");

            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {}, plan.view(), out));
            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 1u);
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 0), 0), "medium");
        }

        // 4. Query::resume with "prop_query" (UnitEq "MB")
        {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "n");
            const size_t pq_ofs = plan.set_obj(0, "prop_query"_hk);
            plan.set_str(pq_ofs, "scope"_hk, "scopeA");
            plan.set_str(pq_ofs, "attr"_hk, "quota");
            plan.set_i64(pq_ofs, "op"_hk, static_cast<int64_t>(PropertyOp::UnitEq));
            plan.set_str(pq_ofs, "val"_hk, "MB");

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "n");
            plan.set_str(p0, "prop"_hk, "name");

            const size_t sorts = plan.set_arr(0, "sorts"_hk);
            const size_t s0 = plan.arr_append_obj(sorts);
            plan.set_str(s0, "alias"_hk, "n");
            plan.set_str(s0, "prop"_hk, "name");
            plan.set_bool(s0, "asc"_hk, true);

            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {}, plan.view(), out));
            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            ASSERT_EQ(bv.arr_size(*rows_ofs), 2u);
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 0), 0), "large");
            EXPECT_EQ(bv.arr_try_get_str(*bv.arr_try_get_arr(*rows_ofs, 1), 0), "medium");
        }

        // 5. Oversized prop_query.limit (INT64_MAX) clamped safely against prefix_scan_limit
        {
            morphe::Buffer plan;
            plan.init_object();
            plan.set_str(0, "root_alias"_hk, "n");
            const size_t pq_ofs = plan.set_obj(0, "prop_query"_hk);
            plan.set_str(pq_ofs, "scope"_hk, "scopeA");
            plan.set_str(pq_ofs, "attr"_hk, "quota");
            plan.set_i64(pq_ofs, "op"_hk, static_cast<int64_t>(PropertyOp::Contains));
            plan.set_str(pq_ofs, "val"_hk, "0");
            plan.set_i64(pq_ofs, "limit"_hk, std::numeric_limits<int64_t>::max());

            const size_t projs = plan.set_arr(0, "projections"_hk);
            const size_t p0 = plan.arr_append_obj(projs);
            plan.set_str(p0, "alias"_hk, "n");
            plan.set_str(p0, "prop"_hk, "name");

            morphe::Buffer out;
            ASSERT_TRUE(Query::resume(eng, {}, plan.view(), out));
            auto rows_ofs = out.view().try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            EXPECT_EQ(out.view().arr_size(*rows_ofs), 3u);
        }

        // 6. Empty match from property query does NOT fall back to full node scan
        {
            PropertyQuery pq;
            pq.attr = "quota";
            pq.op = PropertyOp::UnitEq;
            pq.val = "TB";

            Query q(&eng);
            morphe::Buffer out;
            q.match("n")
             .start_property_query("scopeA", pq, 100)
             .return_("n", "name")
             .execute_to_flat_buffer(out);

            const auto bv = out.view();
            auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
            ASSERT_TRUE(rows_ofs.has_value());
            EXPECT_EQ(bv.arr_size(*rows_ofs), 0u);
        }
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGEngineQueryExt, ResumeRejectsMalformedPlan) {
    const std::string dir = "/tmp/test_morphekvg_ext_malformed";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(1, R"({"name":"x"})");
        morphe::Buffer out;

        // 1. Empty and truncated buffers
        EXPECT_FALSE(Query::resume(eng, {}, morphe::BufferView{}, out));
        const uint8_t tiny[16]{};
        EXPECT_FALSE(Query::resume(eng, {}, morphe::BufferView(tiny, sizeof(tiny)), out));

        // 2. Non-Object root (Array root and all-zero buffer)
        {
            morphe::Buffer arr_root;
            arr_root.init_array();
            EXPECT_FALSE(Query::resume(eng, {}, arr_root.view(), out));

            std::vector<uint8_t> zeros(morphe::config::node_size, 0);
            EXPECT_FALSE(Query::resume(eng, {}, morphe::BufferView(zeros.data(), zeros.size()), out));
        }

        // 3. Wrong field types
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_i64(0, "root_alias"_hk, 123);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_str(0, "limit"_hk, "10");
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_i64(0, "limit"_hk, -5);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_i64(0, "offset"_hk, -1);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_i64(0, "flat_rows"_hk, 1);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            bad.set_obj(0, "steps"_hk);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }

        // 4. Invalid filter op code (8 and -1), invalid group op, invalid step dir, invalid agg, invalid prop_query op
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t f = bad.set_obj(0, "filters"_hk);
            bad.set_str(f, "group"_hk, "and");
            const size_t items = bad.set_arr(f, "items"_hk);
            const size_t item = bad.arr_append_obj(items);
            bad.set_str(item, "alias"_hk, "a");
            bad.set_str(item, "key"_hk, "name");
            bad.set_i64(item, "op"_hk, 8);
            bad.set_str(item, "val"_hk, "x");
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t f = bad.set_obj(0, "filters"_hk);
            bad.set_str(f, "group"_hk, "and");
            const size_t items = bad.set_arr(f, "items"_hk);
            const size_t item = bad.arr_append_obj(items);
            bad.set_str(item, "alias"_hk, "a");
            bad.set_str(item, "key"_hk, "name");
            bad.set_i64(item, "op"_hk, -1);
            bad.set_str(item, "val"_hk, "x");
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t f = bad.set_obj(0, "filters"_hk);
            bad.set_str(f, "group"_hk, "xor");
            bad.set_arr(f, "items"_hk);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t steps = bad.set_arr(0, "steps"_hk);
            const size_t s0 = bad.arr_append_obj(steps);
            bad.set_str(s0, "dir"_hk, "both");
            bad.set_str(s0, "label"_hk, "L");
            bad.set_str(s0, "as"_hk, "b");
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t projs = bad.set_arr(0, "projections"_hk);
            const size_t p0 = bad.arr_append_obj(projs);
            bad.set_str(p0, "alias"_hk, "a");
            bad.set_str(p0, "prop"_hk, "name");
            bad.set_i64(p0, "agg"_hk, 42);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }
        {
            morphe::Buffer bad;
            bad.init_object();
            const size_t pq = bad.set_obj(0, "prop_query"_hk);
            bad.set_str(pq, "scope"_hk, "s");
            bad.set_str(pq, "attr"_hk, "a");
            bad.set_i64(pq, "op"_hk, 99);
            EXPECT_FALSE(Query::resume(eng, {}, bad.view(), out));
        }

        // 5. Forged huge arr_size on steps array
        {
            morphe::Buffer plan;
            plan.init_object();
            const size_t steps_ofs = plan.set_arr(0, "steps"_hk);
            const size_t s0 = plan.arr_append_obj(steps_ofs);
            plan.set_str(s0, "dir"_hk, "out");
            plan.set_str(s0, "label"_hk, "L");
            plan.set_str(s0, "as"_hk, "b");

            std::vector<uint8_t> raw(plan.data(), plan.data() + plan.size());
            forge_array_size(raw, steps_ofs, 1000000u);
            EXPECT_FALSE(Query::resume(eng, {}, morphe::BufferView(raw.data(), raw.size()), out));
        }

        // 6. Excessive filter nesting depth (> 32)
        {
            morphe::Buffer deep;
            deep.init_object();
            size_t cur = deep.set_obj(0, "filters"_hk);
            for (int d = 0; d < 35; ++d) {
                deep.set_str(cur, "group"_hk, "and");
                const size_t items = deep.set_arr(cur, "items"_hk);
                cur = deep.arr_append_obj(items);
            }
            deep.set_str(cur, "group"_hk, "and");
            deep.set_arr(cur, "items"_hk);
            EXPECT_FALSE(Query::resume(eng, {}, deep.view(), out));
        }

        // 7. Non-finite (NaN / +Inf / -Inf) numeric bounds in prop_query and steps.min_weight rejected
        const double bad_nums[] = {
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        for (double bad_v : bad_nums) {
            {
                morphe::Buffer plan;
                plan.init_object();
                const size_t pq = plan.set_obj(0, "prop_query"_hk);
                plan.set_str(pq, "scope"_hk, "s");
                plan.set_str(pq, "attr"_hk, "a");
                plan.set_i64(pq, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
                plan.set_f64(pq, "num_min"_hk, bad_v);
                plan.set_f64(pq, "num_max"_hk, 100.0);
                EXPECT_FALSE(Query::resume(eng, {}, plan.view(), out));
            }
            {
                morphe::Buffer plan;
                plan.init_object();
                const size_t pq = plan.set_obj(0, "prop_query"_hk);
                plan.set_str(pq, "scope"_hk, "s");
                plan.set_str(pq, "attr"_hk, "a");
                plan.set_i64(pq, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
                plan.set_f64(pq, "num_min"_hk, 0.0);
                plan.set_f64(pq, "num_max"_hk, bad_v);
                EXPECT_FALSE(Query::resume(eng, {}, plan.view(), out));
            }
            {
                morphe::Buffer plan;
                plan.init_object();
                const size_t steps = plan.set_arr(0, "steps"_hk);
                const size_t st0 = plan.arr_append_obj(steps);
                plan.set_str(st0, "dir"_hk, "out");
                plan.set_str(st0, "label"_hk, "L");
                plan.set_str(st0, "as"_hk, "b");
                plan.set_f64(st0, "min_weight"_hk, bad_v);
                EXPECT_FALSE(Query::resume(eng, {}, plan.view(), out));
            }
        }

        // 8. Cumulative string byte-copy budget blocks DAG-aliased string amplification
        {
            morphe::Buffer plan;
            plan.init_object();
            const size_t projs_ofs = plan.set_arr(0, "projections"_hk);
            const std::string big_prop(1024, 'p');
            const size_t p0 = plan.arr_append_obj(projs_ofs);
            plan.set_str(p0, "alias"_hk, "a");
            plan.set_str(p0, "prop"_hk, big_prop);
            const size_t p1 = plan.arr_append_obj(projs_ofs);
            plan.set_str(p1, "alias"_hk, "a");
            plan.set_str(p1, "prop"_hk, "x");
            const size_t p2 = plan.arr_append_obj(projs_ofs);
            plan.set_str(p2, "alias"_hk, "a");
            plan.set_str(p2, "prop"_hk, "y");

            std::vector<uint8_t> raw(plan.data(), plan.data() + plan.size());
            ASSERT_LT(raw.size(), 3u * big_prop.size());
            auto* arr_node = reinterpret_cast<morphe::PackedNodeLayout*>(raw.data() + projs_ofs);
            // Alias elements 1 and 2 to element 0 so cumulative copied string bytes exceed raw.size()
            arr_node->kv_ofs[1] = arr_node->kv_ofs[0];
            arr_node->kv_ofs[2] = arr_node->kv_ofs[0];
            EXPECT_FALSE(Query::resume(eng, {}, morphe::BufferView(raw.data(), raw.size()), out));
        }
    }

    std::filesystem::remove_all(dir);
}

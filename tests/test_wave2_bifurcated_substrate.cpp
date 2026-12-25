#include "morphekvg/adjacency_store.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/simd_filter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace morphekvg;

TEST(MorpheKVGWave2, TelosAdjacencyInvariantsAndCrossCheck) {
    // Verify C++ inline SplitMix64 shard_index matches Z3-verified Telos ABI on 1000 IDs
    for (uint64_t i = 0; i < 1000; ++i) {
        const uint64_t id = i * 0x9e3779b97f4a7c15ULL + 17;
        EXPECT_EQ(AdjacencyStore::shard_index(id),
                  static_cast<size_t>(telos_abi::morphekvg_shard_index(id)));
        const uint64_t f = telos_abi::morphekvg_adj_lock_order_first(id, id ^ 0x55AA55AAULL);
        const uint64_t s = telos_abi::morphekvg_adj_lock_order_second(id, id ^ 0x55AA55AAULL);
        EXPECT_LE(f, s);
        EXPECT_LT(s, 64u);
    }

    EXPECT_FALSE(telos_abi::morphekvg_adj_vertex_is_promoted(0));
    EXPECT_FALSE(telos_abi::morphekvg_adj_vertex_is_inlined(0));
    EXPECT_TRUE(telos_abi::morphekvg_adj_vertex_is_inlined(1));
    const uint32_t prom = telos_abi::morphekvg_adj_vertex_pack_promoted(42);
    EXPECT_TRUE(telos_abi::morphekvg_adj_vertex_is_promoted(prom));
    EXPECT_FALSE(telos_abi::morphekvg_adj_vertex_is_inlined(prom));
    EXPECT_EQ(telos_abi::morphekvg_adj_vertex_out_degree(prom), 42u);

    EXPECT_TRUE(telos_abi::morphekvg_adj_page_has_space(169));
    EXPECT_FALSE(telos_abi::morphekvg_adj_page_has_space(170));
    EXPECT_TRUE(telos_abi::morphekvg_adj_small_in_has_space(1));
    EXPECT_FALSE(telos_abi::morphekvg_adj_small_in_has_space(2));

    const uint32_t merged = telos_abi::morphekvg_adj_merge_edge_flags(
        PackedEdge::FLAG_ACTIVE, PackedEdge::FLAG_HAS_PROPERTIES | PackedEdge::FLAG_DIRECTED);
    EXPECT_TRUE(telos_abi::morphekvg_edge_is_active(merged));
    EXPECT_TRUE(telos_abi::morphekvg_edge_has_properties(merged));
    EXPECT_TRUE(telos_abi::morphekvg_edge_is_directed(merged));
}

TEST(MorpheKVGWave2, AdjacencyStoreInlinePromoteSupernodeAndWalRecovery) {
    AdjacencyStore adj;

    // 1. Zero-allocation inline edge
    EXPECT_TRUE(adj.add_edge(10, 20, 1, 1.5f, PackedEdge::FLAG_ACTIVE, 0, 100));
    EXPECT_EQ(adj.get_out_degree(10), 1u);
    EXPECT_EQ(adj.get_in_degree(20), 1u);
    EXPECT_EQ(adj.get_out_page_id(10), 0u); // still inlined!

    // Duplicate edge updates in-place (returns false)
    EXPECT_FALSE(adj.add_edge(10, 20, 1, 1.5f, PackedEdge::FLAG_HAS_PROPERTIES, 0, 200));
    EXPECT_EQ(adj.get_out_degree(10), 1u);
    {
        auto snap = adj.get_outgoing_edges_snapshot(10);
        ASSERT_EQ(snap.size(), 1u);
        EXPECT_TRUE(snap[0].has_properties());
        EXPECT_EQ(snap[0].hlc_timestamp, 200u);
    }

    // 2. Second edge promotes to 4KB AdjacencyPage
    EXPECT_TRUE(adj.add_edge(10, 21, 1, 2.0f));
    EXPECT_EQ(adj.get_out_degree(10), 2u);
    EXPECT_NE(adj.get_out_page_id(10), 0u);

    // 3. Incoming SmallInBlock -> AdjacencyPage promotion on 3rd incoming edge
    EXPECT_TRUE(adj.add_edge(11, 20, 1, 1.0f));
    EXPECT_TRUE(adj.add_edge(12, 20, 1, 1.0f));
    EXPECT_EQ(adj.get_in_degree(20), 3u);
    EXPECT_EQ(adj.get_incoming_edges_snapshot(20).size(), 3u);

    // 4. Supernode promotion (>170 edges -> 600 edges across 4 chained pages)
    constexpr uint64_t kSuper = 8888;
    for (uint64_t i = 0; i < 600; ++i) {
        EXPECT_TRUE(adj.add_edge(kSuper, 100000 + i, static_cast<uint16_t>((i % 3) + 1),
                                 static_cast<float>(i) * 0.5f));
    }
    EXPECT_EQ(adj.get_out_degree(kSuper), 600u);
    EXPECT_EQ(adj.get_outgoing_edges_snapshot(kSuper).size(), 600u);

    // Deduplicate existing supernode edge in O(1)
    EXPECT_FALSE(adj.add_edge(kSuper, 100300, 1, 150.0f));
    EXPECT_EQ(adj.get_out_degree(kSuper), 600u);

    // Delete 50 supernode edges and re-insert (exercises tombstone reuse in SupernodeState)
    for (uint64_t i = 0; i < 50; ++i) {
        EXPECT_TRUE(adj.del_edge(kSuper, 100000 + i, static_cast<uint16_t>((i % 3) + 1)));
    }
    EXPECT_EQ(adj.get_out_degree(kSuper), 550u);
    for (uint64_t i = 0; i < 50; ++i) {
        EXPECT_TRUE(adj.add_edge(kSuper, 200000 + i, 2, 9.0f));
    }
    EXPECT_EQ(adj.get_out_degree(kSuper), 600u);

    // remove_vertex cleans up both outgoing and incoming edges
    auto removed = adj.remove_vertex(10);
    EXPECT_EQ(removed.size(), 2u);
    EXPECT_EQ(adj.get_out_degree(10), 0u);
    EXPECT_EQ(adj.get_in_degree(20), 2u); // edge 10->20 removed, 11->20 & 12->20 remain

    // WAL recovery into a fresh AdjacencyStore
    const std::string wal_path = "/tmp/test_morphekvg_wave2_adj.wal";
    std::filesystem::remove(wal_path);
    {
        BinaryEdgeWAL wal(wal_path);
        std::vector<EdgeMutationOp> ops;
        adj.for_each_active_edge([&](uint64_t src, const PackedEdge& pe) {
            EdgeMutationOp op;
            op.src_id = src;
            op.dst_id = pe.target_id;
            op.hlc_timestamp = pe.hlc_timestamp;
            op.label_id = pe.label_id;
            op.flags = pe.flags;
            op.weight = pe.weight;
            ops.push_back(op);
        });
        wal.append_batch(ops);
        wal.flush();

        AdjacencyStore recovered;
        EXPECT_EQ(recovered.recover_from_wal(wal), ops.size());
        EXPECT_EQ(recovered.total_active_edges(), adj.total_active_edges());
        EXPECT_EQ(recovered.get_out_degree(kSuper), 600u);
    }
    std::filesystem::remove(wal_path);
}

TEST(MorpheKVGWave2, AdjacencyStoreConcurrent64ShardStress) {
    AdjacencyStore adj;
    constexpr int kThreads = 8;
    constexpr int kOpsPerThread = 2000;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kOpsPerThread; ++i) {
                const uint64_t src = static_cast<uint64_t>(t * 10000 + i);
                const uint64_t dst = static_cast<uint64_t>((t + 1) * 10000 + (i % 64));
                adj.add_edge(src, dst, static_cast<uint16_t>((i % 4) + 1), 1.0f);
                if (i % 5 == 0) {
                    std::vector<uint64_t> nbrs;
                    adj.filter_outgoing_edges(src, 0, 0.5f, nbrs);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(adj.total_active_edges(), static_cast<size_t>(kThreads * kOpsPerThread));
}

TEST(MorpheKVGWave2, SIMDFilterAVX2VsTelosDifferential) {
    std::mt19937_64 rng(0xC0FFEE123456ULL);
    const std::vector<size_t> sizes = {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 170, 1000};
    for (size_t sz : sizes) {
        std::vector<PackedEdge> edges(sz);
        for (size_t i = 0; i < sz; ++i) {
            edges[i].target_id = 5000 + i;
            edges[i].label_id = static_cast<uint16_t>((rng() % 5) + 1);
            edges[i].flags = (rng() % 4 == 0) ? 0 : PackedEdge::FLAG_ACTIVE;
            if (i % 19 == 0) {
                edges[i].weight = std::numeric_limits<float>::quiet_NaN();
            } else {
                edges[i].weight = static_cast<float>(static_cast<int>(rng() % 200) - 50) * 0.5f;
            }
            edges[i].hlc_timestamp = i;
        }

        for (uint16_t target_label : {uint16_t{0}, uint16_t{1}, uint16_t{3}, uint16_t{99}}) {
            for (float min_w : {-100.0f, 0.0f, 10.0f, 50.0f}) {
                const size_t cnt_simd = SIMDFilter::count_matching_edges(edges, target_label, min_w);
                const size_t cnt_telos = SIMDFilter::count_matching_edges_telos(edges, target_label, min_w);
                ASSERT_EQ(cnt_simd, cnt_telos) << "sz=" << sz << " lbl=" << target_label << " min_w=" << min_w;

                std::vector<uint64_t> out_simd;
                std::vector<uint64_t> out_telos;
                SIMDFilter::filter_edges(edges, target_label, min_w, out_simd);
                SIMDFilter::filter_edges_telos(edges, target_label, min_w, out_telos);
                ASSERT_EQ(out_simd, out_telos) << "sz=" << sz << " lbl=" << target_label << " min_w=" << min_w;
                ASSERT_EQ(out_simd.size(), cnt_simd);
            }
        }
    }
}

TEST(MorpheKVGWave2, PropertyIndexSortableDoubleAndQueries) {
    // 1. Lexicographic ordering across full IEEE-754 range including -0.0 normalization
    const std::vector<double> vals = {
        -1e300, -1000.5, -1.0, -1e-12, 0.0, 1e-12, 0.5, 1.0, 42.25, 1000.5, 1e300
    };
    EXPECT_EQ(PropertyIndex::encode_sortable_double(-0.0),
              PropertyIndex::encode_sortable_double(+0.0));
    std::string prev;
    for (double v : vals) {
        std::string h = PropertyIndex::encode_sortable_double(v);
        ASSERT_EQ(h.size(), 16u);
        if (!prev.empty()) {
            EXPECT_LT(prev, h) << "Ordering violated at " << v;
        }
        EXPECT_DOUBLE_EQ(PropertyIndex::decode_sortable_double(h), v);
        prev = std::move(h);
    }

    // 2. End-to-end PropertyIndex backed by MorpheKV Engine
    const std::string db = "/tmp/test_morphekvg_wave2_pidx.wal";
    std::filesystem::remove(db);
    {
        morphekv::Engine kv(db, 1);
        PropertyIndex pidx(&kv);

        pidx.put("base", "size", "100", "obj:1", "bytes");
        pidx.put("base", "size", "500", "obj:2", "bytes");
        pidx.put("base", "size", "2500", "obj:3", "bytes");
        pidx.put("base", "size", "-10.5", "obj:0", "celsius");
        pidx.put("base", "path", "/zone/home/alice/report.pdf", "obj:1");
        pidx.put("base", "path", "/zone/home/alice/notes.txt", "obj:2");
        pidx.put("base", "path", "/zone/home/bob/data.csv", "obj:3");

        auto eq = pidx.query_eq("base", "size", "500");
        ASSERT_EQ(eq.size(), 1u);
        EXPECT_EQ(eq[0], "obj:2");

        auto pfx = pidx.query_prefix("base", "path", "/zone/home/alice/");
        std::sort(pfx.begin(), pfx.end());
        EXPECT_EQ(pfx, (std::vector<std::string>{"obj:1", "obj:2"}));

        auto rng = pidx.query_numeric_range("base", "size", 100.0, true, 1000.0, false);
        EXPECT_EQ(rng, (std::vector<std::string>{"obj:1", "obj:2"}));

        auto neg_rng = pidx.query_numeric_range("base", "size", -20.0, true, 0.0, true);
        EXPECT_EQ(neg_rng, (std::vector<std::string>{"obj:0"}));

        auto unit_res = pidx.query_unit("base", "size", "bytes");
        std::sort(unit_res.begin(), unit_res.end());
        EXPECT_EQ(unit_res, (std::vector<std::string>{"obj:1", "obj:2", "obj:3"}));

        // Contains query
        PropertyQuery cq{"path", PropertyOp::Contains, "report", 0, 0, true, true};
        EXPECT_EQ(pidx.query("base", cq), (std::vector<std::string>{"obj:1"}));

        // Overlay merge + tombstone suppression
        pidx.put_tombstone("overlay", "size", "500", "obj:2");
        pidx.put("overlay", "size", "750", "obj:4", "bytes");
        PropertyQuery rq{"size", PropertyOp::Between, "", 100.0, 1000.0, true, true};
        auto merged = pidx.query_merged("base", "overlay", rq);
        EXPECT_EQ(merged, (std::vector<std::string>{"obj:1", "obj:4"}));

        // Remove entry
        pidx.remove("base", "size", "100", "obj:1", "bytes");
        EXPECT_TRUE(pidx.query_eq("base", "size", "100").empty());
    }
    std::filesystem::remove(db);
}

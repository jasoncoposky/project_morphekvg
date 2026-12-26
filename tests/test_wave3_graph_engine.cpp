#include "morphekvg/engine.hpp"

#include <gtest/gtest.h>
#include <zmq.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace morphekvg;

TEST(MorpheKVGWave3, EnginePutGetDelNodesAndPersistence) {
    const std::string dir = "/tmp/test_morphekvg_wave3_persist";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(100, R"({"name":"alice","age":34,"active":true,"score":98.5})");
        eng.put_node(200, R"({"name":"bob","age":29})");
        eng.add_edge(100, "KNOWS", 0.9, 200, R"({"since":2021,"note":"team"})");
        eng.add_edge(100, "FOLLOWS", 1.0, 200);

        auto alice = eng.get_node(100);
        ASSERT_NE(alice, nullptr);
        EXPECT_EQ(alice->get_attribute<std::string>("name"), "alice");
        EXPECT_EQ(alice->get_attribute<int64_t>("age"), 34);
        EXPECT_TRUE(alice->get_attribute<bool>("active"));
        EXPECT_DOUBLE_EQ(alice->get_attribute<double>("score"), 98.5);

        auto nbrs = alice->get_neighbors("KNOWS", 0.5);
        ASSERT_EQ(nbrs.size(), 1u);
        EXPECT_EQ(nbrs[0], 200u);

        auto edges = alice->get_edges("KNOWS", 0.5);
        ASSERT_EQ(edges.size(), 1u);
        EXPECT_EQ(edges[0]->get_dst(), 200u);
        EXPECT_EQ(edges[0]->get_attribute<int64_t>("since"), 2021);
        EXPECT_EQ(edges[0]->get_attribute<std::string>("note"), "team");

        auto bob = eng.get_node(200);
        auto in_nbrs = bob->get_in_neighbors("KNOWS");
        ASSERT_EQ(in_nbrs.size(), 1u);
        EXPECT_EQ(in_nbrs[0], 100u);

        eng.flush();
    }

    // Reopen from disk and verify full persistence (KV WAL + BinaryEdgeWAL + LabelRegistry)
    {
        Engine eng(dir, 1);
        auto alice = eng.get_node(100);
        EXPECT_EQ(alice->get_attribute<std::string>("name"), "alice");
        EXPECT_EQ(alice->get_attribute<int64_t>("age"), 34);
        auto nbrs = alice->get_neighbors("KNOWS", 0.5);
        ASSERT_EQ(nbrs.size(), 1u);
        EXPECT_EQ(nbrs[0], 200u);
        auto edges = alice->get_edges("KNOWS", 0.5);
        ASSERT_EQ(edges.size(), 1u);
        EXPECT_EQ(edges[0]->get_attribute<std::string>("note"), "team");

        // del_node cascades incident edges
        eng.del_node(100);
        EXPECT_TRUE(eng.get_node(200)->get_in_neighbors("KNOWS").empty());
        EXPECT_EQ(eng.get_adjacency_store().total_active_edges(), 0u);
        eng.compact_wal();
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGWave3, MutationBatchAtomicCasAndIncNodeInt) {
    const std::string dir = "/tmp/test_morphekvg_wave3_batch";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        MutationBatch b;
        b.put_raw("cfg:ver", R"({"v":1})");
        b.put_node(1, R"({"n":"counter","hits":10})");
        b.put_node(2, R"({"n":"target"})");
        b.add_edge(1, "LINKS", 2.5, 2);
        b.inc_node_int(1, "hits", 5);
        EXPECT_EQ(b.size(), 5u);
        EXPECT_TRUE(eng.apply_batch(b.get_buffer()));

        EXPECT_EQ(eng.get_node(1)->get_attribute<int64_t>("hits"), 15);
        EXPECT_EQ(eng.get_node(1)->get_neighbors("LINKS"), (std::vector<uint64_t>{2u}));

        // CAS mismatch fails closed without applying subsequent ops
        MutationBatch bad_cas;
        bad_cas.cas_raw("cfg:ver", R"({"v":2})", 0xDEADBEEFULL);
        bad_cas.inc_node_int(1, "hits", 100);
        EXPECT_FALSE(eng.apply_batch(bad_cas.get_buffer()));
        EXPECT_EQ(eng.get_node(1)->get_attribute<int64_t>("hits"), 15);

        // System key ACL check
        EXPECT_NO_THROW(eng.put_system_key("sys:cluster", R"({"id":1})", ADMIN_UID));
        EXPECT_THROW(eng.put_system_key("sys:cluster", R"({"id":2})", 42), std::runtime_error);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGWave3, GraphCdcBusTopicsAndLiveZmqPubSub) {
    const std::string dir = "/tmp/test_morphekvg_wave3_cdc";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        ASSERT_TRUE(eng.enable_cdc("tcp://127.0.0.1:0"));
        ASSERT_TRUE(eng.is_cdc_enabled());
        const std::string ep = eng.cdc_bus()->bound_endpoint();
        ASSERT_FALSE(ep.empty());

        std::mutex ev_mu;
        std::vector<std::string> seen_topics;
        eng.cdc_bus()->add_local_listener([&](std::string_view topic, const GraphCdcEvent&) {
            std::lock_guard<std::mutex> lk(ev_mu);
            seen_topics.emplace_back(topic);
        });

        // Attach a real ZMQ_SUB client to verify 2-frame [topic, morphe_envelope] wire format
        void* zctx = ::zmq_ctx_new();
        void* zsub = ::zmq_socket(zctx, ZMQ_SUB);
        const int rcvto = 1000;
        ::zmq_setsockopt(zsub, ZMQ_RCVTIMEO, &rcvto, sizeof(rcvto));
        ::zmq_setsockopt(zsub, ZMQ_SUBSCRIBE, "graph.", 6);
        ASSERT_EQ(::zmq_connect(zsub, ep.c_str()), 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        eng.put_node(0x42ULL, R"({"name":"cdc_node"})");
        eng.add_edge(0x42ULL, "KNOWS", 1.5, 0x43ULL);
        eng.del_edge(0x42ULL, "KNOWS", 1.5, 0x43ULL);
        eng.del_node(0x42ULL);
        eng.put_system_key("sys:test", R"({"ok":true})", ADMIN_UID);

        // Wait briefly for publisher thread to emit all 5 events
        std::vector<std::pair<std::string, morphe::Buffer>> wire_msgs;
        for (int i = 0; i < 5; ++i) {
            char tbuf[256];
            int tlen = ::zmq_recv(zsub, tbuf, sizeof(tbuf), 0);
            if (tlen <= 0) break;
            std::vector<uint8_t> body(4096);
            int blen = ::zmq_recv(zsub, body.data(), body.size(), 0);
            ASSERT_GT(blen, 0);
            wire_msgs.emplace_back(
                std::string(tbuf, static_cast<size_t>(tlen)),
                morphe::Buffer(body.data(), static_cast<size_t>(blen)));
        }

        ::zmq_close(zsub);
        ::zmq_ctx_term(zctx);
        eng.disable_cdc();

        ASSERT_EQ(seen_topics.size(), 5u);
        EXPECT_EQ(seen_topics[0], "graph.node.put.0000000000000042");
        EXPECT_EQ(seen_topics[1], "graph.edge.put.KNOWS.0000000000000042");
        EXPECT_EQ(seen_topics[2], "graph.edge.del.KNOWS.0000000000000042");
        EXPECT_EQ(seen_topics[3], "graph.node.del.0000000000000042");
        EXPECT_EQ(seen_topics[4], "graph.kv.put.sys:test");

        ASSERT_EQ(wire_msgs.size(), 5u);
        using namespace morphe::literals;
        EXPECT_EQ(wire_msgs[0].first, "graph.node.put.0000000000000042");
        EXPECT_EQ(wire_msgs[0].second.try_get_i64(0, "v"_hk).value_or(0), 1);
        EXPECT_EQ(wire_msgs[0].second.try_get_str(0, "op"_hk).value_or(""), "node_put");
        EXPECT_EQ(wire_msgs[0].second.try_get_i64(0, "node_id"_hk).value_or(0), 0x42);

        EXPECT_EQ(wire_msgs[1].first, "graph.edge.put.KNOWS.0000000000000042");
        EXPECT_EQ(wire_msgs[1].second.try_get_str(0, "label"_hk).value_or(""), "KNOWS");
        EXPECT_DOUBLE_EQ(wire_msgs[1].second.try_get_f64(0, "weight"_hk).value_or(0.0), 1.5);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGWave3, ThreadPoolAndResolverAccessors) {
    const std::string dir = "/tmp/test_morphekvg_wave3_pool_resolver";
    std::filesystem::remove_all(dir);
    {
        Engine engine(dir, 7);
        EXPECT_EQ(engine.get_resolver().get_local_cluster_id(), 0u);
        engine.get_resolver().register_local_cluster("zoneA", 3);
        EXPECT_EQ(engine.get_resolver().get_local_cluster_id(), 3u);

        auto& pool = engine.get_thread_pool();
        EXPECT_GE(pool.size(), 1u);
        auto fut = pool.enqueue([](int a, int b) { return a + b; }, 19, 23);
        EXPECT_EQ(fut.get(), 42);

        std::atomic<int> sum{0};
        pool.parallel_for(0, 100, [&](size_t b, size_t e) {
            int local = 0;
            for (size_t i = b; i < e; ++i) local += static_cast<int>(i);
            sum.fetch_add(local, std::memory_order_relaxed);
        });
        EXPECT_EQ(sum.load(), 4950);
    }
    std::filesystem::remove_all(dir);
}

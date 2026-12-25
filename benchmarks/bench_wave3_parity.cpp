#include "morphekvg/engine.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

volatile uint64_t g_sink = 0;

std::string legacy_cdc_edge_topic(const std::string& label, uint64_t src_id) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(src_id));
    return "graph.edge.put." + label + "." + std::string(buf, 16);
}

} // namespace

int main() {
    using namespace morphekvg;

    std::cout << "============================================================================\n";
    std::cout << " MorpheKVG Wave 3 Graph Engine Parity Benchmark (vs Legacy C++ l3kvg)\n";
    std::cout << "============================================================================\n";

    // 1. CDC topic formatting (legacy snprintf vs Z3-verified Telos branchless)
    {
        constexpr size_t N = 500000;
        GraphCdcEvent ev;
        ev.op = GraphCdcOp::EDGE_PUT;
        ev.label = "CONTAINS";
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < N; ++i) {
            auto s = legacy_cdc_edge_topic(ev.label, i);
            g_sink += static_cast<uint8_t>(s[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        auto t2 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < N; ++i) {
            ev.src_id = i;
            auto s = CdcBus::format_topic(ev);
            g_sink += static_cast<uint8_t>(s[0]);
        }
        auto t3 = std::chrono::steady_clock::now();
        const double leg = std::chrono::duration<double, std::nano>(t1 - t0).count() / N;
        const double tel = std::chrono::duration<double, std::nano>(t3 - t2).count() / N;
        std::cout << std::left << std::setw(46) << "CdcBus::format_topic (EDGE_PUT)"
                  << "l3kvg=" << std::fixed << std::setprecision(2) << leg << " ns  "
                  << "Telos=" << tel << " ns  (" << (leg / tel) << "x)\n";
    }

    // 2. Engine::put_node & Engine::get_node (matches l3kvg bench_engine_core: 10k nodes)
    const std::string core_db = "/tmp/bench_morphekvg_wave3_core";
    std::filesystem::remove_all(core_db);
    {
        Settings settings;
        settings.node_cache_size_per_shard = 20000;
        settings.node_cache_shards = 16;
        Engine engine(core_db, 1, settings);

        constexpr int NUM_NODES = 10000;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_NODES; ++i) {
            engine.put_node(0x1000 + static_cast<uint64_t>(i),
                            "{\"n\":\"test\", \"v\":" + std::to_string(i) + "}");
        }
        auto t1 = std::chrono::steady_clock::now();
        const double put_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << std::left << std::setw(46) << "Engine::put_node (10k JSON nodes)"
                  << std::fixed << std::setprecision(0) << (NUM_NODES / put_sec)
                  << " nodes/s  (l3kvg baseline: 334,558/s)\n";

        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_NODES; ++i) {
            auto node = engine.get_node(0x1000 + static_cast<uint64_t>(i));
            g_sink += node->get_id();
        }
        auto t3 = std::chrono::steady_clock::now();
        const double get_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / NUM_NODES;
        std::cout << std::left << std::setw(46) << "Engine::get_node (10k nodes)"
                  << std::fixed << std::setprecision(3) << get_us
                  << " us/op    (l3kvg baseline: 0.643 us)\n";
    }
    std::filesystem::remove_all(core_db);

    // 3. Engine::add_edge (100k edges with BinaryEdgeWAL) + Engine::get_neighbors (1M hops)
    const std::string sub_db = "/tmp/bench_morphekvg_wave3_sub";
    std::filesystem::remove_all(sub_db);
    {
        Settings settings;
        settings.node_cache_size_per_shard = 20000;
        settings.node_cache_shards = 16;
        Engine engine(sub_db, 1, settings);

        constexpr uint64_t NUM_EDGES = 100000;
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < NUM_EDGES; ++i) {
            engine.add_edge(i, "CONTAINS", 1.0, i + 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double ingest_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << std::left << std::setw(46) << "Engine::add_edge (100k edges + WAL)"
                  << std::fixed << std::setprecision(0) << (NUM_EDGES / ingest_sec)
                  << " edges/s  (l3kvg baseline: 170,380/s)\n";

        constexpr uint64_t NUM_HOPS = 1000000;
        auto t2 = std::chrono::steady_clock::now();
        for (uint64_t iter = 0; iter < NUM_HOPS; ++iter) {
            const uint64_t id = (iter & 1) ? 43 : 42;
            auto nbrs = engine.get_node(id)->get_neighbors("CONTAINS");
            g_sink += nbrs.size();
        }
        auto t3 = std::chrono::steady_clock::now();
        const double hop_ns = std::chrono::duration<double, std::nano>(t3 - t2).count() / NUM_HOPS;
        std::cout << std::left << std::setw(46) << "Engine::get_neighbors (1M alternating hops)"
                  << std::fixed << std::setprecision(2) << hop_ns
                  << " ns/hop   (l3kvg baseline: 119.78 ns)\n";
    }
    std::filesystem::remove_all(sub_db);

    std::cout << "============================================================================\n";
    return 0;
}

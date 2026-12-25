#include "morphekvg/adjacency_store.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/simd_filter.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

volatile uint64_t g_sink = 0;

// Exact copy of legacy l3kvg::PropertyIndex::encode_sortable_double (snprintf path)
std::string legacy_encode_sortable_double(double value) {
    if (value == 0.0) value = 0.0;
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if (bits & (1ULL << 63)) {
        bits = ~bits;
    } else {
        bits ^= (1ULL << 63);
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(bits));
    return std::string(buf, 16);
}

template <typename Fn>
double bench_ns(size_t iters, Fn&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < iters; ++i) fn(i);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters);
}

} // namespace

int main() {
    using namespace morphekvg;

    std::cout << "============================================================================\n";
    std::cout << " MorpheKVG Wave 2 Bifurcated Substrate Parity Benchmark (Telos 1.0.0 GA)\n";
    std::cout << "============================================================================\n";

    // 1. PropertyIndex::encode_sortable_double (Legacy snprintf vs Telos branchless)
    {
        constexpr size_t N = 500000;
        const double leg = bench_ns(N, [](size_t i) {
            auto s = legacy_encode_sortable_double(static_cast<double>(i) * 0.125 - 1000.0);
            g_sink += static_cast<uint8_t>(s[0]);
        });
        const double tel = bench_ns(N, [](size_t i) {
            auto s = PropertyIndex::encode_sortable_double(static_cast<double>(i) * 0.125 - 1000.0);
            g_sink += static_cast<uint8_t>(s[0]);
        });
        std::cout << std::left << std::setw(46) << "PropertyIndex::encode_sortable_double"
                  << "l3kvg=" << std::fixed << std::setprecision(2) << leg << " ns  "
                  << "Telos=" << tel << " ns  (" << (leg / tel) << "x)\n";
    }

    // 2. AdjacencyStore 100k edges ingestion + raw hop latency
    AdjacencyStore adj;
    constexpr uint64_t NUM_EDGES = 100000;
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < NUM_EDGES; ++i) {
        adj.add_edge(i, i + 1, 1, 1.0f);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ingest_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::left << std::setw(46) << "AdjacencyStore ingest (100k edges)"
              << std::fixed << std::setprecision(0) << (NUM_EDGES / ingest_sec)
              << " edges/sec\n";

    constexpr size_t NUM_HOPS = 1000000;
    const double vis_alt = bench_ns(NUM_HOPS, [&](size_t i) {
        const uint64_t id = (i & 1) ? 43 : 42;
        uint64_t c = 0;
        adj.for_each_outgoing_edge(id, [&](const PackedEdge& e) { c += e.is_active(); });
        g_sink += c;
    });
    const double span_alt = bench_ns(NUM_HOPS, [&](size_t i) {
        const uint64_t id = (i & 1) ? 43 : 42;
        g_sink += adj.get_outgoing_edges(id).size();
    });
    const double vis_100k = bench_ns(NUM_HOPS, [&](size_t i) {
        const uint64_t id = (i % 99999) + 1;
        uint64_t c = 0;
        adj.for_each_outgoing_edge(id, [&](const PackedEdge& e) { c += e.is_active(); });
        g_sink += c;
    });
    const double span_100k = bench_ns(NUM_HOPS, [&](size_t i) {
        const uint64_t id = (i % 99999) + 1;
        g_sink += adj.get_outgoing_edges(id).size();
    });

    std::cout << std::left << std::setw(46) << "Raw hop visitor (alternating IDs)"
              << std::fixed << std::setprecision(2) << vis_alt << " ns/hop  (l3kvg baseline: 17.24 ns)\n";
    std::cout << std::left << std::setw(46) << "Raw hop span (alternating IDs)"
              << std::fixed << std::setprecision(2) << span_alt << " ns/hop  (l3kvg baseline: 20.35 ns)\n";
    std::cout << std::left << std::setw(46) << "Raw hop visitor (100k nodes)"
              << std::fixed << std::setprecision(2) << vis_100k << " ns/hop  (l3kvg baseline: 89.73 ns)\n";
    std::cout << std::left << std::setw(46) << "Raw hop span (100k nodes)"
              << std::fixed << std::setprecision(2) << span_100k << " ns/hop  (l3kvg baseline: 160.09 ns)\n";

    // 3. SIMD Filter (1,000 edges, alternating labels)
    constexpr uint64_t SIMD_NODE = 9999999;
    for (uint64_t i = 0; i < 1000; ++i) {
        adj.add_edge(SIMD_NODE, 10000000 + i, (i % 2 == 0) ? 1 : 2, static_cast<float>(i) * 0.1f);
    }
    auto snap = adj.get_outgoing_edges_snapshot(SIMD_NODE);
    constexpr size_t FILTER_ITERS = 100000;
    const double simd_count_ns = bench_ns(FILTER_ITERS, [&](size_t) {
        g_sink += SIMDFilter::count_matching_edges(snap, 1, 50.0f);
    });
    std::vector<uint64_t> matches;
    matches.reserve(500);
    const double simd_mat_ns = bench_ns(FILTER_ITERS, [&](size_t) {
        matches.clear();
        SIMDFilter::filter_edges(snap, 1, 50.0f, matches);
        g_sink += matches.size();
    });
    const double store_filter_ns = bench_ns(FILTER_ITERS, [&](size_t) {
        matches.clear();
        adj.filter_outgoing_edges(SIMD_NODE, 1, 50.0f, matches);
        g_sink += matches.size();
    });
    std::cout << std::left << std::setw(46) << "SIMDFilter count (1,000 edges)"
              << std::fixed << std::setprecision(2) << simd_count_ns << " ns      (l3kvg baseline: 528.58 ns)\n";
    std::cout << std::left << std::setw(46) << "SIMDFilter materialize (1,000 edges)"
              << std::fixed << std::setprecision(2) << simd_mat_ns << " ns     (l3kvg baseline: 1054.26 ns)\n";
    std::cout << std::left << std::setw(46) << "AdjacencyStore::filter_outgoing (1k edges)"
              << std::fixed << std::setprecision(2) << store_filter_ns << " ns\n";

    // 4. High-fanout chained page traversal (600 edges across 4 AdjacencyPages)
    constexpr uint64_t SUPER_NODE = 8888888;
    for (uint64_t i = 0; i < 600; ++i) {
        adj.add_edge(SUPER_NODE, 20000000 + i, 3, 1.0f);
    }
    constexpr size_t SUPER_ITERS = 10000;
    const double super_vis_ns = bench_ns(SUPER_ITERS, [&](size_t) {
        uint64_t c = 0;
        adj.for_each_outgoing_edge(SUPER_NODE, [&](const PackedEdge& e) { c += e.is_active(); });
        g_sink += c;
    });
    const double super_snap_ns = bench_ns(SUPER_ITERS, [&](size_t) {
        auto s = adj.get_outgoing_edges_snapshot(SUPER_NODE);
        g_sink += s.size();
    });
    std::cout << std::left << std::setw(46) << "High-fanout 600-edge direct visitor"
              << std::fixed << std::setprecision(2) << super_vis_ns << " ns      (l3kvg baseline: 470.87 ns)\n";
    std::cout << std::left << std::setw(46) << "High-fanout 600-edge snapshot"
              << std::fixed << std::setprecision(2) << super_snap_ns << " ns      (l3kvg baseline: 674.25 ns)\n";
    std::cout << "============================================================================\n";
    return 0;
}

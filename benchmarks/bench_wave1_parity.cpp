#include "morphekvg/morphekvg.hpp"

// Legacy C++ l3kvg headers for head-to-head parity comparison
#include "L3KVG/FederationID.hpp"
#include "L3KVG/KeyBuilder.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

template <typename Fn>
double measure_ns(int iters, Fn&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn(i);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
}

void print_row(const char* name, double cpp_ns, double telos_ns) {
    std::cout << std::left << std::setw(42) << name
              << std::right << std::setw(10) << std::fixed << std::setprecision(2) << cpp_ns << " ns"
              << std::setw(12) << telos_ns << " ns"
              << std::setw(10) << std::setprecision(2) << (cpp_ns / telos_ns) << "x\n";
}

} // namespace

int main() {
    volatile uint64_t sink = 0;
    constexpr int kIters = 1000000;

    std::cout << "============================================================================\n";
    std::cout << " MorpheKVG Wave 1 Parity Benchmark: Legacy C++ (l3kvg) vs Telos 1.0.0 GA\n";
    std::cout << "============================================================================\n";
    std::cout << std::left << std::setw(42) << "Workload"
              << std::right << std::setw(13) << "l3kvg C++"
              << std::setw(15) << "MorpheKVG Telos"
              << std::setw(11) << "Speedup\n";
    std::cout << "----------------------------------------------------------------------------\n";

    // 1. KeyBuilder::node_key (snprintf vs branchless Telos hex)
    {
        double cpp = measure_ns(kIters, [&](int i) {
            auto sv = l3kvg::KeyBuilder::node_key(0x0123456789000000ULL + i);
            sink += static_cast<uint8_t>(sv.back());
        });
        double telos = measure_ns(kIters, [&](int i) {
            auto sv = morphekvg::KeyBuilder::node_key(0x0123456789000000ULL + i);
            sink += static_cast<uint8_t>(sv.back());
        });
        print_row("KeyBuilder::node_key", cpp, telos);
    }

    // 2. KeyBuilder::edge_prefix
    {
        double cpp = measure_ns(kIters, [&](int i) {
            auto sv = l3kvg::KeyBuilder::edge_prefix(0x100000ULL + i, "FOLLOWS");
            sink += sv.size();
        });
        double telos = measure_ns(kIters, [&](int i) {
            auto sv = morphekvg::KeyBuilder::edge_prefix(0x100000ULL + i, "FOLLOWS");
            sink += sv.size();
        });
        print_row("KeyBuilder::edge_prefix", cpp, telos);
    }

    // 3. KeyBuilder::edge_in_key
    {
        double cpp = measure_ns(kIters, [&](int i) {
            auto sv = l3kvg::KeyBuilder::edge_in_key(0x200000ULL + i, "KNOWS", 0x100000ULL + i);
            sink += sv.size();
        });
        double telos = measure_ns(kIters, [&](int i) {
            auto sv = morphekvg::KeyBuilder::edge_in_key(0x200000ULL + i, "KNOWS", 0x100000ULL + i);
            sink += sv.size();
        });
        print_row("KeyBuilder::edge_in_key", cpp, telos);
    }

    // 4. KeyBuilder::meta_key
    {
        const std::string k = "n:{0123456789abcdef}";
        double cpp = measure_ns(kIters, [&](int) {
            auto sv = l3kvg::KeyBuilder::meta_key(k);
            sink += sv.size();
        });
        double telos = measure_ns(kIters, [&](int) {
            auto sv = morphekvg::KeyBuilder::meta_key(k);
            sink += sv.size();
        });
        print_row("KeyBuilder::meta_key", cpp, telos);
    }

    // 5. FederationID pack + unpack
    {
        double cpp = measure_ns(kIters, [&](int i) {
            uint64_t p = l3kvg::FederationID::pack(static_cast<uint16_t>(i), 0x123456789ULL + i);
            sink += l3kvg::FederationID::get_cluster(p) + l3kvg::FederationID::get_local_hash(p);
        });
        double telos = measure_ns(kIters, [&](int i) {
            uint64_t p = morphekvg::FederationID::pack(static_cast<uint16_t>(i), 0x123456789ULL + i);
            sink += morphekvg::FederationID::get_cluster(p) + morphekvg::FederationID::get_local_hash(p);
        });
        print_row("FederationID pack+unpack", cpp, telos);
    }

    std::cout << "============================================================================\n";
    return static_cast<int>(sink & 0);
}

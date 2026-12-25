#include "morphekvg/cypher.hpp"
#include "morphekvg/query.hpp"
#include "morphekvg/shard_pushdown.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
volatile uint64_t g_sink = 0;
} // namespace

int main() {
    using namespace morphekvg;

    std::cout << "============================================================================\n";
    std::cout << " MorpheKVG Wave 4 Query & Cypher Parity Benchmark (vs Legacy C++ l3kvg)\n";
    std::cout << "============================================================================\n";

    // Measure: iRODS OBJ_STAT Branching Join Qualification (exact match to l3kvg bench_bifurcated_substrate)
    // 100 collections, 1,000 data objects, 1,000 replicas -> 10,000 branching joins
    const std::string dir = "/tmp/bench_morphekvg_wave4_irods";
    std::filesystem::remove_all(dir);
    {
        Settings settings;
        settings.node_cache_size_per_shard = 20000;
        settings.node_cache_shards = 16;
        Engine engine(dir, 1, settings);

        constexpr int NUM_COLLS = 100;
        constexpr int NUM_DOCS = 1000;
        std::vector<uint64_t> coll_ids;
        coll_ids.reserve(NUM_COLLS);
        for (int i = 0; i < NUM_COLLS; ++i) {
            const uint64_t cid = 0xC0000000ULL + static_cast<uint64_t>(i);
            morphe::Buffer buf;
            buf.init_object();
            buf.set_str(0, "n", "/tempZone/home/coll" + std::to_string(i));
            buf.set_str(0, "t", "collection");
            engine.put_node(cid, std::string(reinterpret_cast<const char*>(buf.data()), buf.size()));
            coll_ids.push_back(cid);
        }

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> coll_dist(0, NUM_COLLS - 1);
        std::vector<uint64_t> data_ids;
        data_ids.reserve(NUM_DOCS);
        for (int i = 0; i < NUM_DOCS; ++i) {
            const uint64_t did = 0xD0000000ULL + static_cast<uint64_t>(i);
            morphe::Buffer buf;
            buf.init_object();
            buf.set_str(0, "n", "file" + std::to_string(i));
            buf.set_str(0, "t", "data_object");
            engine.put_node(did, std::string(reinterpret_cast<const char*>(buf.data()), buf.size()));
            data_ids.push_back(did);

            engine.add_edge(coll_ids[static_cast<size_t>(coll_dist(rng))], "CONTAINS", 1.0, did);

            const uint64_t rid = 0xE0000000ULL + static_cast<uint64_t>(i);
            morphe::Buffer rbuf;
            rbuf.init_object();
            rbuf.set_str(0, "t", "replica");
            rbuf.set_i64(0, "rn", 0);
            engine.put_node(rid, std::string(reinterpret_cast<const char*>(rbuf.data()), rbuf.size()));
            engine.add_edge(did, "HAS_REPLICA", 1.0, rid);
        }

        constexpr int NUM_JOINS = 10000;
        int failures = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_JOINS; ++i) {
            const uint64_t did = data_ids[static_cast<size_t>(i % NUM_DOCS)];
            Query q(&engine);
            auto res = q.match_id(did, "DataObject")
                        .out("HAS_REPLICA").as("Replica")
                        .from("DataObject").in("CONTAINS").as("Collection")
                        .return_("DataObject", "n")
                        .return_("Replica", "rn")
                        .return_("Collection", "n")
                        .execute();
            if (res.empty()) ++failures;
            else g_sink += res[0].projected_values[0].size();
        }
        auto t1 = std::chrono::steady_clock::now();
        const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / NUM_JOINS;
        std::cout << std::left << std::setw(46) << "iRODS OBJ_STAT branching join (10k)"
                  << std::fixed << std::setprecision(2) << avg_us
                  << " us/join (failures=" << failures << ", l3kvg baseline: 7.80 us)\n";

        // Also flat-row mode
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_JOINS; ++i) {
            const uint64_t did = data_ids[static_cast<size_t>(i % NUM_DOCS)];
            Query q(&engine);
            auto res = q.match_id(did, "DataObject")
                        .set_flat_rows(true)
                        .out("HAS_REPLICA").as("Replica")
                        .from("DataObject").in("CONTAINS").as("Collection")
                        .return_("DataObject", "n")
                        .return_("Replica", "rn")
                        .return_("Collection", "n")
                        .execute();
            if (!res.empty()) g_sink += res[0].projected_values[0].size();
        }
        auto t3 = std::chrono::steady_clock::now();
        const double flat_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / NUM_JOINS;
        std::cout << std::left << std::setw(46) << "iRODS OBJ_STAT branching join (flat_rows)"
                  << std::fixed << std::setprecision(2) << flat_us
                  << " us/join\n";
    }
    std::filesystem::remove_all(dir);

    std::cout << "============================================================================\n";
    return 0;
}

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef BENCH_LEGACY_CPP
#include "L3KVG/Engine.hpp"
#include "L3KVG/Node.hpp"
#include "L3KVG/Query.hpp"
#include "buffer.hpp"
#include "engine/store.hpp"
#include "json.hpp"
namespace stack_buf = lite3cpp;
namespace stack_json = lite3cpp::lite3_json;
namespace stack_kv = l3kv;
namespace stack_kvg = l3kvg;
static constexpr const char* kStackTag = "LEGACY_CPP";
#else
#include "morphe/morphe.hpp"
#include "morphekv/store.hpp"
#include "morphekvg/engine.hpp"
#include "morphekvg/query.hpp"
namespace stack_buf = morphe;
namespace stack_json = morphe::json;
namespace stack_kv = morphekv;
namespace stack_kvg = morphekvg;
static constexpr const char* kStackTag = "TELOS";
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct PhaseStats {
    std::string name;
    double wall_ms = 0.0;
    uint64_t ops = 0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    uint64_t checksum = 0;
};

static void emit_phase(const PhaseStats& s) {
    const double ns_per_op = (s.ops > 0) ? (s.wall_ms * 1e6 / static_cast<double>(s.ops)) : 0.0;
    std::cout << "PHASE|" << kStackTag << "|" << s.name << "|"
              << std::fixed << std::setprecision(3) << s.wall_ms << "|"
              << s.ops << "|" << std::setprecision(2) << ns_per_op << "|"
              << std::setprecision(3) << s.p50_us << "|" << s.p99_us << "|"
              << (s.checksum & 0xffffffffULL) << "\n";
}

static void compute_percentiles(std::vector<double>& samples_us, double& p50, double& p99) {
    if (samples_us.empty()) { p50 = 0.0; p99 = 0.0; return; }
    std::sort(samples_us.begin(), samples_us.end());
    p50 = samples_us[samples_us.size() / 2];
    p99 = samples_us[static_cast<size_t>((samples_us.size() - 1) * 0.99)];
}

} // namespace

int main() {
    std::vector<PhaseStats> phases;
    const auto grand_t0 = Clock::now();

    // =========================================================================
    // PHASE 1: Morphe / lite3-cpp Zero-Copy Document Serialization & RMW
    // =========================================================================
    {
        constexpr int kKeys = 10000;
        std::vector<std::string> keys;
        std::vector<std::string> vals;
        keys.reserve(kKeys);
        vals.reserve(kKeys);
        for (int i = 0; i < kKeys; ++i) {
            keys.push_back("k_" + std::to_string(i));
            vals.push_back("val_" + std::to_string(i));
        }

        const std::string rec_json =
            R"({"id":"obj_0001","owner":"alice","group":"hipaa_phi","size":1048576,"checksum":"a94a8fe5ccb19ba61c4c0873d391e987","replicas":3,"tier":"hot","active":true})";

        auto t0 = Clock::now();
        uint64_t chk = 0;

        // 1a. B-tree build (10k i64 keys)
        stack_buf::Buffer buf;
        buf.reserve(4 * 1024 * 1024);
        buf.init_object();
        for (int i = 0; i < kKeys; ++i) {
            buf.set_i64(0, keys[i], i);
        }
        chk += buf.size();

        // 1b. 100k zero-copy lookups
        auto view = buf.view();
        for (int r = 0; r < 10; ++r) {
            for (int i = 0; i < kKeys; ++i) {
                auto v = view.try_get_i64(0, keys[i]);
                if (v) chk += static_cast<uint64_t>(*v);
            }
        }

        // 1c. 50k metadata document RMW ops
        stack_buf::Buffer doc = stack_json::from_json_string(rec_json);
        for (int i = 0; i < 50000; ++i) {
            auto dv = doc.view();
            auto sz = dv.try_get_i64(0, "size");
            auto rep = dv.try_get_i64(0, "replicas");
            auto own = dv.try_get_str(0, "owner");
            chk += (sz ? *sz : 0) + (rep ? *rep : 0) + (own ? own->size() : 0);
            if ((i & 3) == 0) {
                doc.set_i64(0, "size", (sz ? *sz : 0) + 1);
            }
        }

        // 1d. 100x 500-field JSON parse + serialize roundtrip
        stack_buf::Buffer jsrc;
        jsrc.init_object();
        for (int i = 0; i < 500; ++i) jsrc.set_str(0, keys[i], vals[i]);
        std::string jtext = stack_json::to_json_string(jsrc, 0);
        for (int r = 0; r < 100; ++r) {
            auto b = stack_json::from_json_string(jtext);
            auto s = stack_json::to_json_string(b, 0);
            chk += s.size();
        }

        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        phases.push_back({"1_morphe_doc_mix", ms, 160200, 0.0, 0.0, chk});
    }

    // =========================================================================
    // PHASE 2: MorpheKV / L3KV Persistent Store (Put + Get + Scan + WAL Recover)
    // =========================================================================
    const std::string kv_wal = std::string("/tmp/bench_stack_kv_") + kStackTag + ".wal";
    std::filesystem::remove(kv_wal);
    {
        const std::string payload =
            R"({"age": 25, "name": "John Doe", "active": true, "score": 98.5})";
        constexpr int kPuts = 10000;

        {
            stack_kv::Engine db(kv_wal, 1);

            // 2a. 10k persistent JSON puts (WAL + BTree + Merkle)
            auto t0 = Clock::now();
            for (int i = 0; i < kPuts; ++i) {
                std::string prefix = (i < 200) ? "tenant:alpha:k" : "tenant:beta:k";
                db.put(prefix + std::to_string(i), payload);
            }
            db.wait_all_shards();
            auto t1 = Clock::now();
            double put_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            phases.push_back({"2a_kv_put_10k", put_ms, kPuts, 0.0, 0.0, db.get_merkle_root_hash()});

            // 2b. 100k zero-copy get_view hits (with per-100-op sample percentiles)
            std::vector<double> lat_us;
            lat_us.reserve(1000);
            uint64_t hits = 0;
            auto g0 = Clock::now();
            for (int r = 0; r < 10; ++r) {
                for (int i = 0; i < kPuts; ++i) {
                    const std::string k = ((i < 200) ? "tenant:alpha:k" : "tenant:beta:k") + std::to_string(i);
                    const bool sample = ((i % 100) == 0);
                    auto s0 = sample ? Clock::now() : Clock::time_point{};
                    auto b = db.get_view(k);
                    if (sample) {
                        auto s1 = Clock::now();
                        lat_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
                    }
                    if (b) ++hits;
                }
            }
            auto g1 = Clock::now();
            double get_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
            double p50 = 0.0, p99 = 0.0;
            compute_percentiles(lat_us, p50, p99);
            phases.push_back({"2b_kv_get_100k", get_ms, hits, p50, p99, hits});

            // 2c. 500 prefix scans across shards (limit 100)
            std::vector<double> scan_us;
            scan_us.reserve(500);
            uint64_t scanned = 0;
            auto sc0 = Clock::now();
            for (int s = 0; s < 500; ++s) {
                auto a0 = Clock::now();
                auto ks = db.scan_prefix_kv("tenant:alpha:", "", 100);
                auto a1 = Clock::now();
                scan_us.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());
                scanned += ks.size();
            }
            auto sc1 = Clock::now();
            double scan_ms = std::chrono::duration<double, std::milli>(sc1 - sc0).count();
            compute_percentiles(scan_us, p50, p99);
            phases.push_back({"2c_kv_prefix_scan_500", scan_ms, 500, p50, p99, scanned});
        }

        // 2d. Crash recovery (reopen fresh Engine from 10k-record WAL)
        {
            auto r0 = Clock::now();
            stack_kv::Engine recovered(kv_wal, 1);
            recovered.wait_all_shards();
            auto r1 = Clock::now();
            double rec_ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
            auto probe = recovered.get_view("tenant:alpha:k42");
            uint64_t chk = (probe ? 1ULL : 0ULL) ^ recovered.get_merkle_root_hash();
            phases.push_back({"2d_kv_wal_recover_10k", rec_ms, kPuts, 0.0, 0.0, chk});
        }
    }
    std::filesystem::remove(kv_wal);

    // =========================================================================
    // PHASE 3 & 4: MorpheKVG / l3kvg Graph Ingest + Lookups + Branching Joins
    // =========================================================================
    const std::string graph_db = std::string("/tmp/bench_stack_graph_") + kStackTag + ".db";
    std::filesystem::remove_all(graph_db);
    {
        stack_kvg::Settings settings;
#ifdef BENCH_LEGACY_CPP
        stack_kvg::Engine engine(graph_db, 1, nullptr, 4, settings);
#else
        stack_kvg::Engine engine(graph_db, 1, settings);
#endif

        constexpr int kColls = 100;
        constexpr int kObjs = 2000;
        std::vector<uint64_t> coll_ids;
        std::vector<uint64_t> data_ids;
        coll_ids.reserve(kColls);
        data_ids.reserve(kObjs);

        // 3a. Graph ingest: 4,100 nodes + 4,000 typed edges
        auto s0 = Clock::now();
        for (int i = 0; i < kColls; ++i) {
            uint64_t cid = 0xC0000000ULL + static_cast<uint64_t>(i);
            stack_buf::Buffer buf;
            buf.init_object();
            buf.set_str(0, "n", "/tempZone/home/coll" + std::to_string(i));
            buf.set_str(0, "t", "collection");
            engine.put_node(cid, buf.move_to_string());
            coll_ids.push_back(cid);
        }

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> coll_dist(0, kColls - 1);

        for (int i = 0; i < kObjs; ++i) {
            uint64_t did = 0xD0000000ULL + static_cast<uint64_t>(i);
            stack_buf::Buffer buf;
            buf.init_object();
            buf.set_str(0, "n", "file" + std::to_string(i));
            buf.set_str(0, "t", "data_object");
            engine.put_node(did, buf.move_to_string());
            data_ids.push_back(did);

            uint64_t cid = coll_ids[static_cast<size_t>(coll_dist(rng))];
            engine.add_edge(cid, "CONTAINS", 1.0, did);

            uint64_t rid = 0xE0000000ULL + static_cast<uint64_t>(i);
            stack_buf::Buffer rbuf;
            rbuf.init_object();
            rbuf.set_str(0, "t", "replica");
            rbuf.set_i64(0, "rn", i % 3);
            engine.put_node(rid, rbuf.move_to_string());
            engine.add_edge(did, "HAS_REPLICA", 1.0, rid);
        }
        auto s1 = Clock::now();
        double seed_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        phases.push_back({"3a_graph_ingest_8100", seed_ms, kColls + kObjs * 4, 0.0, 0.0, static_cast<uint64_t>(kObjs)});

        // 3b. 20k get_node lookups
        std::vector<double> gn_us;
        gn_us.reserve(2000);
        uint64_t found = 0;
        auto gn0 = Clock::now();
        for (int r = 0; r < 10; ++r) {
            for (int i = 0; i < kObjs; ++i) {
                const bool sample = ((i % 10) == 0);
                auto a0 = sample ? Clock::now() : Clock::time_point{};
                auto n = engine.get_node(data_ids[static_cast<size_t>(i)]);
                if (sample) {
                    auto a1 = Clock::now();
                    gn_us.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());
                }
                if (n) ++found;
            }
        }
        auto gn1 = Clock::now();
        double gn_ms = std::chrono::duration<double, std::milli>(gn1 - gn0).count();
        double p50 = 0.0, p99 = 0.0;
        compute_percentiles(gn_us, p50, p99);
        phases.push_back({"3b_graph_get_node_20k", gn_ms, found, p50, p99, found});

        // 4a. 5,000 iRODS OBJ_STAT 2-hop branching joins
        constexpr int kJoins = 5000;
        std::vector<double> j_us;
        j_us.reserve(kJoins);
        uint64_t rows = 0;
        auto q0 = Clock::now();
        for (int i = 0; i < kJoins; ++i) {
            uint64_t did = data_ids[static_cast<size_t>(i % kObjs)];
            auto a0 = Clock::now();
            stack_kvg::Query q(&engine);
            q.match_id(did, "DataObject")
             .out("HAS_REPLICA").as("Replica")
             .from("DataObject").in("CONTAINS").as("Collection")
             .return_("DataObject", "n")
             .return_("Replica", "rn")
             .return_("Collection", "n");
            auto res = q.execute();
            auto a1 = Clock::now();
            j_us.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());
            rows += res.size();
        }
        auto q1 = Clock::now();
        double q_ms = std::chrono::duration<double, std::milli>(q1 - q0).count();
        compute_percentiles(j_us, p50, p99);
        phases.push_back({"4a_graph_obj_stat_5k", q_ms, kJoins, p50, p99, rows});
    }
    std::filesystem::remove_all(graph_db);

    const auto grand_t1 = Clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(grand_t1 - grand_t0).count();

    uint64_t total_chk = 0;
    for (const auto& p : phases) {
        emit_phase(p);
        total_chk ^= p.checksum;
    }
    std::cout << "TOTAL|" << kStackTag << "|" << std::fixed << std::setprecision(3)
              << total_ms << "|" << (total_chk & 0xffffffffULL) << "\n";
    return 0;
}

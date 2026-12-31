#include "morphekvg/engine.hpp"
#include "morphekvg/remote_client.hpp"
#include "morphekvg/rpc_server.hpp"

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
#include "morphekvg/dendron_query.hpp"
#endif

#include <gtest/gtest.h>
#include <zmq.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <poll.h>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace morphekvg;
using namespace morphe::literals;

namespace {

struct TempDirGuard {
    std::string path;

    explicit TempDirGuard(std::string_view label) {
        static std::atomic<uint64_t> s_seq{0};
        const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
        path = "/tmp/test_morphekvg_rpc_sc_" + std::string(label) + "_" +
               std::to_string(static_cast<long long>(::getpid())) + "_" + std::to_string(seq);
        std::filesystem::remove_all(path);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::span<const std::byte> buf_as_bytes(const morphe::Buffer& b) noexcept {
    return {reinterpret_cast<const std::byte*>(b.data()), b.size()};
}

std::vector<std::vector<std::string>> read_flat_rows(morphe::BufferView bv) {
    std::vector<std::vector<std::string>> out;
    auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
    EXPECT_TRUE(rows_ofs.has_value());
    if (!rows_ofs) return out;
    const uint32_t nrows = bv.arr_size(*rows_ofs);
    out.reserve(nrows);
    for (uint32_t i = 0; i < nrows; ++i) {
        auto row_ofs = bv.arr_try_get_arr(*rows_ofs, i);
        EXPECT_TRUE(row_ofs.has_value());
        if (!row_ofs) continue;
        const uint32_t ncols = bv.arr_size(*row_ofs);
        std::vector<std::string> row;
        row.reserve(ncols);
        for (uint32_t c = 0; c < ncols; ++c) {
            auto s = bv.arr_try_get_str(*row_ofs, c);
            EXPECT_TRUE(s.has_value());
            row.emplace_back(s ? std::string(*s) : std::string{});
        }
        out.push_back(std::move(row));
    }
    return out;
}

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
morphe::Buffer build_dendron_predicate_and_lens_envelope(const std::vector<uint64_t>& ids) {
    // Predicate: score >= 50
    auto row_schema = morphekvg_row_schema();
    const auto rop = [&](std::string_view name) { return *row_schema->find_op(name); };

    dendron::AstBuilder pb;
    pb.set_schema_fingerprint(row_schema->fingerprint());
    const auto f_score = pb.node(rop("morphekvg.row.field"), dendron::NodeCategory::Expr)
                             .attr("name", dendron::Value::from_string_view("score"))
                             .build();
    const auto lit_50 = pb.node(rop("core.literal.i64"), dendron::NodeCategory::Expr)
                            .attr("value", dendron::Value::from_i64(50))
                            .build();
    const auto cmp_gte = pb.node(rop("core.cmp.gte"), dendron::NodeCategory::Expr)
                             .child(f_score)
                             .child(lit_50)
                             .build();
    pb.add_root(cmp_gte);

    morphe::Buffer pred_buf;
    EXPECT_TRUE(dendron::encode_lite3(pb.build_mutable(), *row_schema, pred_buf).ok());

    // Lens: copy_all; drop("secret"); set("viewer", ctx_get("actor"))
    auto lens_schema = dendron::default_lens_schema();
    const auto lop = [&](std::string_view name) { return *lens_schema->find_op(name); };

    dendron::AstBuilder lb;
    lb.set_schema_fingerprint(lens_schema->fingerprint());
    const auto st_copy = lb.node(lop("lite3.lens.copy_all"), dendron::NodeCategory::Stmt).build();
    const auto st_drop = lb.node(lop("lite3.lens.drop"), dendron::NodeCategory::Stmt)
                             .attr("key", dendron::Value::from_string_view("secret"))
                             .build();
    const auto ex_ctx = lb.node(lop("lite3.lens.ctx_get"), dendron::NodeCategory::Expr)
                            .attr("path", dendron::Value::from_string_view("actor"))
                            .build();
    const auto st_set = lb.node(lop("lite3.lens.set"), dendron::NodeCategory::Stmt)
                            .attr("key", dendron::Value::from_string_view("viewer"))
                            .child(ex_ctx)
                            .build();
    const auto seq_root = lb.node(lop("core.control.seq"), dendron::NodeCategory::Stmt)
                              .child(st_copy)
                              .child(st_drop)
                              .child(st_set)
                              .build();
    lb.add_root(seq_root);

    morphe::Buffer lens_buf;
    EXPECT_TRUE(dendron::encode_lite3(lb.build_mutable(), *lens_schema, lens_buf).ok());

    morphe::Buffer ctx_buf;
    ctx_buf.init_object();
    ctx_buf.set_str(0, "actor"_hk, "rpc-client");

    morphe::Buffer env;
    env.init_object();
    const size_t seed_ofs = env.set_obj(0, "seed"_hk);
    env.set_str(seed_ofs, "type"_hk, "nodes");
    const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
    for (uint64_t id : ids) {
        env.arr_append_i64(ids_ofs, static_cast<int64_t>(id));
    }

    env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(pred_buf));
    env.set_bytes(0, "lens_l3"_hk, buf_as_bytes(lens_buf));
    env.set_bytes(0, "ctx_l3"_hk, buf_as_bytes(ctx_buf));

    const size_t proj_ofs = env.set_arr(0, "projections"_hk);
    {
        const size_t p0 = env.arr_append_obj(proj_ofs);
        env.set_str(p0, "prop"_hk, "name");
        const size_t p1 = env.arr_append_obj(proj_ofs);
        env.set_str(p1, "prop"_hk, "viewer");
        const size_t p2 = env.arr_append_obj(proj_ofs);
        env.set_str(p2, "prop"_hk, "secret");
    }
    const size_t sorts_ofs = env.set_arr(0, "sorts"_hk);
    {
        const size_t s0 = env.arr_append_obj(sorts_ofs);
        env.set_str(s0, "prop"_hk, "name");
        env.set_bool(s0, "asc"_hk, true);
    }
    return env;
}
#endif

struct ServerProcessGuard {
    pid_t pid = -1;
    int stdout_fd = -1;
    std::string endpoint;

    bool start(const std::string& bin_path, const std::string& db_dir, uint32_t cluster_id = 1) {
        int pipefd[2]{-1, -1};
        if (::pipe(pipefd) != 0) return false;

        const std::string cid_str = std::to_string(cluster_id);

        pid_t child = ::fork();
        if (child < 0) {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            return false;
        }
        if (child == 0) {
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);

            char* const args[] = {
                const_cast<char*>(bin_path.c_str()),
                const_cast<char*>("--db"),
                const_cast<char*>(db_dir.c_str()),
                const_cast<char*>("--bind"),
                const_cast<char*>("tcp://127.0.0.1:0"),
                const_cast<char*>("--cluster-id"),
                const_cast<char*>(cid_str.c_str()),
                const_cast<char*>("--threads"),
                const_cast<char*>("4"),
                nullptr,
            };
            ::execv(bin_path.c_str(), args);
            ::_exit(127);
        }

        ::close(pipefd[1]);
        pid = child;
        stdout_fd = pipefd[0];

        // Read lines from child stdout until "[morphekvg_server] listening on <ep> ..."
        std::string buf;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            struct pollfd pfd{stdout_fd, POLLIN, 0};
            const int rc = ::poll(&pfd, 1, 100);
            if (rc > 0 && (pfd.revents & POLLIN)) {
                char chunk[512];
                const ssize_t n = ::read(stdout_fd, chunk, sizeof(chunk));
                if (n <= 0) break;
                buf.append(chunk, static_cast<size_t>(n));
                const std::string marker = "listening on ";
                const size_t pos = buf.find(marker);
                if (pos != std::string::npos) {
                    const size_t ep_start = pos + marker.size();
                    const size_t ep_end = buf.find_first_of(" \r\n", ep_start);
                    if (ep_end != std::string::npos) {
                        endpoint = buf.substr(ep_start, ep_end - ep_start);
                        return !endpoint.empty();
                    }
                }
            } else if (rc > 0 && (pfd.revents & (POLLHUP | POLLERR))) {
                break;
            }
        }
        return false;
    }

    int stop_and_wait() {
        int status = -1;
        if (stdout_fd >= 0) {
            ::close(stdout_fd);
            stdout_fd = -1;
        }
        if (pid > 0) {
            ::kill(pid, SIGTERM);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                const pid_t r = ::waitpid(pid, &status, WNOHANG);
                if (r == pid) {
                    pid = -1;
                    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            ::kill(pid, SIGKILL);
            (void)::waitpid(pid, &status, 0);
            pid = -1;
        }
        return -1;
    }

    ~ServerProcessGuard() { (void)stop_and_wait(); }
};

void write_u32_le_raw(char* dst, uint32_t v) {
    auto* u = reinterpret_cast<uint8_t*>(dst);
    u[0] = static_cast<uint8_t>(v & 0xFFu);
    u[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    u[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    u[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void forge_array_size(std::vector<uint8_t>& raw, size_t arr_ofs, uint32_t forged_size) {
    ASSERT_LE(arr_ofs + sizeof(morphe::PackedNodeLayout), raw.size());
    morphe::PackedNodeLayout node{};
    std::memcpy(&node, raw.data() + arr_ofs, sizeof(node));
    node.size_kc = ((forged_size << NODE_SIZE_SHIFT) & NODE_SIZE_MASK) |
                   (node.size_kc & NODE_KEY_COUNT_MASK);
    std::memcpy(raw.data() + arr_ofs, &node, sizeof(node));
}

} // namespace

TEST(MorpheKVGServerClient, AllFourteenOpcodesRoundTrip) {
    TempDirGuard dir("all14");
    Engine engine(dir.path, 1);

    RpcServerConfig cfg{};
    cfg.bind_endpoint = "tcp://127.0.0.1:0";
    cfg.cluster_id = 1;
    cfg.worker_threads = 4;
    MorphekvgRpcServer server(engine, cfg);
    ASSERT_TRUE(server.start());
    ASSERT_TRUE(server.is_running());
    const std::string ep = server.bound_endpoint();
    ASSERT_FALSE(ep.empty());
    ASSERT_EQ(ep.find(":0"), std::string::npos);

    RemoteClient client;
    client.add_peer(1, ep);
    client.set_timeout_ms(5000);

    // 1. Health
    EXPECT_TRUE(client.health(1));
    EXPECT_FALSE(client.health(99)); // unknown cluster

    // 2-4. PutNode / GetNode / DelNode
    EXPECT_FALSE(client.get_node_payload(1, 1001).has_value());
    EXPECT_FALSE(client.get_node_payload_raw(1, 1001).has_value());

    ASSERT_TRUE(client.put_node(1, 1001, R"({"name":"alpha","score":75,"secret":"s1"})"));
    auto node_buf = client.get_node_payload(1, 1001);
    ASSERT_TRUE(node_buf.has_value());
    EXPECT_EQ(node_buf->view().try_get_str(0, "name"_hk), "alpha");
    EXPECT_EQ(node_buf->view().try_get_i64(0, "score"_hk), 75);

    auto node_raw = client.get_node_payload_raw(1, 1001);
    ASSERT_TRUE(node_raw.has_value());
    EXPECT_EQ(node_raw->size(), node_buf->size());

    ASSERT_TRUE(client.put_node(1, 1999, R"({"name":"temp"})"));
    ASSERT_TRUE(client.get_node_payload(1, 1999).has_value());
    ASSERT_TRUE(client.del_node(1, 1999));
    EXPECT_FALSE(client.get_node_payload(1, 1999).has_value());

    // 5. ExecBatch (nodes, edges, raw keys, inc_node_int)
    const std::string bin_val("raw\0val\xff\x01", 9);
    {
        MutationBatch batch;
        batch.put_node(1002, R"({"name":"beta","score":25,"secret":"s2"})");
        batch.put_node(1003, R"({"name":"gamma","score":90,"secret":"s3"})");
        batch.add_edge(1001, "LINKS", 0.25, 1002);
        batch.add_edge(1001, "LINKS", 0.85, 1003);
        batch.add_edge(1002, "LINKS", 0.60, 1003);
        batch.add_edge(1001, "OTHER", 1.50, 1003);
        batch.put_raw("kv:item:001", "val1");
        batch.put_raw("kv:item:002", "val2");
        batch.put_raw("kv:item:003", "val3");
        batch.put_raw("kv:bin:key", bin_val);
        batch.inc_node_int(1001, "score", 5); // 75 -> 80
        ASSERT_TRUE(client.execute_batch(1, batch));
    }
    {
        auto updated = client.get_node_payload(1, 1001);
        ASSERT_TRUE(updated.has_value());
        EXPECT_EQ(updated->view().try_get_i64(0, "score"_hk), 80);
    }
    // ExecBatch CAS failure returns false
    {
        MutationBatch bad_cas;
        bad_cas.cas_raw("kv:item:001", "should-fail", 0x123456789ABCDEF0ULL);
        EXPECT_FALSE(client.execute_batch(1, bad_cas));
        EXPECT_EQ(client.get_raw_key(1, "kv:item:001"), "val1");
    }

    // 6-7. OutNeighbors & InNeighbors (weighted & unweighted)
    {
        auto out_all = client.get_neighbors_weighted(1, 1001, "LINKS");
        ASSERT_EQ(out_all.size(), 2u);
        std::map<uint64_t, float> om(out_all.begin(), out_all.end());
        EXPECT_FLOAT_EQ(om[1002], 0.25f);
        EXPECT_FLOAT_EQ(om[1003], 0.85f);

        auto out_hi = client.get_neighbors(1, 1001, "LINKS", 0.50);
        EXPECT_EQ(out_hi, (std::vector<uint64_t>{1003u}));

        auto in_w = client.get_in_neighbors_weighted(1, 1003, "LINKS");
        ASSERT_EQ(in_w.size(), 2u);
        std::map<uint64_t, float> im(in_w.begin(), in_w.end());
        EXPECT_FLOAT_EQ(im[1001], 0.85f);
        EXPECT_FLOAT_EQ(im[1002], 0.60f);

        auto in_ids = client.get_in_neighbors(1, 1003, "LINKS");
        std::set<uint64_t> in_set(in_ids.begin(), in_ids.end());
        EXPECT_EQ(in_set, (std::set<uint64_t>{1001u, 1002u}));
    }

    // 8. GetRawKey
    EXPECT_EQ(client.get_raw_key(1, "kv:bin:key"), bin_val);
    EXPECT_FALSE(client.get_raw_key(1, "kv:missing").has_value());

    // 9. PrefixScan
    {
        auto kvs = client.get_prefix_entries(1, "kv:item:", 10);
        ASSERT_EQ(kvs.size(), 3u);
        std::map<std::string, std::string> m(kvs.begin(), kvs.end());
        EXPECT_EQ(m["kv:item:001"], "val1");
        EXPECT_EQ(m["kv:item:002"], "val2");
        EXPECT_EQ(m["kv:item:003"], "val3");

        auto limited = client.get_prefix_entries(1, "kv:item:", 2);
        EXPECT_EQ(limited.size(), 2u);
    }

    // 10. PropIndexScan (Eq + Between + UnitEq)
    {
        auto pidx = engine.property_index();
        pidx.put("assets", "tag", "hot", "1001");
        pidx.put("assets", "tag", "cold", "1002");
        pidx.put("assets", "weight", "10", "1001", "kg");
        pidx.put("assets", "weight", "50", "1002", "kg");
        pidx.put("assets", "weight", "120", "1003", "lb");

        PropertyQuery q_eq{"tag", PropertyOp::Eq, "hot"};
        EXPECT_EQ(client.scan_property_index(1, "assets", q_eq, 100),
                  (std::vector<std::string>{"1001"}));

        PropertyQuery q_bet{};
        q_bet.attr = "weight";
        q_bet.op = PropertyOp::Between;
        q_bet.num_min = 15.0;
        q_bet.num_max = 100.0;
        q_bet.min_inclusive = true;
        q_bet.max_inclusive = true;
        EXPECT_EQ(client.scan_property_index(1, "assets", q_bet, 100),
                  (std::vector<std::string>{"1002"}));

        PropertyQuery q_unit{"weight", PropertyOp::UnitEq, "kg"};
        auto kg_hits = client.scan_property_index(1, "assets", q_unit, 100);
        std::set<std::string> kg_set(kg_hits.begin(), kg_hits.end());
        EXPECT_EQ(kg_set, (std::set<std::string>{"1001", "1002"}));
    }

    // 11. AtomicIncr
    EXPECT_EQ(client.atomic_incr(1, "seq:orders", 1), 1);
    EXPECT_EQ(client.atomic_incr(1, "seq:orders", 4), 5);
    EXPECT_EQ(client.atomic_incr(1, "seq:orders", -2), 3);
    EXPECT_EQ(client.atomic_incr(1, "seq:orders", 0), 3);
    EXPECT_EQ(client.atomic_incr(1, "seq:ovf", std::numeric_limits<int64_t>::max()),
              std::numeric_limits<int64_t>::max());
    EXPECT_THROW((void)client.atomic_incr(1, "seq:ovf", 1), std::runtime_error);
    EXPECT_THROW((void)client.atomic_incr(1, "", 1), std::runtime_error);
    EXPECT_THROW((void)client.atomic_incr(99, "seq:orders", 1), std::runtime_error);

    // 12. MultiRead (all 5 GraphReadKinds + missing item)
    {
        const std::vector<GraphReadOp> ops = {
            GraphReadOp{GraphReadKind::NodePayload, 1001, "", -999999.0, 1},
            GraphReadOp{GraphReadKind::NodePayload, 9999, "", -999999.0, 1},
            GraphReadOp{GraphReadKind::OutNeighbors, 1001, "LINKS", 0.50, 100},
            GraphReadOp{GraphReadKind::InNeighbors, 1003, "LINKS", -999999.0, 100},
            GraphReadOp{GraphReadKind::RawKey, 0, "kv:bin:key", 0.0, 1},
            GraphReadOp{GraphReadKind::PrefixScan, 0, "kv:item:", 0.0, 100},
        };
        auto res = client.execute_multi_read(1, ops);
        ASSERT_EQ(res.size(), ops.size());

        EXPECT_TRUE(res[0].found);
        ASSERT_GE(res[0].bytes.size(), morphe::config::node_size);
        morphe::BufferView nv(reinterpret_cast<const uint8_t*>(res[0].bytes.data()), res[0].bytes.size());
        EXPECT_EQ(nv.try_get_str(0, "name"_hk), "alpha");

        EXPECT_FALSE(res[1].found);
        EXPECT_TRUE(res[1].bytes.empty());

        EXPECT_TRUE(res[2].found);
        EXPECT_EQ(res[2].neighbors, (std::vector<uint64_t>{1003u}));

        EXPECT_TRUE(res[3].found);
        std::set<uint64_t> in_set(res[3].neighbors.begin(), res[3].neighbors.end());
        EXPECT_EQ(in_set, (std::set<uint64_t>{1001u, 1002u}));

        EXPECT_TRUE(res[4].found);
        EXPECT_EQ(res[4].bytes, bin_val);

        EXPECT_TRUE(res[5].found);
        EXPECT_EQ(res[5].kv_entries.size(), 3u);
    }

    // 13. ResumeQuery
    {
        morphe::Buffer plan;
        plan.init_object();
        plan.set_str(0, "root_alias"_hk, "a");

        const size_t steps = plan.set_arr(0, "steps"_hk);
        const size_t s0 = plan.arr_append_obj(steps);
        plan.set_str(s0, "dir"_hk, "out");
        plan.set_str(s0, "label"_hk, "LINKS");
        plan.set_str(s0, "as"_hk, "b");

        const size_t projs = plan.set_arr(0, "projections"_hk);
        const size_t p0 = plan.arr_append_obj(projs);
        plan.set_str(p0, "alias"_hk, "a");
        plan.set_str(p0, "prop"_hk, "name");
        const size_t p1 = plan.arr_append_obj(projs);
        plan.set_str(p1, "alias"_hk, "b");
        plan.set_str(p1, "prop"_hk, "name");

        const size_t sorts = plan.set_arr(0, "sorts"_hk);
        const size_t so0 = plan.arr_append_obj(sorts);
        plan.set_str(so0, "alias"_hk, "b");
        plan.set_str(so0, "prop"_hk, "name");
        plan.set_bool(so0, "asc"_hk, true);

        morphe::Buffer out = client.resume_query_buffer(1, {1001u}, plan.view());
        ASSERT_GT(out.size(), 0u);
        const auto rows = read_flat_rows(out.view());
        const std::vector<std::vector<std::string>> expected = {
            {"alpha", "beta"},
            {"alpha", "gamma"},
        };
        EXPECT_EQ(rows, expected);
    }

    // 14. DendronQuery (BytecodeVM predicate + CompiledLens flat-row output)
#ifdef MORPHEKVG_HAS_DENDRON_QUERY
    {
        const morphe::Buffer env = build_dendron_predicate_and_lens_envelope({1001u, 1002u, 1003u});
        RpcStatus st = RpcStatus::InternalError;
        morphe::Buffer out = client.execute_dendron_query(1, env.view(), &st);
        ASSERT_EQ(st, RpcStatus::Ok);
        ASSERT_GT(out.size(), 0u);

        const auto rows = read_flat_rows(out.view());
        // Node 1001 (score=80 -> match), 1002 (score=25 -> filtered out), 1003 (score=90 -> match)
        // Lens drops "secret" and injects viewer="rpc-client" from ctx_l3
        const std::vector<std::vector<std::string>> expected = {
            {"alpha", "rpc-client", ""},
            {"gamma", "rpc-client", ""},
        };
        EXPECT_EQ(rows, expected);

        const std::string_view raw_out(reinterpret_cast<const char*>(out.data()), out.size());
        EXPECT_EQ(raw_out.find("s1"), std::string_view::npos);
        EXPECT_EQ(raw_out.find("s3"), std::string_view::npos);

        // Invalid Dendron envelope returns RpcStatus::InvalidFrame faithfully
        RpcStatus bad_st = RpcStatus::Ok;
        morphe::Buffer bad_out = client.execute_dendron_query(1, morphe::BufferView{}, &bad_st);
        EXPECT_EQ(bad_st, RpcStatus::InvalidFrame);
        EXPECT_EQ(bad_out.size(), 0u);
    }
#endif

    server.stop();
    EXPECT_FALSE(server.is_running());
}

TEST(MorpheKVGServerClient, ConcurrentClientsMultiThreaded) {
    TempDirGuard dir("concurrent");
    Engine engine(dir.path, 1);

    engine.put_node(10, R"({"name":"n10","score":60,"secret":"x"})");
    engine.put_node(20, R"({"name":"n20","score":90,"secret":"y"})");
    engine.add_edge(10, "REL", 1.0, 20);

    RpcServerConfig cfg{};
    cfg.bind_endpoint = "tcp://127.0.0.1:0";
    cfg.cluster_id = 1;
    cfg.worker_threads = 4;
    MorphekvgRpcServer server(engine, cfg);
    ASSERT_TRUE(server.start());

    RemoteClient client;
    client.add_peer(1, server.bound_endpoint());
    client.set_timeout_ms(10000);

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
    const morphe::Buffer dendron_env = build_dendron_predicate_and_lens_envelope({10u, 20u});
#endif

    constexpr size_t kThreads = 8;
    constexpr size_t kIters = 50;
    std::vector<std::vector<int64_t>> thread_seqs(kThreads);
    std::atomic<int> failures{0};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (size_t t = 0; t < kThreads; ++t) {
        thread_seqs[t].reserve(kIters);
        workers.emplace_back([&, t]() {
            try {
                for (size_t i = 0; i < kIters; ++i) {
                    const int64_t seq = client.atomic_incr(1, "seq:concurrent", 1);
                    thread_seqs[t].push_back(seq);

                    MutationBatch b;
                    const std::string k = "mt:" + std::to_string(t) + ":" + std::to_string(i);
                    b.put_raw(k, "ok");
                    if (!client.execute_batch(1, b)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    const std::array<GraphReadOp, 2> ops = {
                        GraphReadOp{GraphReadKind::NodePayload, 10u, "", -999999.0, 1},
                        GraphReadOp{GraphReadKind::RawKey, 0u, k, 0.0, 1},
                    };
                    auto mr = client.execute_multi_read(1, ops);
                    if (mr.size() != 2 || !mr[0].found || !mr[1].found || mr[1].bytes != "ok") {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
                    if ((i % 5) == 0) {
                        RpcStatus dq_st = RpcStatus::InternalError;
                        auto dq_out = client.execute_dendron_query(1, dendron_env.view(), &dq_st);
                        if (dq_st != RpcStatus::Ok || dq_out.size() == 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
#endif
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    EXPECT_EQ(failures.load(), 0);

    std::vector<int64_t> all_seqs;
    all_seqs.reserve(kThreads * kIters);
    for (const auto& v : thread_seqs) {
        all_seqs.insert(all_seqs.end(), v.begin(), v.end());
    }
    ASSERT_EQ(all_seqs.size(), kThreads * kIters);
    std::sort(all_seqs.begin(), all_seqs.end());
    for (size_t i = 0; i < all_seqs.size(); ++i) {
        EXPECT_EQ(all_seqs[i], static_cast<int64_t>(i + 1));
    }

    server.stop();
}

TEST(MorpheKVGServerClient, ForkSafetyResetAfterFork) {
#ifndef MORPHEKVG_SERVER_BIN
    GTEST_SKIP() << "MORPHEKVG_SERVER_BIN not defined";
#else
    TempDirGuard dir("fork_server");
    ServerProcessGuard proc;
    ASSERT_TRUE(proc.start(MORPHEKVG_SERVER_BIN, dir.path, 1))
        << "Failed to start standalone morphekvg_server binary";

    auto client = std::make_unique<RemoteClient>();
    client->add_peer(1, proc.endpoint);
    client->set_timeout_ms(5000);

    constexpr uint64_t kForkVid = 4242;
    ASSERT_TRUE(client->health(1));
    ASSERT_TRUE(client->put_node(1, kForkVid, R"({"origin":"parent","val":123})"));
    ASSERT_EQ(client->atomic_incr(1, "seq:fork", 1), 1);

    // Flush stdout/stderr before fork to avoid duplicate test output
    std::fflush(nullptr);

    const pid_t child = ::fork();
    ASSERT_GE(child, 0);

    if (child == 0) {
        client->reset_after_fork();
        if (!client->health(1)) {
            ::_exit(10);
        }
        try {
            const int64_t v = client->atomic_incr(1, "seq:fork", 1);
            if (v != 2) {
                ::_exit(11);
            }
        } catch (...) {
            ::_exit(12);
        }
        auto payload = client->get_node_payload(1, kForkVid);
        if (!payload.has_value()) {
            ::_exit(13);
        }
        if (payload->view().try_get_str(0, "origin"_hk) != "parent" ||
            payload->view().try_get_i64(0, "val"_hk) != 123) {
            ::_exit(14);
        }

        // Exercise post-fork RPC on a child worker thread that joins cleanly
        int worker_err = 0;
        std::thread worker([&]() {
            try {
                const int64_t wv = client->atomic_incr(1, "seq:fork", 1);
                if (wv != 3) {
                    worker_err = 15;
                }
            } catch (...) {
                worker_err = 16;
            }
        });
        worker.join();
        if (worker_err != 0) {
            ::_exit(worker_err);
        }

        // Explicitly destroy RemoteClient in the child: must cleanly close new child
        // sockets/context without hanging on pre-fork abandoned handles
        client.reset();
        ::_exit(0);
    }

    int status = 0;
    pid_t waited = -1;
    do {
        waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(status)) << "Child did not exit normally, status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);

    // Parent continues using its pre-fork RemoteClient cleanly
    EXPECT_TRUE(client->health(1));
    EXPECT_EQ(client->atomic_incr(1, "seq:fork", 1), 4);

    client.reset();
    const int srv_exit = proc.stop_and_wait();
    EXPECT_EQ(srv_exit, 0);
#endif
}

TEST(MorpheKVGServerClient, MalformedFrameRejectedWithoutCrashingServer) {
    TempDirGuard dir("malformed");
    Engine engine(dir.path, 1);

    RpcServerConfig cfg{};
    cfg.bind_endpoint = "tcp://127.0.0.1:0";
    cfg.cluster_id = 1;
    cfg.worker_threads = 2;
    MorphekvgRpcServer server(engine, cfg);
    ASSERT_TRUE(server.start());

    void* zctx = ::zmq_ctx_new();
    ASSERT_NE(zctx, nullptr);
    void* dealer = ::zmq_socket(zctx, ZMQ_DEALER);
    ASSERT_NE(dealer, nullptr);
    const int linger = 0;
    const int timeout_ms = 3000;
    ::zmq_setsockopt(dealer, ZMQ_LINGER, &linger, sizeof(linger));
    ::zmq_setsockopt(dealer, ZMQ_RCVTIMEO, &timeout_ms, sizeof(timeout_ms));
    ::zmq_setsockopt(dealer, ZMQ_SNDTIMEO, &timeout_ms, sizeof(timeout_ms));
    ASSERT_EQ(::zmq_connect(dealer, server.bound_endpoint().c_str()), 0);

    auto send_raw_and_expect_status = [&](std::string_view frame, RpcStatus expected_status) {
        ASSERT_GE(::zmq_send(dealer, frame.data(), frame.size(), 0), 0);
        zmq_msg_t msg;
        ::zmq_msg_init(&msg);
        ASSERT_GE(::zmq_msg_recv(&msg, dealer, 0), 0);
        const std::string_view reply(static_cast<const char*>(::zmq_msg_data(&msg)),
                                     ::zmq_msg_size(&msg));
        RpcStatus st = RpcStatus::Ok;
        uint64_t rid = 0;
        std::string_view payload;
        ASSERT_TRUE(decode_rpc_response(reply, st, rid, payload));
        EXPECT_EQ(st, expected_status);
        ::zmq_msg_close(&msg);
    };

    const std::string valid_health = encode_rpc_frame(
        RpcHeader{RpcOpcode::Health, 0, 1, 0, 100}, "");

    // 1. Garbage magic
    {
        std::string bad = valid_health;
        write_u32_le_raw(bad.data(), 0xDEADBEEFu);
        send_raw_and_expect_status(bad, RpcStatus::InvalidFrame);
    }

    // 2. Bad opcode 'Z'
    {
        std::string bad = valid_health;
        bad[6] = 'Z';
        send_raw_and_expect_status(bad, RpcStatus::InvalidFrame);
    }

    // 3. Truncated frame (10 bytes)
    {
        send_raw_and_expect_status(std::string_view(valid_health.data(), 10), RpcStatus::InvalidFrame);
    }

    // 4. Oversized payload_len (> 64 MiB)
    {
        std::string bad = valid_health;
        write_u32_le_raw(bad.data() + 12, kRpcMaxPayloadBytes + 1u);
        send_raw_and_expect_status(bad, RpcStatus::InvalidFrame);
    }

    // 5. Crafted ExecBatch with forged huge array size
    {
        MutationBatch mb;
        mb.put_raw("k", "v");
        const auto& b = mb.get_buffer();
        std::vector<uint8_t> raw(b.data(), b.data() + b.size());
        auto m_ofs = morphe::BufferView(raw.data(), raw.size()).try_get_arr(0, "m"_hk);
        ASSERT_TRUE(m_ofs.has_value());
        forge_array_size(raw, *m_ofs, 0x03FFFFFFu);

        const std::string frame = encode_rpc_frame(
            RpcHeader{RpcOpcode::ExecBatch, 0, 1, 0, 101},
            std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()));
        send_raw_and_expect_status(frame, RpcStatus::InvalidFrame);
    }

    // 5b. Crafted ExecBatch with int64->uint32 op truncation bypass: op = (1LL << 32)
    {
        morphe::Buffer bad_batch;
        bad_batch.init_object();
        const size_t m_ofs = bad_batch.set_arr(0, "m"_hk);
        const size_t item = bad_batch.arr_append_obj(m_ofs);
        bad_batch.set_i64(item, "op"_hk, static_cast<int64_t>(1ULL << 32));
        bad_batch.set_str(item, "k"_hk, "bypass_key");
        bad_batch.set_str(item, "v"_hk, "bypass_val");

        const std::string frame = encode_rpc_frame(
            RpcHeader{RpcOpcode::ExecBatch, 0, 1, 0, 105},
            std::string_view(reinterpret_cast<const char*>(bad_batch.data()), bad_batch.size()));
        send_raw_and_expect_status(frame, RpcStatus::InvalidFrame);
        EXPECT_FALSE(engine.get_raw_key("bypass_key").has_value());
    }

    // 6. OutNeighbors with NaN min_weight
    {
        morphe::Buffer req;
        req.init_object();
        req.set_i64(0, "s"_hk, 1);
        req.set_bytes(0, "l"_hk, rpc_detail::as_bytes("LINKS"));
        req.set_f64(0, "w"_hk, std::numeric_limits<double>::quiet_NaN());
        const std::string frame = encode_rpc_frame(
            RpcHeader{RpcOpcode::OutNeighbors, 0, 1, 0, 102},
            std::string_view(reinterpret_cast<const char*>(req.data()), req.size()));
        send_raw_and_expect_status(frame, RpcStatus::InvalidFrame);
    }

    // 7. AtomicIncr with empty key (only 8-byte delta)
    {
        uint8_t delta_only[8]{};
        const std::string frame = encode_rpc_frame(
            RpcHeader{RpcOpcode::AtomicIncr, 0, 1, 0, 103},
            std::string_view(reinterpret_cast<const char*>(delta_only), sizeof(delta_only)));
        send_raw_and_expect_status(frame, RpcStatus::InvalidFrame);
    }

    // 8. ResumeQuery with forged out-of-bounds num_starts
    {
        char bad_resume[8]{};
        write_u32_le_raw(bad_resume, 500000u);
        const std::string frame = encode_rpc_frame(
            RpcHeader{RpcOpcode::ResumeQuery, 0, 1, 0, 104},
            std::string_view(bad_resume, sizeof(bad_resume)));
        send_raw_and_expect_status(frame, RpcStatus::InvalidFrame);
    }

    // 9. Optional 3-part DEALER framing: ["", valid_health] -> server replies ["", reply]
    {
        ASSERT_GE(::zmq_send(dealer, "", 0, ZMQ_SNDMORE), 0);
        ASSERT_GE(::zmq_send(dealer, valid_health.data(), valid_health.size(), 0), 0);

        zmq_msg_t delim;
        ::zmq_msg_init(&delim);
        ASSERT_GE(::zmq_msg_recv(&delim, dealer, 0), 0);
        EXPECT_EQ(::zmq_msg_size(&delim), 0u);
        int more = 0;
        size_t more_sz = sizeof(more);
        ASSERT_EQ(::zmq_getsockopt(dealer, ZMQ_RCVMORE, &more, &more_sz), 0);
        EXPECT_NE(more, 0);
        ::zmq_msg_close(&delim);

        zmq_msg_t body;
        ::zmq_msg_init(&body);
        ASSERT_GE(::zmq_msg_recv(&body, dealer, 0), 0);
        const std::string_view reply(static_cast<const char*>(::zmq_msg_data(&body)),
                                     ::zmq_msg_size(&body));
        RpcStatus st = RpcStatus::InternalError;
        uint64_t rid = 0;
        std::string_view payload;
        ASSERT_TRUE(decode_rpc_response(reply, st, rid, payload));
        EXPECT_EQ(st, RpcStatus::Ok);
        EXPECT_EQ(rid, 100u);
        ::zmq_msg_close(&body);
    }

    ::zmq_close(dealer);
    ::zmq_ctx_term(zctx);

    // Server stays alive and healthy via RemoteClient, and client recovers cleanly after timeout
    RemoteClient client;
    client.set_timeout_ms(150);
    client.add_peer(1, "tcp://127.0.0.1:1"); // unreachable -> forces EAGAIN timeout & socket reset
    EXPECT_FALSE(client.health(1));

    client.set_timeout_ms(5000);
    client.add_peer(1, server.bound_endpoint());
    EXPECT_TRUE(client.health(1));

    server.stop();
}

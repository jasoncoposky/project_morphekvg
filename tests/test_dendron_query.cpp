#include "morphekvg/dendron_query.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <vector>

using namespace morphekvg;
using namespace morphe::literals;

namespace {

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

std::vector<std::vector<std::string>> read_object_rows(morphe::BufferView bv) {
    std::vector<std::vector<std::string>> out;
    auto rows_ofs = bv.try_get_arr(0, "rows"_hk);
    EXPECT_TRUE(rows_ofs.has_value());
    if (!rows_ofs) return out;
    const uint32_t nrows = bv.arr_size(*rows_ofs);
    out.reserve(nrows);
    for (uint32_t i = 0; i < nrows; ++i) {
        auto row_obj = bv.arr_try_get_obj(*rows_ofs, i);
        EXPECT_TRUE(row_obj.has_value());
        if (!row_obj) continue;
        auto proj_arr = bv.try_get_arr(*row_obj, "proj"_hk);
        EXPECT_TRUE(proj_arr.has_value());
        if (!proj_arr) continue;
        const uint32_t ncols = bv.arr_size(*proj_arr);
        std::vector<std::string> row;
        row.reserve(ncols);
        for (uint32_t c = 0; c < ncols; ++c) {
            auto s = bv.arr_try_get_str(*proj_arr, c);
            EXPECT_TRUE(s.has_value());
            row.emplace_back(s ? std::string(*s) : std::string{});
        }
        out.push_back(std::move(row));
    }
    return out;
}

void forge_array_size(std::vector<uint8_t>& raw, size_t arr_ofs, uint32_t forged_size) {
    ASSERT_LE(arr_ofs + sizeof(morphe::PackedNodeLayout), raw.size());
    morphe::PackedNodeLayout node{};
    std::memcpy(&node, raw.data() + arr_ofs, sizeof(node));
    node.size_kc = ((forged_size << NODE_SIZE_SHIFT) & NODE_SIZE_MASK) |
                   (node.size_kc & NODE_KEY_COUNT_MASK);
    std::memcpy(raw.data() + arr_ofs, &node, sizeof(node));
}

morphe::Buffer encode_report_or_vip_predicate() {
    auto schema = morphekvg_row_schema();
    const auto op = [&](std::string_view name) { return *schema->find_op(name); };

    // (size >= 100 AND name LIKE "report_%") OR tag == "vip"
    dendron::AstBuilder b;
    b.set_schema_fingerprint(schema->fingerprint());

    const auto f_size = b.node(op("morphekvg.row.field"), dendron::NodeCategory::Expr)
                            .attr("name", dendron::Value::from_string_view("size"))
                            .build();
    const auto lit_100 = b.node(op("core.literal.i64"), dendron::NodeCategory::Expr)
                             .attr("value", dendron::Value::from_i64(100))
                             .build();
    const auto cmp_size = b.node(op("core.cmp.gte"), dendron::NodeCategory::Expr)
                              .child(f_size)
                              .child(lit_100)
                              .build();

    const auto f_name = b.node(op("morphekvg.row.field"), dendron::NodeCategory::Expr)
                            .attr("name", dendron::Value::from_string_view("name"))
                            .build();
    const auto like_name = b.node(op("morphekvg.row.like"), dendron::NodeCategory::Expr)
                               .attr("pattern", dendron::Value::from_string_view("report_%"))
                               .child(f_name)
                               .build();

    const auto and_node = b.node(op("core.logic.all_of"), dendron::NodeCategory::Expr)
                              .child(cmp_size)
                              .child(like_name)
                              .build();

    const auto f_tag = b.node(op("morphekvg.row.field"), dendron::NodeCategory::Expr)
                           .attr("name", dendron::Value::from_string_view("tag"))
                           .build();
    const auto lit_vip = b.node(op("core.literal.str"), dendron::NodeCategory::Expr)
                             .attr("value", dendron::Value::from_string_view("vip"))
                             .build();
    const auto eq_vip = b.node(op("core.cmp.eq"), dendron::NodeCategory::Expr)
                            .child(f_tag)
                            .child(lit_vip)
                            .build();

    const auto or_root = b.node(op("core.logic.any_of"), dendron::NodeCategory::Expr)
                             .child(and_node)
                             .child(eq_vip)
                             .build();
    b.add_root(or_root);

    morphe::Buffer pred_buf;
    auto enc = dendron::encode_lite3(b.build_mutable(), *schema, pred_buf);
    EXPECT_TRUE(enc.ok());
    return pred_buf;
}

} // namespace

TEST(MorpheKVGDendronQuery, PredicateBytecodePushdownAndLruCache) {
    const std::string dir = "/tmp/test_morphekvg_dendron_pred_lru";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);

        eng.put_node(101, R"({"name":"report_q1","size":250,"tag":"std"})");     // MATCH (size>=100 && report_%)
        eng.put_node(102, R"({"name":"report_small","size":50,"tag":"std"})");   // NO (size<100)
        eng.put_node(103, R"({"name":"notes_vip","size":10,"tag":"vip"})");      // MATCH (tag=="vip")
        eng.put_node(104, R"({"name":"draft_big","size":500,"tag":"std"})");     // NO (not report_%)
        eng.put_node(105, R"({"name":"report_exact","size":100,"tag":"std"})");  // MATCH (boundary size==100)
        eng.put_node(106, R"({"name":"REPORT_UPPER","size":300,"tag":"std"})");  // NO (case-sensitive default)

        // Seed KV index prefix
        eng.get_store()->put("idx:docs:001", "101", INTERNAL_UID);
        eng.get_store()->put("idx:docs:002", "102", INTERNAL_UID);
        eng.get_store()->put("idx:docs:003", "103", INTERNAL_UID);
        eng.get_store()->put("idx:docs:004", "104", INTERNAL_UID);
        eng.get_store()->put("idx:docs:005", "105", INTERNAL_UID);
        eng.get_store()->put("idx:docs:006", "106", INTERNAL_UID);

        const morphe::Buffer pred_buf = encode_report_or_vip_predicate();

        morphe::Buffer env;
        env.init_object();
        env.set_str(0, "root_alias"_hk, "d");
        const size_t seed_ofs = env.set_obj(0, "seed"_hk);
        env.set_str(seed_ofs, "type"_hk, "kv_prefix");
        env.set_str(seed_ofs, "prefix"_hk, "idx:docs:");
        env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(pred_buf));

        const size_t proj_ofs = env.set_arr(0, "projections"_hk);
        {
            const size_t p0 = env.arr_append_obj(proj_ofs);
            env.set_str(p0, "prop"_hk, "name");
            const size_t p1 = env.arr_append_obj(proj_ofs);
            env.set_str(p1, "prop"_hk, "size");
        }
        const size_t sorts_ofs = env.set_arr(0, "sorts"_hk);
        {
            const size_t s0 = env.arr_append_obj(sorts_ofs);
            env.set_str(s0, "prop"_hk, "size");
            env.set_bool(s0, "asc"_hk, true);
        }

        DendronQueryExecutor exec;
        morphe::Buffer out1;
        std::string err;
        ASSERT_EQ(exec.execute(eng, env.view(), out1, INTERNAL_UID, &err), RpcStatus::Ok) << err;
        EXPECT_EQ(exec.predicate_cache_misses(), 1u);
        EXPECT_EQ(exec.predicate_cache_hits(), 0u);

        const auto rows1 = read_flat_rows(out1.view());
        const std::vector<std::vector<std::string>> expected = {
            {"notes_vip", "10"},
            {"report_exact", "100"},
            {"report_q1", "250"},
        };
        EXPECT_EQ(rows1, expected);

        // Execute second time — must hit predicate LRU cache
        morphe::Buffer out2;
        ASSERT_EQ(exec.execute(eng, env.view(), out2, INTERNAL_UID, &err), RpcStatus::Ok) << err;
        EXPECT_EQ(exec.predicate_cache_misses(), 1u);
        EXPECT_GE(exec.predicate_cache_hits(), 1u);
        EXPECT_EQ(read_flat_rows(out2.view()), expected);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGDendronQuery, CompiledLensFlatRowProjectionAndCtx) {
    const std::string dir = "/tmp/test_morphekvg_dendron_lens_ctx";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(201, R"({"name":"alpha","secret":"top-secret-1","score":10})");
        eng.put_node(202, R"({"name":"beta","secret":"top-secret-2","score":20})");

        // Build lite3.lens@1: copy_all; drop("secret"); set("viewer", ctx_get("user"))
        auto lens_schema = dendron::default_lens_schema();
        const auto lop = [&](std::string_view name) { return *lens_schema->find_op(name); };

        dendron::AstBuilder lb;
        lb.set_schema_fingerprint(lens_schema->fingerprint());
        const auto st_copy = lb.node(lop("lite3.lens.copy_all"), dendron::NodeCategory::Stmt).build();
        const auto st_drop = lb.node(lop("lite3.lens.drop"), dendron::NodeCategory::Stmt)
                                 .attr("key", dendron::Value::from_string_view("secret"))
                                 .build();
        const auto ex_ctx = lb.node(lop("lite3.lens.ctx_get"), dendron::NodeCategory::Expr)
                                .attr("path", dendron::Value::from_string_view("user"))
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
        ASSERT_TRUE(dendron::encode_lite3(lb.build_mutable(), *lens_schema, lens_buf).ok());

        morphe::Buffer ctx_buf;
        ctx_buf.init_object();
        ctx_buf.set_str(0, "user"_hk, "alice");

        morphe::Buffer env;
        env.init_object();
        const size_t seed_ofs = env.set_obj(0, "seed"_hk);
        env.set_str(seed_ofs, "type"_hk, "nodes");
        const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
        env.arr_append_i64(ids_ofs, 201);
        env.arr_append_i64(ids_ofs, 202);

        env.set_bytes(0, "lens_l3"_hk, buf_as_bytes(lens_buf));
        env.set_bytes(0, "ctx_l3"_hk, buf_as_bytes(ctx_buf));

        // Project name, viewer (synthesized by lens from ctx), and secret (dropped by lens -> must be empty!)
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

        DendronQueryExecutor exec;
        morphe::Buffer out1;
        std::string err;
        ASSERT_EQ(exec.execute(eng, env.view(), out1, INTERNAL_UID, &err), RpcStatus::Ok) << err;
        EXPECT_EQ(exec.lens_cache_misses(), 1u);
        EXPECT_EQ(exec.lens_cache_hits(), 0u);

        const auto rows1 = read_flat_rows(out1.view());
        const std::vector<std::vector<std::string>> expected = {
            {"alpha", "alice", ""},
            {"beta", "alice", ""},
        };
        EXPECT_EQ(rows1, expected);

        // Verify raw output buffer contains zero "top-secret" bytes
        const std::string_view out_raw(reinterpret_cast<const char*>(out1.data()), out1.size());
        EXPECT_EQ(out_raw.find("top-secret"), std::string_view::npos);

        // Second execution must hit the CompiledLens LRU cache
        morphe::Buffer out2;
        ASSERT_EQ(exec.execute(eng, env.view(), out2, INTERNAL_UID, &err), RpcStatus::Ok) << err;
        EXPECT_EQ(exec.lens_cache_misses(), 1u);
        EXPECT_GE(exec.lens_cache_hits(), 1u);
        EXPECT_EQ(read_flat_rows(out2.view()), expected);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGDendronQuery, HasEdgeMultiHopAndPropertyIndexSeed) {
    const std::string dir = "/tmp/test_morphekvg_dendron_multihop";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);

        // Owners
        constexpr uint64_t kOwnerA = 9001;
        constexpr uint64_t kOwnerB = 9002;
        eng.put_node(kOwnerA, R"({"label":"owner_a"})");
        eng.put_node(kOwnerB, R"({"label":"owner_b"})");

        // Containers (indexed by rank in PropertyIndex)
        eng.put_node(301, R"({"cname":"c1","rank":10})");   // out of [20, 50]
        eng.put_node(302, R"({"cname":"c2","rank":25})");   // in [20, 50]
        eng.put_node(303, R"({"cname":"c3","rank":45})");   // in [20, 50]
        eng.put_node(304, R"({"cname":"c4","rank":60})");   // out of [20, 50]

        auto pidx = eng.property_index();
        pidx.put("containers", "rank", "10", "301");
        pidx.put("containers", "rank", "25", "302");
        pidx.put("containers", "rank", "45", "303");
        pidx.put("containers", "rank", "60", "304");

        // Items inside containers
        eng.put_node(401, R"({"fname":"f1","prio":30})");                         // owned by A, deleted_at null -> MATCH
        eng.put_node(402, R"({"fname":"f2","prio":10,"deleted_at":"2026-01-01"})"); // owned by A, deleted_at NOT null -> NO
        eng.put_node(403, R"({"fname":"f3","prio":20})");                         // owned by B -> NO
        eng.put_node(404, R"({"fname":"f4","prio":10,"deleted_at":null})");       // owned by A, explicit null -> MATCH
        eng.put_node(405, R"({"fname":"f5","prio":40})");                         // owned by A, deleted_at null -> MATCH
        eng.put_node(406, R"({"fname":"f6","prio":5})");                          // in c1 (rank 10, outside range) -> NO

        eng.add_edge(301, "CONTAINS", 1.0, 406);
        eng.add_edge(302, "CONTAINS", 1.0, 401);
        eng.add_edge(302, "CONTAINS", 1.0, 402);
        eng.add_edge(302, "CONTAINS", 1.0, 403);
        eng.add_edge(303, "CONTAINS", 1.0, 404);
        eng.add_edge(303, "CONTAINS", 1.0, 405);

        eng.add_edge(401, "OWNED_BY", 1.0, kOwnerA);
        eng.add_edge(402, "OWNED_BY", 1.0, kOwnerA);
        eng.add_edge(403, "OWNED_BY", 1.0, kOwnerB);
        eng.add_edge(404, "OWNED_BY", 1.0, kOwnerA);
        eng.add_edge(405, "OWNED_BY", 1.0, kOwnerA);
        eng.add_edge(406, "OWNED_BY", 1.0, kOwnerA);

        // Predicate: has_edge(alias="f", label="OWNED_BY", target_id=kOwnerA) AND is_null(field(alias="f", name="deleted_at"))
        auto schema = morphekvg_row_schema();
        const auto op = [&](std::string_view name) { return *schema->find_op(name); };

        dendron::AstBuilder b;
        b.set_schema_fingerprint(schema->fingerprint());
        const auto lit_owner = b.node(op("core.literal.i64"), dendron::NodeCategory::Expr)
                                   .attr("value", dendron::Value::from_i64(static_cast<int64_t>(kOwnerA)))
                                   .build();
        const auto has_owner = b.node(op("morphekvg.row.has_edge"), dendron::NodeCategory::Expr)
                                   .attr("label", dendron::Value::from_string_view("OWNED_BY"))
                                   .attr("alias", dendron::Value::from_string_view("f"))
                                   .child(lit_owner)
                                   .build();
        const auto f_del = b.node(op("morphekvg.row.field"), dendron::NodeCategory::Expr)
                               .attr("name", dendron::Value::from_string_view("deleted_at"))
                               .attr("alias", dendron::Value::from_string_view("f"))
                               .build();
        const auto not_deleted = b.node(op("morphekvg.row.is_null"), dendron::NodeCategory::Expr)
                                     .child(f_del)
                                     .build();
        const auto root = b.node(op("core.logic.all_of"), dendron::NodeCategory::Expr)
                              .child(has_owner)
                              .child(not_deleted)
                              .build();
        b.add_root(root);

        morphe::Buffer pred_buf;
        ASSERT_TRUE(dendron::encode_lite3(b.build_mutable(), *schema, pred_buf).ok());

        // Matched before pagination, sorted by f.prio ASC:
        //   (c3, f4, 10), (c2, f1, 30), (c3, f5, 40)
        // With offset=1, limit=2 -> [(c2, f1, 30), (c3, f5, 40)]
        morphe::Buffer env;
        env.init_object();
        env.set_str(0, "root_alias"_hk, "c");

        const size_t seed_ofs = env.set_obj(0, "seed"_hk);
        env.set_str(seed_ofs, "type"_hk, "prop_index");
        env.set_str(seed_ofs, "scope"_hk, "containers");
        env.set_str(seed_ofs, "attr"_hk, "rank");
        env.set_i64(seed_ofs, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
        env.set_f64(seed_ofs, "num_min"_hk, 20.0);
        env.set_f64(seed_ofs, "num_max"_hk, 50.0);
        env.set_bool(seed_ofs, "min_inclusive"_hk, true);
        env.set_bool(seed_ofs, "max_inclusive"_hk, true);

        const size_t steps_ofs = env.set_arr(0, "steps"_hk);
        {
            const size_t s0 = env.arr_append_obj(steps_ofs);
            env.set_str(s0, "dir"_hk, "out");
            env.set_str(s0, "label"_hk, "CONTAINS");
            env.set_str(s0, "as"_hk, "f");
        }

        env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(pred_buf));

        const size_t proj_ofs = env.set_arr(0, "projections"_hk);
        {
            const size_t p0 = env.arr_append_obj(proj_ofs);
            env.set_str(p0, "alias"_hk, "c");
            env.set_str(p0, "prop"_hk, "cname");
            const size_t p1 = env.arr_append_obj(proj_ofs);
            env.set_str(p1, "alias"_hk, "f");
            env.set_str(p1, "prop"_hk, "fname");
            const size_t p2 = env.arr_append_obj(proj_ofs);
            env.set_str(p2, "alias"_hk, "f");
            env.set_str(p2, "prop"_hk, "prio");
        }

        const size_t sorts_ofs = env.set_arr(0, "sorts"_hk);
        {
            const size_t s0 = env.arr_append_obj(sorts_ofs);
            env.set_str(s0, "alias"_hk, "f");
            env.set_str(s0, "prop"_hk, "prio");
            env.set_bool(s0, "asc"_hk, true);
        }

        env.set_i64(0, "offset"_hk, 1);
        env.set_i64(0, "limit"_hk, 2);

        DendronQueryExecutor exec;
        morphe::Buffer out;
        std::string err;
        ASSERT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID, &err), RpcStatus::Ok) << err;

        const auto rows = read_flat_rows(out.view());
        const std::vector<std::vector<std::string>> expected = {
            {"c2", "f1", "30"},
            {"c3", "f5", "40"},
        };
        EXPECT_EQ(rows, expected);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGDendronQuery, ExecLimitsBudgetExceededFailClosed) {
    const std::string dir = "/tmp/test_morphekvg_dendron_budget";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(501, R"({"name":"report_1","size":200,"tag":"std"})");

        const morphe::Buffer pred_buf = encode_report_or_vip_predicate();

        morphe::Buffer env;
        env.init_object();
        const size_t seed_ofs = env.set_obj(0, "seed"_hk);
        env.set_str(seed_ofs, "type"_hk, "nodes");
        const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
        env.arr_append_i64(ids_ofs, 501);
        env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(pred_buf));

        const size_t proj_ofs = env.set_arr(0, "projections"_hk);
        const size_t p0 = env.arr_append_obj(proj_ofs);
        env.set_str(p0, "prop"_hk, "name");

        DendronQueryExecutor exec;
        morphe::Buffer out;
        out.init_object();
        out.set_str(0, "stale"_hk, "must_be_cleared");

        dendron::ExecLimits tight{};
        tight.max_steps = 2;
        tight.max_depth = 32;
        tight.max_loop_iterations = 16;

        std::string err;
        EXPECT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID, &err, tight),
                  RpcStatus::BudgetExceeded);
        EXPECT_EQ(out.size(), 0u);
        EXPECT_FALSE(err.empty());

        // Also verify tight ExecLimits on CompiledLens fails closed with BudgetExceeded
        auto lens_schema = dendron::default_lens_schema();
        const auto lop = [&](std::string_view name) { return *lens_schema->find_op(name); };
        dendron::AstBuilder lb;
        lb.set_schema_fingerprint(lens_schema->fingerprint());
        const auto st_copy = lb.node(lop("lite3.lens.copy_all"), dendron::NodeCategory::Stmt).build();
        const auto st_drop = lb.node(lop("lite3.lens.drop"), dendron::NodeCategory::Stmt)
                                 .attr("key", dendron::Value::from_string_view("tag"))
                                 .build();
        const auto seq_root = lb.node(lop("core.control.seq"), dendron::NodeCategory::Stmt)
                                  .child(st_copy)
                                  .child(st_drop)
                                  .build();
        lb.add_root(seq_root);
        morphe::Buffer lens_buf;
        ASSERT_TRUE(dendron::encode_lite3(lb.build_mutable(), *lens_schema, lens_buf).ok());

        morphe::Buffer lens_env;
        lens_env.init_object();
        const size_t lseed = lens_env.set_obj(0, "seed"_hk);
        lens_env.set_str(lseed, "type"_hk, "nodes");
        const size_t lids = lens_env.set_arr(lseed, "ids"_hk);
        lens_env.arr_append_i64(lids, 501);
        lens_env.set_bytes(0, "lens_l3"_hk, buf_as_bytes(lens_buf));

        out.init_object();
        out.set_str(0, "stale"_hk, "must_be_cleared");
        dendron::ExecLimits tight_lens{};
        tight_lens.max_steps = 1;
        tight_lens.max_depth = 32;
        tight_lens.max_loop_iterations = 16;
        EXPECT_EQ(exec.execute(eng, lens_env.view(), out, INTERNAL_UID, &err, tight_lens),
                  RpcStatus::BudgetExceeded);
        EXPECT_EQ(out.size(), 0u);

        // Also verify tight max_output_bytes fails closed with BudgetExceeded
        out.init_object();
        out.set_str(0, "stale"_hk, "must_be_cleared");
        EXPECT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID, &err, {10000, 32, 1024}, 8),
                  RpcStatus::BudgetExceeded);
        EXPECT_EQ(out.size(), 0u);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGDendronQuery, MalformedEnvelopeAndFingerprintMismatchFailClosed) {
    const std::string dir = "/tmp/test_morphekvg_dendron_malformed";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(601, R"({"name":"report_1","size":200})");
        DendronQueryExecutor exec;

        auto make_dirty_out = []() {
            morphe::Buffer b;
            b.init_object();
            b.set_str(0, "stale"_hk, "dirty");
            return b;
        };

        // 1. Corrupt schema fingerprint in predicate_l3
        {
            morphe::Buffer bad_pred = encode_report_or_vip_predicate();
            bad_pred.set_str(0, "schema_fingerprint"_hk, "0xdeadbeefcafebabe");

            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "nodes");
            const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
            env.arr_append_i64(ids_ofs, 601);
            env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(bad_pred));

            morphe::Buffer out = make_dirty_out();
            std::string err;
            EXPECT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID, &err),
                      RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
            EXPECT_FALSE(err.empty());
        }

        // 2. Corrupt lens_l3 bytes (garbage non-Lite3 payload)
        {
            const std::array<std::byte, 16> junk = {
                std::byte{0xFF}, std::byte{0x01}, std::byte{0x02}, std::byte{0x03},
                std::byte{0x04}, std::byte{0x05}, std::byte{0x06}, std::byte{0x07},
                std::byte{0x08}, std::byte{0x09}, std::byte{0x0A}, std::byte{0x0B},
                std::byte{0x0C}, std::byte{0x0D}, std::byte{0x0E}, std::byte{0x0F},
            };
            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "nodes");
            const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
            env.arr_append_i64(ids_ofs, 601);
            env.set_bytes(0, "lens_l3"_hk, junk);

            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }

        // 3. Malformed root envelope (empty, truncated, and array root instead of object)
        {
            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, morphe::BufferView{}, out), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);

            const std::array<uint8_t, 8> tiny = {1, 2, 3, 4, 5, 6, 7, 8};
            out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, morphe::BufferView(tiny.data(), tiny.size()), out),
                      RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);

            morphe::Buffer arr_root;
            arr_root.init_array();
            arr_root.arr_append_i64(0, 42);
            out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, arr_root.view(), out), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }

        // 4. Forged huge arr_size on projections array
        {
            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "nodes");
            const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
            env.arr_append_i64(ids_ofs, 601);
            const size_t proj_ofs = env.set_arr(0, "projections"_hk);
            const size_t p0 = env.arr_append_obj(proj_ofs);
            env.set_str(p0, "prop"_hk, "name");

            std::vector<uint8_t> raw(env.data(), env.data() + env.size());
            forge_array_size(raw, proj_ofs, 1000000u);

            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, morphe::BufferView(raw.data(), raw.size()), out),
                      RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }

        // 5. NaN numeric bounds in prop_index seed
        {
            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "prop_index");
            env.set_str(seed_ofs, "scope"_hk, "s");
            env.set_str(seed_ofs, "attr"_hk, "a");
            env.set_i64(seed_ofs, "op"_hk, static_cast<int64_t>(PropertyOp::Between));
            env.set_f64(seed_ofs, "num_min"_hk, std::numeric_limits<double>::quiet_NaN());
            env.set_f64(seed_ofs, "num_max"_hk, 100.0);

            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, env.view(), out), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }

        // 6. Negative limit / offset fail-closed
        {
            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "nodes");
            const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
            env.arr_append_i64(ids_ofs, 601);
            env.set_i64(0, "limit"_hk, -5);

            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, env.view(), out), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }

        // 7. Corrupt schema fingerprint in lens_l3
        {
            auto lens_schema = dendron::default_lens_schema();
            dendron::AstBuilder lb;
            lb.set_schema_fingerprint(lens_schema->fingerprint());
            const auto st_copy =
                lb.node(*lens_schema->find_op("lite3.lens.copy_all"), dendron::NodeCategory::Stmt).build();
            lb.add_root(st_copy);
            morphe::Buffer bad_lens;
            ASSERT_TRUE(dendron::encode_lite3(lb.build_mutable(), *lens_schema, bad_lens).ok());
            bad_lens.set_str(0, "schema_fingerprint"_hk, "0x1111222233334444");

            morphe::Buffer env;
            env.init_object();
            const size_t seed_ofs = env.set_obj(0, "seed"_hk);
            env.set_str(seed_ofs, "type"_hk, "nodes");
            const size_t ids_ofs = env.set_arr(seed_ofs, "ids"_hk);
            env.arr_append_i64(ids_ofs, 601);
            env.set_bytes(0, "lens_l3"_hk, buf_as_bytes(bad_lens));

            morphe::Buffer out = make_dirty_out();
            EXPECT_EQ(exec.execute(eng, env.view(), out), RpcStatus::InvalidFrame);
            EXPECT_EQ(out.size(), 0u);
        }
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGDendronQuery, CtxFieldIcaseLikeInEdgeAndGroupingAndPackedNodes) {
    const std::string dir = "/tmp/test_morphekvg_dendron_extra";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(701, R"({"name":"Report_A","dept":"eng","val":10})");
        eng.put_node(702, R"({"name":"report_b","dept":"eng","val":25})");
        eng.put_node(703, R"({"name":"REPORT_C","dept":"ops","val":40})");
        eng.put_node(704, R"({"name":"other","dept":"eng","val":99})");

        constexpr uint64_t kReviewer = 8800;
        eng.put_node(kReviewer, R"({"name":"rev"})");
        eng.add_edge(kReviewer, "APPROVED", 1.0, 701);
        eng.add_edge(kReviewer, "APPROVED", 1.0, 702);
        eng.add_edge(kReviewer, "APPROVED", 1.0, 703);

        // Predicate: like(field("name"), "report__", icase=true) AND has_edge(dir="in", label="APPROVED", ctx_field("reviewer_id"))
        auto schema = morphekvg_row_schema();
        const auto op = [&](std::string_view name) { return *schema->find_op(name); };

        dendron::AstBuilder b;
        b.set_schema_fingerprint(schema->fingerprint());
        const auto f_name = b.node(op("morphekvg.row.field"), dendron::NodeCategory::Expr)
                                .attr("name", dendron::Value::from_string_view("name"))
                                .build();
        const auto like_ic = b.node(op("morphekvg.row.like"), dendron::NodeCategory::Expr)
                                 .attr("pattern", dendron::Value::from_string_view("report__"))
                                 .attr("icase", dendron::Value::from_bool(true))
                                 .child(f_name)
                                 .build();
        const auto ctx_rev = b.node(op("morphekvg.row.ctx_field"), dendron::NodeCategory::Expr)
                                 .attr("name", dendron::Value::from_string_view("reviewer_id"))
                                 .build();
        const auto has_in = b.node(op("morphekvg.row.has_edge"), dendron::NodeCategory::Expr)
                                .attr("label", dendron::Value::from_string_view("APPROVED"))
                                .attr("dir", dendron::Value::from_string_view("in"))
                                .child(ctx_rev)
                                .build();
        const auto root = b.node(op("core.logic.all_of"), dendron::NodeCategory::Expr)
                              .child(like_ic)
                              .child(has_in)
                              .build();
        b.add_root(root);

        morphe::Buffer pred_buf;
        ASSERT_TRUE(dendron::encode_lite3(b.build_mutable(), *schema, pred_buf).ok());

        morphe::Buffer ctx_buf;
        ctx_buf.init_object();
        ctx_buf.set_i64(0, "reviewer_id"_hk, static_cast<int64_t>(kReviewer));

        // Packed LE u64[] seed
        std::vector<uint8_t> packed_ids(4 * sizeof(uint64_t));
        const uint64_t raw_ids[4] = {701, 702, 703, 704};
        for (size_t i = 0; i < 4; ++i) {
            rpc_detail::write_u64_le(packed_ids.data() + i * sizeof(uint64_t), raw_ids[i]);
        }

        morphe::Buffer env;
        env.init_object();
        const size_t seed_ofs = env.set_obj(0, "seed"_hk);
        env.set_str(seed_ofs, "type"_hk, "nodes");
        env.set_bytes(seed_ofs, "ids"_hk,
                      std::span<const std::byte>(reinterpret_cast<const std::byte*>(packed_ids.data()),
                                                 packed_ids.size()));
        env.set_bytes(0, "predicate_l3"_hk, buf_as_bytes(pred_buf));
        env.set_bytes(0, "ctx_l3"_hk, buf_as_bytes(ctx_buf));
        env.set_bool(0, "flat_rows"_hk, false);

        const size_t grp_ofs = env.set_arr(0, "groups"_hk);
        {
            const size_t g0 = env.arr_append_obj(grp_ofs);
            env.set_str(g0, "prop"_hk, "dept");
        }
        const size_t proj_ofs = env.set_arr(0, "projections"_hk);
        {
            const size_t p0 = env.arr_append_obj(proj_ofs);
            env.set_str(p0, "prop"_hk, "dept");
            const size_t p1 = env.arr_append_obj(proj_ofs);
            env.set_str(p1, "prop"_hk, "val");
            env.set_i64(p1, "agg"_hk, static_cast<int64_t>(Query::AggOp::Sum));
        }
        const size_t sorts_ofs = env.set_arr(0, "sorts"_hk);
        {
            const size_t s0 = env.arr_append_obj(sorts_ofs);
            env.set_str(s0, "prop"_hk, "dept");
            env.set_bool(s0, "asc"_hk, true);
        }

        DendronQueryExecutor exec;
        // Concurrent execution safety check across 4 threads
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                for (int iter = 0; iter < 5; ++iter) {
                    morphe::Buffer out;
                    std::string err;
                    ASSERT_EQ(exec.execute(eng, env.view(), out, INTERNAL_UID, &err), RpcStatus::Ok) << err;
                    const auto rows = read_object_rows(out.view());
                    const std::vector<std::vector<std::string>> expected = {
                        {"eng", "35"},
                        {"ops", "40"},
                    };
                    EXPECT_EQ(rows, expected);
                }
            });
        }
        for (auto& th : threads) th.join();
        EXPECT_EQ(exec.predicate_cache_misses() + exec.predicate_cache_hits(), 20u);
        EXPECT_GE(exec.predicate_cache_hits(), 16u);

        // Verify clear_caches forces a fresh miss on next execution
        const uint64_t misses_before = exec.predicate_cache_misses();
        exec.clear_caches();
        morphe::Buffer out_after_clear;
        ASSERT_EQ(exec.execute(eng, env.view(), out_after_clear), RpcStatus::Ok);
        EXPECT_EQ(exec.predicate_cache_misses(), misses_before + 1);
    }

    std::filesystem::remove_all(dir);
}

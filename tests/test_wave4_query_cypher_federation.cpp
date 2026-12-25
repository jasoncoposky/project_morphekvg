#include "morphekvg/cypher.hpp"
#include "morphekvg/federation_resolver.hpp"
#include "morphekvg/query.hpp"
#include "morphekvg/shard_pushdown.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

using namespace morphekvg;

TEST(MorpheKVGWave4, FluentQueryBranchingJoinFiltersGroupSortLimit) {
    const std::string dir = "/tmp/test_morphekvg_wave4_query";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(1, R"({"n":"/zone/home/proj","t":"collection"})");
        eng.put_node(10, R"({"n":"alpha.dat","t":"data_object","size":100,"dept":"bio"})");
        eng.put_node(11, R"({"n":"beta.dat","t":"data_object","size":300,"dept":"bio"})");
        eng.put_node(12, R"({"n":"gamma.dat","t":"data_object","size":500,"dept":"phys"})");
        eng.put_node(20, R"({"t":"replica","rn":0})");
        eng.put_node(21, R"({"t":"replica","rn":1})");
        eng.put_node(22, R"({"t":"replica","rn":2})");

        eng.add_edge(1, "CONTAINS", 1.0, 10);
        eng.add_edge(1, "CONTAINS", 1.0, 11);
        eng.add_edge(1, "CONTAINS", 1.0, 12);
        eng.add_edge(10, "HAS_REPLICA", 1.0, 20);
        eng.add_edge(11, "HAS_REPLICA", 1.0, 21);
        eng.add_edge(12, "HAS_REPLICA", 1.0, 22);

        // 1. iRODS OBJ_STAT branching join: DataObject -> Replica AND DataObject <- Collection
        Query q(&eng);
        auto rows = q.match_id(11, "DataObject")
                     .out("HAS_REPLICA").as("Replica")
                     .from("DataObject").in("CONTAINS").as("Collection")
                     .return_("DataObject", "n")
                     .return_("Replica", "rn")
                     .return_("Collection", "n")
                     .execute();
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].projected_values[0], "beta.dat");
        EXPECT_EQ(rows[0].projected_values[1], "1");
        EXPECT_EQ(rows[0].projected_values[2], "/zone/home/proj");

        // 2. Group-by + Sum/Avg/Count + Order-by + Limit
        Query gq(&eng);
        auto grows = gq.match_id(1, "Collection")
                      .out("CONTAINS").as("Doc")
                      .group_by("Doc", "dept")
                      .return_("Doc", "dept")
                      .return_("Doc", "size", Query::AggOp::Count)
                      .return_("Doc", "size", Query::AggOp::Sum)
                      .return_("Doc", "size", Query::AggOp::Avg)
                      .order_by("Doc", "dept", true)
                      .execute();
        ASSERT_EQ(grows.size(), 2u);
        EXPECT_EQ(grows[0].projected_values[0], "bio");
        EXPECT_EQ(grows[0].projected_values[1], "2");
        EXPECT_EQ(grows[0].projected_values[2], "400");
        EXPECT_EQ(grows[0].projected_values[3], "200");
        EXPECT_EQ(grows[1].projected_values[0], "phys");
        EXPECT_EQ(grows[1].projected_values[1], "1");
        EXPECT_EQ(grows[1].projected_values[2], "500");

        // 3. Compound OR filter + LIKE + pagination
        Query fq(&eng);
        auto frows = fq.match_id(1, "Collection")
                      .out("CONTAINS").as("Doc")
                      .where("Doc", "n", Query::Op::Like, "ALPHA%")
                      .or_where("Doc", "size", Query::Op::Ge, "400")
                      .return_("Doc", "n")
                      .order_by("Doc", "n", true)
                      .offset(1).limit(1)
                      .execute();
        ASSERT_EQ(frows.size(), 1u);
        EXPECT_EQ(frows[0].projected_values[0], "gamma.dat");
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGWave4, ZeroRegexCypherParserEndToEnd) {
    const std::string dir = "/tmp/test_morphekvg_wave4_cypher";
    std::filesystem::remove_all(dir);

    {
        Engine eng(dir, 1);
        eng.put_node(1, R"({"id":"npc_1","type":"npc","name":"jon"})");
        eng.put_node(2, R"({"id":"npc_2","faction":"stark","name":"arya"})");
        eng.put_node(3, R"({"id":"npc_3","faction":"stark","name":"sansa"})");
        eng.put_node(4, R"({"id":"npc_4","faction":"lannister","name":"tyrion"})");
        eng.add_edge(1, "loyalty", 0.9, 2);
        eng.add_edge(1, "loyalty", 0.3, 3);
        eng.add_edge(1, "loyalty", 0.95, 4);

        CypherParser parser(&eng);
        auto rows = parser.execute(
            "MATCH (n {id: 'npc_1', type: 'npc'})-[e:loyalty]->(ally {faction: 'stark'}) "
            "WHERE e.weight >= 0.5 "
            "RETURN ally.name");
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].projected_values[0], "arya");

        EXPECT_THROW((void)parser.execute("INVALID QUERY"), std::runtime_error);
    }

    std::filesystem::remove_all(dir);
}

TEST(MorpheKVGWave4, ShardPushdownScanAndLosslessDistributedMerge) {
    const std::string dir1 = "/tmp/test_morphekvg_wave4_pd1";
    const std::string dir2 = "/tmp/test_morphekvg_wave4_pd2";
    std::filesystem::remove_all(dir1);
    std::filesystem::remove_all(dir2);

    {
        Engine shard1(dir1, 1);
        Engine shard2(dir2, 2);
        shard1.put_node(1, R"({"dept":"bio","bytes":100})");
        shard1.put_node(2, R"({"dept":"bio","bytes":200})");
        shard2.put_node(3, R"({"dept":"bio","bytes":600})");
        shard2.put_node(4, R"({"dept":"phys","bytes":50})");

        ShardScanRequest sreq;
        sreq.prefix = "n:{";
        sreq.predicate = [](morphe::BufferView bv) {
            using namespace morphe::literals;
            return bv.try_get_i64(0, "bytes"_hk).value_or(0) >= 200;
        };
        auto sres = ShardPushdown::scan(shard1, sreq);
        EXPECT_EQ(sres.records_scanned, 2u);
        EXPECT_EQ(sres.records_matched, 1u);

        ShardAggRequest areq;
        areq.prefix = "n:{";
        areq.group_by_field = "dept";
        areq.metrics = {
            {"cnt", AggKind::Count, ""},
            {"sum", AggKind::Sum, "bytes"},
            {"avg", AggKind::Avg, "bytes"},
            {"min", AggKind::Min, "bytes"},
            {"max", AggKind::Max, "bytes"},
        };

        auto a1 = ShardPushdown::aggregate(shard1, areq);
        auto a2 = ShardPushdown::aggregate(shard2, areq);
        auto b1 = a1.to_morphe_buffer(true);
        auto b2 = a2.to_morphe_buffer(true);

        ShardAggResult merged;
        std::vector<morphe::BufferView> parts = {b1.view(), b2.view()};
        ASSERT_TRUE(ShardAggResult::merge_partial_buffers(parts, areq.metrics, merged));
        EXPECT_EQ(merged.records_matched, 4u);
        EXPECT_DOUBLE_EQ(merged.groups["bio"]["cnt"], 3.0);
        EXPECT_DOUBLE_EQ(merged.groups["bio"]["sum"], 900.0);
        EXPECT_DOUBLE_EQ(merged.groups["bio"]["avg"], 300.0);
        EXPECT_DOUBLE_EQ(merged.groups["bio"]["min"], 100.0);
        EXPECT_DOUBLE_EQ(merged.groups["bio"]["max"], 600.0);
        EXPECT_DOUBLE_EQ(merged.groups["phys"]["avg"], 50.0);
    }

    std::filesystem::remove_all(dir1);
    std::filesystem::remove_all(dir2);
}

TEST(MorpheKVGWave4, FederationResolverAndCircuitBreaker) {
    FederationResolver res(10);
    res.register_local_cluster("us-east", 1);
    res.register_federation("eu-west", 2, {"tcp://10.0.2.1:5555"});

    EXPECT_TRUE(res.has_remote_clusters());
    EXPECT_TRUE(res.is_local_cluster(1));
    EXPECT_FALSE(res.is_local_cluster(2));
    EXPECT_TRUE(res.should_broadcast(1));
    EXPECT_FALSE(res.should_broadcast(2));

    const uint64_t local_id = res.parse_uuid("us-east:dataset-alpha");
    const uint64_t remote_id = res.parse_uuid("eu-west:dataset-beta");
    EXPECT_TRUE(res.is_local(local_id));
    EXPECT_FALSE(res.is_local(remote_id));
    EXPECT_EQ(res.get_node_owner(remote_id), 2u);
    EXPECT_EQ(res.parse_uuid("0123456789abcdef"), 0x0123456789abcdefULL);

    // CircuitBreaker state machine verified by morphekvg_federation_resolver.telos
    CircuitBreaker cb(3, 60000);
    EXPECT_EQ(cb.state(), CircuitState::CLOSED);
    EXPECT_TRUE(cb.allow_request());
    cb.record_failure();
    cb.record_failure();
    EXPECT_EQ(cb.state(), CircuitState::CLOSED);
    cb.record_failure();
    EXPECT_EQ(cb.state(), CircuitState::OPEN);
    EXPECT_FALSE(cb.allow_request());
    cb.record_success();
    EXPECT_EQ(cb.state(), CircuitState::CLOSED);
}

#include "morphekvg/morphekvg.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

using namespace morphekvg;

TEST(MorpheKVGWave1, FederationIDAndPagePacking) {
    const uint16_t cluster = 4200;
    const uint64_t local = 0x0000ABCDEF012345ULL;
    const uint64_t packed = FederationID::pack(cluster, local);
    EXPECT_EQ(FederationID::get_cluster(packed), cluster);
    EXPECT_EQ(FederationID::get_local_hash(packed), local);
    EXPECT_LT(FederationID::shard_index(packed), 64u);

    const uint32_t pid = telos_abi::morphekvg_page_encode_id(17, 12345);
    EXPECT_EQ(telos_abi::morphekvg_page_decode_shard(pid), 17u);
    EXPECT_EQ(telos_abi::morphekvg_page_decode_local(pid), 12345u);
    EXPECT_FALSE(telos_abi::morphekvg_page_is_small_in(pid));

    const uint32_t sid = telos_abi::morphekvg_page_encode_small_in_id(63, 777);
    EXPECT_EQ(telos_abi::morphekvg_page_decode_shard(sid), 63u);
    EXPECT_EQ(telos_abi::morphekvg_page_decode_local(sid), 777u);
    EXPECT_TRUE(telos_abi::morphekvg_page_is_small_in(sid));
}

TEST(MorpheKVGWave1, KeyBuilderExactWireParity) {
    EXPECT_EQ(KeyBuilder::node_key(0x0123456789abcdefULL), "n:{0123456789abcdef}");
    EXPECT_EQ(KeyBuilder::node_key(0x42ULL), "n:{0000000000000042}");
    EXPECT_EQ(KeyBuilder::edge_prefix(0x10ULL, "KNOWS"), "e:out:{0000000000000010}:KNOWS:");
    EXPECT_EQ(KeyBuilder::edge_in_prefix(0x20ULL, "KNOWS"), "e:in:{0000000000000020}:KNOWS:");
    EXPECT_EQ(KeyBuilder::edge_in_key(0x20ULL, "KNOWS", 0x10ULL),
              "e:in:{0000000000000020}:KNOWS:{0000000000000010}");
    EXPECT_EQ(KeyBuilder::edge_out_key(0x10ULL, "OWNS", 12.5, 0x20ULL),
              "e:out:{0000000000000010}:OWNS:0000012.5000:{0000000000000020}");
    EXPECT_EQ(KeyBuilder::meta_key("n:{0000000000000042}"), "n:{0000000000000042}:meta");
}

TEST(MorpheKVGWave1, LabelRegistryPersistenceRoundTrip) {
    const std::string p = "/tmp/test_morphekvg_labels.dict";
    std::filesystem::remove(p);
    uint16_t id_knows = 0, id_owns = 0;
    {
        LabelRegistry reg;
        reg.set_dict_path(p);
        id_knows = reg.get_or_register("KNOWS");
        id_owns = reg.get_or_register("OWNS");
        EXPECT_EQ(id_knows, 1u);
        EXPECT_EQ(id_owns, 2u);
        EXPECT_EQ(reg.get_or_register("KNOWS"), id_knows);
        EXPECT_EQ(reg.get_label(id_owns), "OWNS");
        EXPECT_EQ(reg.size(), 2u);
    }
    {
        LabelRegistry reg2;
        reg2.set_dict_path(p);
        EXPECT_EQ(reg2.lookup("KNOWS"), id_knows);
        EXPECT_EQ(reg2.lookup("OWNS"), id_owns);
        EXPECT_EQ(reg2.get_label(id_knows), "KNOWS");
    }
    std::filesystem::remove(p);
}

TEST(MorpheKVGWave1, BinaryEdgeWalEncodeRecoverAndTailTruncation) {
    const std::string p = "/tmp/test_morphekvg_edge.wal";
    std::filesystem::remove(p);
    {
        BinaryEdgeWAL wal(p);
        std::vector<EdgeMutationOp> ops;
        for (uint64_t i = 0; i < 5000; ++i) {
            EdgeMutationOp op;
            op.src_id = i + 1;
            op.dst_id = i + 10000;
            op.hlc_timestamp = 1000 + i;
            op.label_id = static_cast<uint16_t>((i % 7) + 1);
            op.flags = (i % 10 == 0) ? EdgeMutationOp::OP_DELETE : EdgeMutationOp::FLAG_ACTIVE;
            op.weight = static_cast<float>(i) * 0.25f;
            ops.push_back(op);
        }
        wal.append_batch(ops);
        wal.flush();

        // Append 11 corrupt tail bytes to verify clean truncation
        int fd = ::open(p.c_str(), O_WRONLY | O_APPEND);
        ASSERT_GE(fd, 0);
        const char junk[] = "corrupttail";
        ASSERT_EQ(::write(fd, junk, 11), 11);
        ::close(fd);

        size_t count = 0;
        const size_t n = wal.recover([&](const EdgeMutationOp& rec) {
            ASSERT_LT(count, ops.size());
            EXPECT_EQ(rec, ops[count]);
            ++count;
        });
        EXPECT_EQ(n, ops.size());
    }
    std::filesystem::remove(p);
}

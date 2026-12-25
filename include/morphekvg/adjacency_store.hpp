#pragma once

#include "morphekvg/morphekvg.hpp"
#include "morphekvg/simd_filter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace morphekvg {

struct alignas(8) VertexRecord {
    static constexpr uint32_t FLAG_PROMOTED = 1u << 31;
    static constexpr uint32_t DEGREE_MASK = ~FLAG_PROMOTED;

    uint32_t out_degree{0};
    uint32_t in_degree{0};
    union {
        PackedEdge inline_edge; // Inlined edge when out_degree > 0 && !is_promoted()
        struct {
            uint32_t out_block_id; // 1-indexed into page_pool (0 = none)
            uint32_t in_block_id;  // 1-indexed into page_pool / small_in_pool (0 = none)
            uint64_t page_offset;
        } ext;
    };

    VertexRecord() noexcept : out_degree(0), in_degree(0) {
        ext.out_block_id = 0;
        ext.in_block_id = 0;
        ext.page_offset = 0;
    }

    [[nodiscard]] bool is_promoted() const noexcept {
        return (out_degree & FLAG_PROMOTED) != 0;
    }

    [[nodiscard]] bool is_inlined() const noexcept {
        return !is_promoted() && (out_degree > 0);
    }

    [[nodiscard]] uint32_t get_out_degree() const noexcept {
        return out_degree & DEGREE_MASK;
    }
};

static_assert(sizeof(VertexRecord) == 32, "VertexRecord must be exactly 32 bytes");
static_assert(alignof(VertexRecord) == 8, "VertexRecord must be 8-byte aligned");
static_assert(std::is_trivially_copyable_v<VertexRecord>, "VertexRecord must be trivially copyable");

struct alignas(64) AdjacencyPage {
    static constexpr uint32_t CAPACITY = 170; // 170 * 24 = 4080B + 16B header = 4096B (4KB)
    uint32_t count{0};
    uint32_t next_page_id{0};
    uint32_t version{0};
    uint32_t tombstone_count{0};
    PackedEdge edges[CAPACITY];

    AdjacencyPage() noexcept : count(0), next_page_id(0), version(0), tombstone_count(0) {}
};

static_assert(sizeof(AdjacencyPage) == 4096, "AdjacencyPage must be exactly 4096 bytes");
static_assert(alignof(AdjacencyPage) == 64, "AdjacencyPage must be 64-byte aligned");

class AdjacencyStore {
public:
    static constexpr size_t NUM_SHARDS = 64;
    static constexpr uint32_t kSmallInFlag = 1u << 23;
    static constexpr uint32_t kLocalPageMask = 0x007FFFFFu;

    [[nodiscard]] static constexpr uint32_t decode_shard_index(uint32_t page_id) noexcept {
        return (page_id >> 24) & 0xFFu;
    }

    [[nodiscard]] static constexpr bool is_small_in_id(uint32_t block_id) noexcept {
        return (block_id & kSmallInFlag) != 0;
    }

    [[nodiscard]] static constexpr uint32_t decode_local_page_id(uint32_t page_id) noexcept {
        return page_id & kLocalPageMask;
    }

    [[nodiscard]] static constexpr uint32_t encode_page_id(size_t shard_idx, uint32_t local_idx) noexcept {
        return (static_cast<uint32_t>(shard_idx) << 24) | (local_idx & kLocalPageMask);
    }

    [[nodiscard]] static constexpr uint32_t encode_small_in_id(size_t shard_idx, uint32_t local_idx) noexcept {
        return (static_cast<uint32_t>(shard_idx) << 24) | kSmallInFlag | (local_idx & kLocalPageMask);
    }

    // Matches Z3-proved morphekvg_shard_index (SplitMix64 & 63) with zero cross-TU call overhead.
    [[nodiscard]] static constexpr size_t shard_index(uint64_t id) noexcept {
        uint64_t x = id;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x & (NUM_SHARDS - 1));
    }

    struct IncidentEdgeRecord {
        uint64_t src_id{0};
        uint64_t dst_id{0};
        uint16_t label_id{0};
        uint16_t flags{0};
        float weight{1.0f};
    };

    class PagePool {
    public:
        static constexpr size_t CHUNK_SIZE = 512; // 512 * 4KB = 2MB THP-aligned chunk

        PagePool() { allocate_page(); } // Index 0 reserved as null page

        ~PagePool() {
            for (auto* chunk : chunks_) {
                ::munmap(chunk, sizeof(AdjacencyPage) * CHUNK_SIZE);
            }
        }

        PagePool(const PagePool&) = delete;
        PagePool& operator=(const PagePool&) = delete;

        uint32_t allocate_page() {
            const uint32_t id = static_cast<uint32_t>(size_);
            const size_t chunk_idx = id / CHUNK_SIZE;
            if (chunk_idx >= chunks_.size()) {
                void* ptr = ::mmap(nullptr, sizeof(AdjacencyPage) * CHUNK_SIZE,
                                   PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (ptr == MAP_FAILED) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
                ::madvise(ptr, sizeof(AdjacencyPage) * CHUNK_SIZE, MADV_HUGEPAGE);
#endif
                chunks_.push_back(static_cast<AdjacencyPage*>(ptr));
            }
            size_++;
            auto& page = chunks_[chunk_idx][id % CHUNK_SIZE];
            uint64_t* h = reinterpret_cast<uint64_t*>(&page);
            h[0] = 0;
            h[1] = 0;
            return id;
        }

        [[nodiscard]] size_t size() const noexcept { return size_; }
        [[nodiscard]] AdjacencyPage& operator[](size_t index) noexcept {
            return chunks_[index / CHUNK_SIZE][index % CHUNK_SIZE];
        }
        [[nodiscard]] const AdjacencyPage& operator[](size_t index) const noexcept {
            return chunks_[index / CHUNK_SIZE][index % CHUNK_SIZE];
        }

    private:
        std::vector<AdjacencyPage*> chunks_;
        size_t size_{0};
    };

    class FlatVertexMap {
    public:
        static constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();

        struct Entry {
            uint64_t first{kEmptyKey};
            VertexRecord second;
        };

        class const_iterator {
        public:
            const_iterator(const Entry* cur, const Entry* end_ptr, const Entry* sentinel) noexcept
                : cur_(cur), end_(end_ptr), sentinel_(sentinel) {
                advance_to_occupied();
            }
            const Entry& operator*() const noexcept { return cur_ ? *cur_ : *sentinel_; }
            const Entry* operator->() const noexcept { return cur_ ? cur_ : sentinel_; }
            const_iterator& operator++() noexcept {
                if (cur_) {
                    ++cur_;
                    advance_to_occupied();
                } else {
                    sentinel_ = nullptr;
                }
                return *this;
            }
            bool operator==(const const_iterator& o) const noexcept {
                return cur_ == o.cur_ && sentinel_ == o.sentinel_;
            }
            bool operator!=(const const_iterator& o) const noexcept { return !(*this == o); }
            friend bool operator==(const Entry* p, const const_iterator& o) noexcept {
                return p == o.cur_ && o.sentinel_ == nullptr;
            }

        private:
            void advance_to_occupied() noexcept {
                while (cur_ < end_ && cur_->first == kEmptyKey) ++cur_;
                if (cur_ >= end_) cur_ = nullptr;
            }
            const Entry* cur_{nullptr};
            const Entry* end_{nullptr};
            const Entry* sentinel_{nullptr};
        };

        FlatVertexMap() { rehash(64); }

        void reserve(size_t n) {
            const size_t needed = n * 2;
            if (needed > slots_.size()) {
                size_t cap = 64;
                while (cap < needed) cap <<= 1;
                rehash(cap);
            }
        }

        [[nodiscard]] const Entry* find(uint64_t key) const noexcept {
            if (key == kEmptyKey) return has_sentinel_ ? &sentinel_ : nullptr;
            const size_t mask = slots_.size() - 1;
            size_t idx = hash_key(key) & mask;
            for (;;) {
                const Entry& e = slots_[idx];
                if (e.first == key) return &e;
                if (e.first == kEmptyKey) return nullptr;
                idx = (idx + 1) & mask;
            }
        }

        [[nodiscard]] Entry* find(uint64_t key) noexcept {
            return const_cast<Entry*>(static_cast<const FlatVertexMap*>(this)->find(key));
        }

        VertexRecord& operator[](uint64_t key) {
            if (key == kEmptyKey) {
                if (!has_sentinel_) {
                    sentinel_.first = kEmptyKey;
                    sentinel_.second = VertexRecord();
                    has_sentinel_ = true;
                }
                return sentinel_.second;
            }
            if ((size_ + 1) * 2 > slots_.size()) rehash(slots_.size() * 2);
            const size_t mask = slots_.size() - 1;
            size_t idx = hash_key(key) & mask;
            for (;;) {
                Entry& e = slots_[idx];
                if (e.first == key) return e.second;
                if (e.first == kEmptyKey) {
                    e.first = key;
                    e.second = VertexRecord();
                    ++size_;
                    return e.second;
                }
                idx = (idx + 1) & mask;
            }
        }

        [[nodiscard]] const_iterator begin() const noexcept {
            return const_iterator(slots_.data(), slots_.data() + slots_.size(),
                                  has_sentinel_ ? &sentinel_ : nullptr);
        }
        [[nodiscard]] const_iterator end() const noexcept {
            return const_iterator(nullptr, nullptr, nullptr);
        }

    private:
        static size_t hash_key(uint64_t x) noexcept {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return static_cast<size_t>(x);
        }

        void rehash(size_t new_cap) {
            std::vector<Entry> next(new_cap);
            const size_t mask = new_cap - 1;
            for (const Entry& old : slots_) {
                if (old.first == kEmptyKey) continue;
                size_t idx = hash_key(old.first) & mask;
                while (next[idx].first != kEmptyKey) idx = (idx + 1) & mask;
                next[idx] = old;
            }
            slots_.swap(next);
        }

        std::vector<Entry> slots_;
        size_t size_{0};
        bool has_sentinel_{false};
        Entry sentinel_{};
    };

    struct alignas(64) SmallInBlock {
        static constexpr uint32_t CAPACITY = 2;
        uint32_t count{0};
        uint32_t reserved0{0};
        PackedEdge edges[CAPACITY];
        uint64_t reserved1{0};
    };
    static_assert(sizeof(SmallInBlock) == 64, "SmallInBlock must be exactly 64 bytes");

    class SmallInPool {
    public:
        static constexpr size_t CHUNK_SIZE = 1024; // 64KB chunk

        SmallInPool() { allocate_block(); } // Reserve index 0

        uint32_t allocate_block() {
            const uint32_t id = static_cast<uint32_t>(size_);
            const size_t chunk_idx = id / CHUNK_SIZE;
            if (chunk_idx >= chunks_.size()) {
                chunks_.push_back(std::make_unique<SmallInBlock[]>(CHUNK_SIZE));
            }
            size_++;
            chunks_[chunk_idx][id % CHUNK_SIZE].count = 0;
            return id;
        }

        [[nodiscard]] size_t size() const noexcept { return size_; }
        [[nodiscard]] SmallInBlock& operator[](size_t index) noexcept {
            return chunks_[index / CHUNK_SIZE][index % CHUNK_SIZE];
        }
        [[nodiscard]] const SmallInBlock& operator[](size_t index) const noexcept {
            return chunks_[index / CHUNK_SIZE][index % CHUNK_SIZE];
        }

    private:
        std::vector<std::unique_ptr<SmallInBlock[]>> chunks_;
        size_t size_{0};
    };

    struct EdgeSlotRef {
        uint32_t local_page_id{0};
        uint16_t slot_idx{0};
        bool operator==(const EdgeSlotRef&) const noexcept = default;
    };

    struct SupernodeKey {
        uint64_t target_id{0};
        uint16_t label_id{0};
        bool operator==(const SupernodeKey&) const noexcept = default;
    };

    struct SupernodeKeyHash {
        size_t operator()(const SupernodeKey& k) const noexcept {
            uint64_t x = k.target_id ^ (static_cast<uint64_t>(k.label_id) * 0x9e3779b97f4a7c15ULL);
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return static_cast<size_t>(x);
        }
    };

    struct SupernodeSlotBucket {
        EdgeSlotRef first{};
        bool has_first{false};
        std::vector<EdgeSlotRef> extra;

        void add(EdgeSlotRef ref) {
            if (!has_first) {
                first = ref;
                has_first = true;
            } else {
                extra.push_back(ref);
            }
        }

        bool remove(EdgeSlotRef ref) noexcept {
            if (has_first && first == ref) {
                if (!extra.empty()) {
                    first = extra.back();
                    extra.pop_back();
                } else {
                    has_first = false;
                }
                return true;
            }
            for (size_t i = 0; i < extra.size(); ++i) {
                if (extra[i] == ref) {
                    extra[i] = extra.back();
                    extra.pop_back();
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] bool empty() const noexcept { return !has_first && extra.empty(); }
    };

    struct SupernodeState {
        uint32_t tail_local_page_id{0};
        std::unordered_map<SupernodeKey, SupernodeSlotBucket, SupernodeKeyHash> slots;
        std::vector<EdgeSlotRef> tombstones;
    };

    struct alignas(64) Shard {
        mutable SharedSpinLock mutex;
        FlatVertexMap directory;
        PagePool page_pool;
        SmallInPool small_in_pool;
        std::unordered_map<uint64_t, SupernodeState> super_out;
        std::unordered_map<uint64_t, SupernodeState> super_in;

        Shard() { directory.reserve(4096); }
    };

    AdjacencyStore() = default;
    ~AdjacencyStore() = default;
    AdjacencyStore(const AdjacencyStore&) = delete;
    AdjacencyStore& operator=(const AdjacencyStore&) = delete;

    bool add_edge(uint64_t src_id, uint64_t dst_id, uint16_t label_id,
                  float weight = 1.0f, uint16_t flags = PackedEdge::FLAG_ACTIVE,
                  uint32_t prop_index = 0, uint64_t hlc = 0) {
        (void)prop_index;
        PackedEdge edge;
        edge.target_id = dst_id;
        edge.label_id = label_id;
        edge.flags = static_cast<uint16_t>(flags | PackedEdge::FLAG_ACTIVE);
        edge.weight = weight;
        edge.hlc_timestamp = hlc;

        const size_t s_src = shard_index(src_id);
        const size_t s_dst = shard_index(dst_id);

        auto update_src = [s_src, src_id, &edge](Shard& shard) -> bool {
            VertexRecord& v = shard.directory[src_id];
            if (!v.is_promoted() && (v.out_degree & VertexRecord::DEGREE_MASK) == 0 && v.in_degree == 0) {
                v.inline_edge = edge;
                v.out_degree = 1;
                return true;
            }
            if (v.is_inlined()) {
                if (v.inline_edge.is_active() &&
                    v.inline_edge.target_id == edge.target_id &&
                    v.inline_edge.label_id == edge.label_id &&
                    same_edge_weight(v.inline_edge.weight, edge.weight)) {
                    update_existing_edge_in_place(v.inline_edge, edge);
                    return false;
                }
                const PackedEdge old_inline = v.inline_edge;
                const uint32_t local_id = shard.page_pool.allocate_page();
                auto& page = shard.page_pool[local_id];
                page.edges[0] = old_inline;
                page.edges[1] = edge;
                page.count = 2;
                page.next_page_id = 0;

                v.ext.out_block_id = encode_page_id(s_src, local_id);
                v.ext.in_block_id = 0;
                v.ext.page_offset = 0;
                v.out_degree = 2u | VertexRecord::FLAG_PROMOTED;
                return true;
            }
            if (!v.is_promoted()) {
                v.ext.out_block_id = 0;
                v.ext.in_block_id = 0;
                v.ext.page_offset = 0;
                v.out_degree |= VertexRecord::FLAG_PROMOTED;
            }
            if (v.ext.out_block_id == 0) {
                const uint32_t local_id = shard.page_pool.allocate_page();
                auto& page = shard.page_pool[local_id];
                page.edges[0] = edge;
                page.count = 1;
                page.next_page_id = 0;
                v.ext.out_block_id = encode_page_id(s_src, local_id);
                v.out_degree = 1u | VertexRecord::FLAG_PROMOTED;
                return true;
            }
            if (add_edge_to_page_chain(shard, s_src, src_id, v.ext.out_block_id, edge, shard.super_out)) {
                v.out_degree = ((v.out_degree & VertexRecord::DEGREE_MASK) + 1u) | VertexRecord::FLAG_PROMOTED;
                return true;
            }
            return false;
        };

        auto update_dst = [s_dst, dst_id, src_id, &edge](Shard& shard) {
            PackedEdge in_edge = edge;
            in_edge.target_id = src_id;

            VertexRecord& v = shard.directory[dst_id];
            if (v.is_inlined()) {
                const PackedEdge old_inline = v.inline_edge;
                const uint32_t out_local = shard.page_pool.allocate_page();
                auto& out_page = shard.page_pool[out_local];
                out_page.edges[0] = old_inline;
                out_page.count = 1;
                out_page.next_page_id = 0;
                v.ext.out_block_id = encode_page_id(s_dst, out_local);
                v.ext.in_block_id = 0;
                v.ext.page_offset = 0;
                v.out_degree = (v.out_degree & VertexRecord::DEGREE_MASK) | VertexRecord::FLAG_PROMOTED;
            } else {
                if (!v.is_promoted()) {
                    v.ext.out_block_id = 0;
                    v.ext.in_block_id = 0;
                    v.ext.page_offset = 0;
                }
                v.out_degree |= VertexRecord::FLAG_PROMOTED;
            }

            if (v.ext.in_block_id == 0) {
                const uint32_t small_id = shard.small_in_pool.allocate_block();
                auto& blk = shard.small_in_pool[small_id];
                blk.edges[0] = in_edge;
                blk.count = 1;
                v.ext.in_block_id = encode_small_in_id(s_dst, small_id);
                v.in_degree = 1;
            } else if (is_small_in_id(v.ext.in_block_id)) {
                const uint32_t p_shard = decode_shard_index(v.ext.in_block_id);
                const uint32_t small_id = decode_local_page_id(v.ext.in_block_id);
                if (p_shard == s_dst && small_id < shard.small_in_pool.size()) {
                    auto& blk = shard.small_in_pool[small_id];
                    PackedEdge* first_tombstone = nullptr;
                    for (uint32_t i = 0; i < blk.count; ++i) {
                        if (blk.edges[i].is_active()) {
                            if (blk.edges[i].target_id == in_edge.target_id &&
                                blk.edges[i].label_id == in_edge.label_id &&
                                same_edge_weight(blk.edges[i].weight, in_edge.weight)) {
                                update_existing_edge_in_place(blk.edges[i], in_edge);
                                return;
                            }
                        } else if (first_tombstone == nullptr) {
                            first_tombstone = &blk.edges[i];
                        }
                    }
                    if (first_tombstone != nullptr) {
                        *first_tombstone = in_edge;
                    } else if (blk.count < SmallInBlock::CAPACITY) {
                        blk.edges[blk.count++] = in_edge;
                    } else {
                        const uint32_t in_local = shard.page_pool.allocate_page();
                        auto& in_page = shard.page_pool[in_local];
                        uint32_t tombs = 0;
                        for (uint32_t i = 0; i < blk.count; ++i) {
                            in_page.edges[i] = blk.edges[i];
                            if (!blk.edges[i].is_active()) tombs++;
                        }
                        in_page.edges[blk.count] = in_edge;
                        in_page.count = blk.count + 1;
                        in_page.next_page_id = 0;
                        in_page.tombstone_count = tombs;
                        v.ext.in_block_id = encode_page_id(s_dst, in_local);
                    }
                    v.in_degree++;
                }
            } else {
                if (add_edge_to_page_chain(shard, s_dst, dst_id, v.ext.in_block_id, in_edge, shard.super_in)) {
                    v.in_degree++;
                }
            }
        };

        if (s_src == s_dst) {
            std::unique_lock lock(shards_[s_src].mutex);
            const bool inserted = update_src(shards_[s_src]);
            update_dst(shards_[s_src]);
            return inserted;
        }
        const size_t first = std::min(s_src, s_dst);
        const size_t second = std::max(s_src, s_dst);
        std::unique_lock lock1(shards_[first].mutex);
        std::unique_lock lock2(shards_[second].mutex);
        const bool inserted = update_src(shards_[s_src]);
        update_dst(shards_[s_dst]);
        return inserted;
    }

    bool del_edge(uint64_t src_id, uint64_t dst_id, uint16_t label_id,
                  float weight = -1.0f,
                  uint16_t* out_removed_flags = nullptr,
                  float* out_removed_weight = nullptr) {
        const size_t s_src = shard_index(src_id);
        const size_t s_dst = shard_index(dst_id);
        bool found = false;
        float matched_weight = weight;

        auto do_del = [&](Shard& shard_src, Shard& shard_dst) {
            if (auto* it = shard_src.directory.find(src_id); it != nullptr) {
                auto& v = it->second;
                if (v.is_inlined()) {
                    if (v.inline_edge.target_id == dst_id &&
                        v.inline_edge.label_id == label_id &&
                        (weight < 0.0f || same_edge_weight(v.inline_edge.weight, weight)) &&
                        v.inline_edge.is_active()) {
                        if (out_removed_flags) *out_removed_flags = v.inline_edge.flags;
                        matched_weight = v.inline_edge.weight;
                        if (out_removed_weight) *out_removed_weight = matched_weight;
                        v.inline_edge.set_active(false);
                        found = true;
                        v.out_degree = 0;
                        v.ext.out_block_id = 0;
                        v.ext.in_block_id = 0;
                        v.ext.page_offset = 0;
                    }
                } else if (v.is_promoted() && v.ext.out_block_id > 0) {
                    if (del_edge_from_page_chain(shard_src, s_src, src_id, v.ext.out_block_id,
                                                 dst_id, label_id, weight, weight < 0.0f,
                                                 shard_src.super_out, out_removed_flags, &matched_weight)) {
                        if (out_removed_weight) *out_removed_weight = matched_weight;
                        found = true;
                        const uint32_t current_deg = v.out_degree & VertexRecord::DEGREE_MASK;
                        if (current_deg > 0) {
                            v.out_degree = (current_deg - 1u) | (v.out_degree & VertexRecord::FLAG_PROMOTED);
                        }
                    }
                }
            }

            if (found) {
                if (auto* it = shard_dst.directory.find(dst_id); it != nullptr) {
                    auto& v = it->second;
                    if (v.is_promoted() && v.ext.in_block_id > 0) {
                        const uint32_t curr_id = v.ext.in_block_id;
                        if (is_small_in_id(curr_id)) {
                            const uint32_t p_shard = decode_shard_index(curr_id);
                            const uint32_t small_id = decode_local_page_id(curr_id);
                            if (p_shard == s_dst && small_id < shard_dst.small_in_pool.size()) {
                                auto& blk = shard_dst.small_in_pool[small_id];
                                for (uint32_t i = 0; i < blk.count; ++i) {
                                    if (blk.edges[i].target_id == src_id &&
                                        blk.edges[i].label_id == label_id &&
                                        same_edge_weight(blk.edges[i].weight, matched_weight) &&
                                        blk.edges[i].is_active()) {
                                        blk.edges[i].set_active(false);
                                        if (v.in_degree > 0) v.in_degree--;
                                        break;
                                    }
                                }
                            }
                        } else {
                            if (del_edge_from_page_chain(shard_dst, s_dst, dst_id, curr_id,
                                                         src_id, label_id, matched_weight, false,
                                                         shard_dst.super_in, nullptr, nullptr)) {
                                if (v.in_degree > 0) v.in_degree--;
                            }
                        }
                    }
                }
            }
        };

        if (s_src == s_dst) {
            std::unique_lock lock(shards_[s_src].mutex);
            do_del(shards_[s_src], shards_[s_src]);
        } else {
            const size_t first = std::min(s_src, s_dst);
            const size_t second = std::max(s_src, s_dst);
            std::unique_lock lock1(shards_[first].mutex);
            std::unique_lock lock2(shards_[second].mutex);
            do_del(shards_[s_src], shards_[s_dst]);
        }
        return found;
    }

    [[nodiscard]] std::vector<IncidentEdgeRecord> remove_vertex(uint64_t id) {
        std::vector<IncidentEdgeRecord> removed;
        for (int pass = 0; pass < 4; ++pass) {
            auto out_edges = get_outgoing_edges_snapshot(id);
            auto in_edges = get_incoming_edges_snapshot(id);
            if (out_edges.empty() && in_edges.empty()) break;
            if (removed.empty()) removed.reserve(out_edges.size() + in_edges.size());
            bool any = false;
            for (const auto& pe : out_edges) {
                uint16_t rflags = 0;
                float rweight = pe.weight;
                if (del_edge(id, pe.target_id, pe.label_id, pe.weight, &rflags, &rweight)) {
                    removed.push_back(IncidentEdgeRecord{id, pe.target_id, pe.label_id, rflags, rweight});
                    any = true;
                }
            }
            for (const auto& pe : in_edges) {
                uint16_t rflags = 0;
                float rweight = pe.weight;
                if (del_edge(pe.target_id, id, pe.label_id, pe.weight, &rflags, &rweight)) {
                    removed.push_back(IncidentEdgeRecord{pe.target_id, id, pe.label_id, rflags, rweight});
                    any = true;
                }
            }
            if (!any) break;
        }
        return removed;
    }

    template <typename ReserveFn, typename VisitFn>
    void snapshot_active_edges(ReserveFn&& reserve_fn, VisitFn&& visitor) const {
        std::array<std::shared_lock<SharedSpinLock>, NUM_SHARDS> locks;
        for (size_t s_idx = 0; s_idx < NUM_SHARDS; ++s_idx) {
            locks[s_idx] = std::shared_lock<SharedSpinLock>(shards_[s_idx].mutex);
        }
        size_t total = 0;
        for (size_t s_idx = 0; s_idx < NUM_SHARDS; ++s_idx) {
            for (const auto& [_, v] : shards_[s_idx].directory) total += v.get_out_degree();
        }
        reserve_fn(total);
        for (size_t s_idx = 0; s_idx < NUM_SHARDS; ++s_idx) {
            const auto& shard = shards_[s_idx];
            for (const auto& [src_id, v] : shard.directory) {
                if (v.is_inlined()) {
                    if (v.inline_edge.is_active()) visitor(src_id, v.inline_edge);
                    continue;
                }
                if (!v.is_promoted()) continue;
                uint32_t curr_id = v.ext.out_block_id;
                while (curr_id != 0) {
                    const uint32_t p_shard = decode_shard_index(curr_id);
                    const uint32_t p_local = decode_local_page_id(curr_id);
                    if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
                    const auto& page = shard.page_pool[p_local];
                    if (page.next_page_id == curr_id) break;
                    for (uint32_t i = 0; i < page.count; ++i) {
                        if (page.edges[i].is_active()) visitor(src_id, page.edges[i]);
                    }
                    curr_id = page.next_page_id;
                }
            }
        }
    }

    template <typename F>
    void for_each_active_edge(F&& visitor) const {
        for (size_t s_idx = 0; s_idx < NUM_SHARDS; ++s_idx) {
            const auto& shard = shards_[s_idx];
            std::shared_lock lock(shard.mutex);
            for (const auto& [src_id, v] : shard.directory) {
                if (v.is_inlined()) {
                    if (v.inline_edge.is_active()) visitor(src_id, v.inline_edge);
                    continue;
                }
                if (!v.is_promoted()) continue;
                uint32_t curr_id = v.ext.out_block_id;
                while (curr_id != 0) {
                    const uint32_t p_shard = decode_shard_index(curr_id);
                    const uint32_t p_local = decode_local_page_id(curr_id);
                    if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
                    const auto& page = shard.page_pool[p_local];
                    if (page.next_page_id == curr_id) break;
                    for (uint32_t i = 0; i < page.count; ++i) {
                        if (page.edges[i].is_active()) visitor(src_id, page.edges[i]);
                    }
                    curr_id = page.next_page_id;
                }
            }
        }
    }

    [[nodiscard]] size_t total_active_edges() const noexcept {
        size_t total = 0;
        for (size_t s_idx = 0; s_idx < NUM_SHARDS; ++s_idx) {
            const auto& shard = shards_[s_idx];
            std::shared_lock lock(shard.mutex);
            for (const auto& [_, v] : shard.directory) total += v.get_out_degree();
        }
        return total;
    }

    template <typename F>
    void for_each_outgoing_edge(uint64_t src_id, F&& visitor) const {
        const size_t s_idx = shard_index(src_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        if (it == nullptr) return;
        const auto& v = it->second;
        if (v.is_inlined()) {
            visitor(v.inline_edge);
            return;
        }
        if (!v.is_promoted()) return;
        uint32_t curr_id = v.ext.out_block_id;
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
            const auto& page = shard.page_pool[p_local];
            if (page.next_page_id == curr_id) break;
            for (uint32_t i = 0; i < page.count; ++i) visitor(page.edges[i]);
            curr_id = page.next_page_id;
        }
    }

    template <typename F>
    void for_each_incoming_edge(uint64_t dst_id, F&& visitor) const {
        const size_t s_idx = shard_index(dst_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(dst_id);
        if (it == nullptr) return;
        const auto& v = it->second;
        if (!v.is_promoted()) return;
        uint32_t curr_id = v.ext.in_block_id;
        if (is_small_in_id(curr_id)) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard == s_idx && p_local < shard.small_in_pool.size()) {
                const auto& blk = shard.small_in_pool[p_local];
                for (uint32_t i = 0; i < blk.count; ++i) visitor(blk.edges[i]);
            }
            return;
        }
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
            const auto& page = shard.page_pool[p_local];
            if (page.next_page_id == curr_id) break;
            for (uint32_t i = 0; i < page.count; ++i) visitor(page.edges[i]);
            curr_id = page.next_page_id;
        }
    }

    [[nodiscard]] std::vector<PackedEdge> get_outgoing_edges_snapshot(uint64_t src_id) const {
        std::vector<PackedEdge> result;
        const size_t s_idx = shard_index(src_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        if (it == nullptr) return result;
        const auto& v = it->second;
        result.reserve(v.get_out_degree());
        if (v.is_inlined()) {
            if (v.inline_edge.is_active()) result.push_back(v.inline_edge);
            return result;
        }
        if (!v.is_promoted()) return result;
        uint32_t curr_id = v.ext.out_block_id;
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
            const auto& page = shard.page_pool[p_local];
            if (page.next_page_id == curr_id) break;
            if (page.tombstone_count == 0) {
                result.insert(result.end(), page.edges, page.edges + page.count);
            } else {
                for (uint32_t i = 0; i < page.count; ++i) {
                    if (page.edges[i].is_active()) result.push_back(page.edges[i]);
                }
            }
            curr_id = page.next_page_id;
        }
        return result;
    }

    [[nodiscard]] std::vector<PackedEdge> get_incoming_edges_snapshot(uint64_t dst_id) const {
        std::vector<PackedEdge> result;
        const size_t s_idx = shard_index(dst_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(dst_id);
        if (it == nullptr) return result;
        const auto& v = it->second;
        result.reserve(v.in_degree);
        if (!v.is_promoted()) return result;
        uint32_t curr_id = v.ext.in_block_id;
        if (is_small_in_id(curr_id)) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t small_id = decode_local_page_id(curr_id);
            if (p_shard == s_idx && small_id < shard.small_in_pool.size()) {
                const auto& blk = shard.small_in_pool[small_id];
                for (uint32_t i = 0; i < blk.count; ++i) {
                    if (blk.edges[i].is_active()) result.push_back(blk.edges[i]);
                }
            }
            return result;
        }
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
            const auto& page = shard.page_pool[p_local];
            if (page.next_page_id == curr_id) break;
            if (page.tombstone_count == 0) {
                result.insert(result.end(), page.edges, page.edges + page.count);
            } else {
                for (uint32_t i = 0; i < page.count; ++i) {
                    if (page.edges[i].is_active()) result.push_back(page.edges[i]);
                }
            }
            curr_id = page.next_page_id;
        }
        return result;
    }

    void filter_outgoing_edges(uint64_t src_id, uint16_t target_label, float min_weight,
                               std::vector<uint64_t>& out_neighbors) const {
        const size_t s_idx = shard_index(src_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        if (it == nullptr) return;
        const auto& v = it->second;
        if (v.is_inlined()) {
            if (v.inline_edge.is_active() &&
                (target_label == 0 || v.inline_edge.label_id == target_label) &&
                v.inline_edge.weight >= min_weight) {
                out_neighbors.push_back(v.inline_edge.target_id);
            }
            return;
        }
        if (!v.is_promoted()) return;
        out_neighbors.reserve(out_neighbors.size() + v.get_out_degree());
        uint32_t curr_id = v.ext.out_block_id;
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t p_local = decode_local_page_id(curr_id);
            if (p_shard != s_idx || p_local >= shard.page_pool.size()) break;
            const auto& page = shard.page_pool[p_local];
            if (page.next_page_id == curr_id) break;
            if (page.count == 1) {
                const auto& e = page.edges[0];
                if (e.is_active() && (target_label == 0 || e.label_id == target_label) && e.weight >= min_weight) {
                    out_neighbors.push_back(e.target_id);
                }
            } else {
                SIMDFilter::filter_edges(std::span<const PackedEdge>(page.edges, page.count),
                                         target_label, min_weight, out_neighbors);
            }
            curr_id = page.next_page_id;
        }
    }

    [[nodiscard]] std::span<const PackedEdge> get_outgoing_edges(uint64_t src_id) const noexcept {
        const size_t s_idx = shard_index(src_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        if (it == nullptr) return {};
        const auto& v = it->second;
        if (v.is_inlined()) return std::span<const PackedEdge>(&v.inline_edge, 1);
        if (v.is_promoted() && v.ext.out_block_id > 0) {
            const uint32_t p_shard = decode_shard_index(v.ext.out_block_id);
            const uint32_t local_id = decode_local_page_id(v.ext.out_block_id);
            if (p_shard == s_idx && local_id < shard.page_pool.size()) {
                return std::span<const PackedEdge>(shard.page_pool[local_id].edges,
                                                   shard.page_pool[local_id].count);
            }
        }
        return {};
    }

    [[nodiscard]] std::span<const PackedEdge> get_incoming_edges(uint64_t dst_id) const noexcept {
        const size_t s_idx = shard_index(dst_id);
        const auto& shard = shards_[s_idx];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(dst_id);
        if (it == nullptr) return {};
        const auto& v = it->second;
        if (!v.is_promoted() || v.ext.in_block_id == 0) return {};
        const uint32_t p_shard = decode_shard_index(v.ext.in_block_id);
        const uint32_t local_id = decode_local_page_id(v.ext.in_block_id);
        if (is_small_in_id(v.ext.in_block_id)) {
            if (p_shard == s_idx && local_id < shard.small_in_pool.size()) {
                return std::span<const PackedEdge>(shard.small_in_pool[local_id].edges,
                                                   shard.small_in_pool[local_id].count);
            }
            return {};
        }
        if (p_shard == s_idx && local_id < shard.page_pool.size()) {
            return std::span<const PackedEdge>(shard.page_pool[local_id].edges,
                                               shard.page_pool[local_id].count);
        }
        return {};
    }

    [[nodiscard]] size_t get_out_degree(uint64_t src_id) const noexcept {
        const auto& shard = shards_[shard_index(src_id)];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        return it ? it->second.get_out_degree() : 0;
    }

    [[nodiscard]] size_t get_in_degree(uint64_t dst_id) const noexcept {
        const auto& shard = shards_[shard_index(dst_id)];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(dst_id);
        return it ? it->second.in_degree : 0;
    }

    [[nodiscard]] uint32_t get_out_page_id(uint64_t src_id) const noexcept {
        const auto& shard = shards_[shard_index(src_id)];
        std::shared_lock lock(shard.mutex);
        const auto* it = shard.directory.find(src_id);
        if (!it || !it->second.is_promoted()) return 0;
        return it->second.ext.out_block_id;
    }

    [[nodiscard]] const AdjacencyPage* get_page(uint32_t page_id) const noexcept {
        if (page_id == 0) return nullptr;
        const size_t s_idx = decode_shard_index(page_id);
        const uint32_t local_id = decode_local_page_id(page_id);
        if (s_idx < NUM_SHARDS) {
            const auto& shard = shards_[s_idx];
            std::shared_lock lock(shard.mutex);
            if (local_id < shard.page_pool.size()) return &shard.page_pool[local_id];
        }
        return nullptr;
    }

    // Recover all edge mutations from a BinaryEdgeWAL directly into this AdjacencyStore.
    size_t recover_from_wal(BinaryEdgeWAL& wal) {
        return wal.recover([&](const EdgeMutationOp& op) {
            if (op.is_delete()) {
                del_edge(op.src_id, op.dst_id, op.label_id, op.weight);
            } else {
                add_edge(op.src_id, op.dst_id, op.label_id, op.weight,
                         static_cast<uint16_t>(op.flags | PackedEdge::FLAG_ACTIVE), 0, op.hlc_timestamp);
            }
        });
    }

private:
    [[nodiscard]] static inline bool same_edge_weight(float w1, float w2) noexcept {
        if (w1 == w2) return true;
        if (std::isnan(w1) && std::isnan(w2)) return true;
        return std::abs(w1 - w2) < 1e-5f;
    }

    static inline void update_existing_edge_in_place(PackedEdge& existing, const PackedEdge& incoming) noexcept {
        existing.weight = incoming.weight;
        if (incoming.has_properties()) {
            existing.hlc_timestamp = incoming.hlc_timestamp;
            existing.flags = static_cast<uint16_t>(
                existing.flags | PackedEdge::FLAG_HAS_PROPERTIES |
                (incoming.flags & PackedEdge::FLAG_DIRECTED) |
                PackedEdge::FLAG_ACTIVE);
        } else {
            existing.flags = static_cast<uint16_t>(
                existing.flags | (incoming.flags & PackedEdge::FLAG_DIRECTED) |
                PackedEdge::FLAG_ACTIVE);
        }
    }

    static bool add_edge_to_page_chain(
        Shard& shard, size_t shard_idx, uint64_t owner_id, uint32_t head_page_id,
        const PackedEdge& edge, std::unordered_map<uint64_t, SupernodeState>& super_map) {
        const uint32_t head_shard = decode_shard_index(head_page_id);
        const uint32_t head_local = decode_local_page_id(head_page_id);
        if (head_shard != shard_idx || head_local >= shard.page_pool.size()) return false;

        auto& head_page = shard.page_pool[head_local];
        if (head_page.next_page_id != 0) {
            if (auto sit = super_map.find(owner_id); sit != super_map.end()) {
                auto& st = sit->second;
                const SupernodeKey skey{edge.target_id, edge.label_id};
                if (auto bit = st.slots.find(skey); bit != st.slots.end()) {
                    auto check_ref = [&](EdgeSlotRef ref) -> bool {
                        auto& pe = shard.page_pool[ref.local_page_id].edges[ref.slot_idx];
                        if (pe.is_active() && same_edge_weight(pe.weight, edge.weight)) {
                            update_existing_edge_in_place(pe, edge);
                            return true;
                        }
                        return false;
                    };
                    if (bit->second.has_first && check_ref(bit->second.first)) return false;
                    for (const auto& ref : bit->second.extra) {
                        if (check_ref(ref)) return false;
                    }
                }

                EdgeSlotRef inserted_ref{};
                if (!st.tombstones.empty()) {
                    inserted_ref = st.tombstones.back();
                    st.tombstones.pop_back();
                    auto& pg = shard.page_pool[inserted_ref.local_page_id];
                    pg.edges[inserted_ref.slot_idx] = edge;
                    if (pg.tombstone_count > 0) pg.tombstone_count--;
                } else {
                    const uint32_t tail_local = st.tail_local_page_id;
                    auto* tail_page = &shard.page_pool[tail_local];
                    if (tail_page->count < AdjacencyPage::CAPACITY) {
                        const uint16_t slot = static_cast<uint16_t>(tail_page->count++);
                        tail_page->edges[slot] = edge;
                        inserted_ref = {tail_local, slot};
                    } else {
                        const uint32_t new_local = shard.page_pool.allocate_page();
                        const uint32_t new_page_id = encode_page_id(shard_idx, new_local);
                        shard.page_pool[tail_local].next_page_id = new_page_id;
                        auto& new_page = shard.page_pool[new_local];
                        new_page.edges[0] = edge;
                        new_page.count = 1;
                        new_page.next_page_id = 0;
                        new_page.tombstone_count = 0;
                        st.tail_local_page_id = new_local;
                        inserted_ref = {new_local, 0};
                    }
                }
                st.slots[skey].add(inserted_ref);
                return true;
            }
        }

        // Single-page fast path (<= 170 edges)
        PackedEdge* first_tombstone = nullptr;
        AdjacencyPage* first_tombstone_page = nullptr;
        for (uint32_t i = 0; i < head_page.count; ++i) {
            if (head_page.edges[i].is_active()) {
                if (head_page.edges[i].target_id == edge.target_id &&
                    head_page.edges[i].label_id == edge.label_id &&
                    same_edge_weight(head_page.edges[i].weight, edge.weight)) {
                    update_existing_edge_in_place(head_page.edges[i], edge);
                    return false;
                }
            } else if (first_tombstone == nullptr) {
                first_tombstone = &head_page.edges[i];
                first_tombstone_page = &head_page;
            }
        }
        if (first_tombstone != nullptr) {
            *first_tombstone = edge;
            if (first_tombstone_page->tombstone_count > 0) first_tombstone_page->tombstone_count--;
            return true;
        }
        if (head_page.count < AdjacencyPage::CAPACITY) {
            head_page.edges[head_page.count++] = edge;
            return true;
        }

        // Promote to multi-page O(1) SupernodeState
        const uint32_t new_local = shard.page_pool.allocate_page();
        const uint32_t new_page_id = encode_page_id(shard_idx, new_local);
        auto& hp_after = shard.page_pool[head_local];
        hp_after.next_page_id = new_page_id;

        auto& new_page = shard.page_pool[new_local];
        new_page.edges[0] = edge;
        new_page.count = 1;
        new_page.next_page_id = 0;
        new_page.tombstone_count = 0;

        auto& st = super_map[owner_id];
        st.tail_local_page_id = new_local;
        st.slots.reserve(AdjacencyPage::CAPACITY * 2);
        for (uint32_t i = 0; i < hp_after.count; ++i) {
            if (hp_after.edges[i].is_active()) {
                st.slots[SupernodeKey{hp_after.edges[i].target_id, hp_after.edges[i].label_id}]
                    .add(EdgeSlotRef{head_local, static_cast<uint16_t>(i)});
            } else {
                st.tombstones.push_back(EdgeSlotRef{head_local, static_cast<uint16_t>(i)});
            }
        }
        st.slots[SupernodeKey{edge.target_id, edge.label_id}].add(EdgeSlotRef{new_local, 0});
        return true;
    }

    static bool del_edge_from_page_chain(
        Shard& shard, size_t shard_idx, uint64_t owner_id, uint32_t head_page_id,
        uint64_t target_id, uint16_t label_id, float weight, bool wildcard_weight,
        std::unordered_map<uint64_t, SupernodeState>& super_map,
        uint16_t* out_removed_flags, float* out_matched_weight) {
        const uint32_t head_shard = decode_shard_index(head_page_id);
        const uint32_t head_local = decode_local_page_id(head_page_id);
        if (head_shard != shard_idx || head_local >= shard.page_pool.size()) return false;

        auto& head_page = shard.page_pool[head_local];
        if (head_page.next_page_id != 0) {
            if (auto sit = super_map.find(owner_id); sit != super_map.end()) {
                auto& st = sit->second;
                const SupernodeKey skey{target_id, label_id};
                if (auto bit = st.slots.find(skey); bit != st.slots.end()) {
                    auto try_erase_ref = [&](EdgeSlotRef ref) -> bool {
                        auto& pg = shard.page_pool[ref.local_page_id];
                        auto& pe = pg.edges[ref.slot_idx];
                        if (pe.is_active() && (wildcard_weight || same_edge_weight(pe.weight, weight))) {
                            if (out_removed_flags) *out_removed_flags = pe.flags;
                            if (out_matched_weight) *out_matched_weight = pe.weight;
                            pe.set_active(false);
                            pg.tombstone_count++;
                            bit->second.remove(ref);
                            if (bit->second.empty()) st.slots.erase(bit);
                            st.tombstones.push_back(ref);
                            return true;
                        }
                        return false;
                    };
                    if (bit->second.has_first && try_erase_ref(bit->second.first)) return true;
                    for (size_t i = 0; i < bit->second.extra.size(); ++i) {
                        if (try_erase_ref(bit->second.extra[i])) return true;
                    }
                }
                return false;
            }
        }

        uint32_t curr_id = head_page_id;
        while (curr_id != 0) {
            const uint32_t p_shard = decode_shard_index(curr_id);
            const uint32_t local_id = decode_local_page_id(curr_id);
            if (p_shard != shard_idx || local_id >= shard.page_pool.size()) break;
            auto& page = shard.page_pool[local_id];
            if (page.next_page_id == curr_id) break;
            for (uint32_t i = 0; i < page.count; ++i) {
                if (page.edges[i].target_id == target_id &&
                    page.edges[i].label_id == label_id &&
                    (wildcard_weight || same_edge_weight(page.edges[i].weight, weight)) &&
                    page.edges[i].is_active()) {
                    if (out_removed_flags) *out_removed_flags = page.edges[i].flags;
                    if (out_matched_weight) *out_matched_weight = page.edges[i].weight;
                    page.edges[i].set_active(false);
                    page.tombstone_count++;
                    return true;
                }
            }
            curr_id = page.next_page_id;
        }
        return false;
    }

    std::array<Shard, NUM_SHARDS> shards_;
};

} // namespace morphekvg

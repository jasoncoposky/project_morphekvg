#pragma once

#include <morphe/morphe.hpp>
#include <morphekv/morphekv.hpp>

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

// Generated Z3-verified Telos C-ABI header for MorpheKVG
// Scoped inside morphekvg::abi so telos_slice_u8/telos_mut_slice_u8 do not
// collide with morphekv_telos.h when both Telos workspaces are composed in one TU.
namespace morphekvg::telos_abi {
#include "morphekvg_telos.h"
} // namespace morphekvg::telos_abi

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace morphekvg {

inline telos_abi::telos_slice_u8 as_slice(std::string_view sv) noexcept {
    return telos_abi::telos_slice_u8{
        reinterpret_cast<const uint8_t*>(sv.data()),
        static_cast<int64_t>(sv.size())};
}

inline telos_abi::telos_slice_u8 as_slice(const void* data, size_t len) noexcept {
    return telos_abi::telos_slice_u8{
        static_cast<const uint8_t*>(data),
        static_cast<int64_t>(len)};
}

inline telos_abi::telos_mut_slice_u8 as_mut_slice(void* data, size_t len) noexcept {
    return telos_abi::telos_mut_slice_u8{
        static_cast<uint8_t*>(data),
        static_cast<int64_t>(len)};
}

// ============================================================================
// Wave 1.1: FederationID & SplitMix64 Shard / Page Packing (morphekvg_federation.telos)
// ============================================================================
class FederationID {
public:
    FederationID() = delete;
    static constexpr uint64_t LOCAL_HASH_MASK = 0xFFFFFFFFFFFFULL;

    [[nodiscard]] static uint64_t pack(uint16_t cluster_id, uint64_t node_hash) noexcept {
        return telos_abi::morphekvg_fed_pack(static_cast<uint32_t>(cluster_id), node_hash);
    }

    [[nodiscard]] static uint16_t get_cluster(uint64_t id) noexcept {
        return static_cast<uint16_t>(telos_abi::morphekvg_fed_get_cluster(id));
    }

    [[nodiscard]] static uint64_t get_local_hash(uint64_t id) noexcept {
        return telos_abi::morphekvg_fed_get_local_hash(id);
    }

    [[nodiscard]] static size_t shard_index(uint64_t id) noexcept {
        return static_cast<size_t>(telos_abi::morphekvg_shard_index(id));
    }
};

// ============================================================================
// Wave 1.2: Zero-Copy Branchless Graph KeyBuilder (morphekvg_key.telos)
// Replaces legacy std::snprintf("%016llx") with Z3-verified nibble encoding.
// ============================================================================
class KeyBuilder {
public:
    static constexpr size_t MAX_KEY_SIZE = 1024;

    static std::string_view meta_key(std::string_view key) {
        char* buf = get_buffer();
        const int64_t len = morphekv_key_build_meta(
            morphekv::as_slice(key), morphekv::as_mut_slice(buf, MAX_KEY_SIZE));
        if (len < 0) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

    static std::string_view node_key(uint64_t id) noexcept {
        char* buf = get_buffer();
        const int64_t len = telos_abi::morphekvg_key_node(id, as_mut_slice(buf, MAX_KEY_SIZE));
        if (len < 0) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

    static std::string_view edge_prefix(uint64_t src_id, std::string_view label) noexcept {
        char* buf = get_buffer();
        const int64_t len = telos_abi::morphekvg_key_edge_out_prefix(
            src_id, as_slice(label), as_mut_slice(buf, MAX_KEY_SIZE));
        if (len < 0) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

    static std::string_view format_weight(double weight) noexcept {
        char* buf = get_buffer();
        int len = std::snprintf(buf, MAX_KEY_SIZE, "%012.4f", weight);
        if (len < 0 || len >= static_cast<int>(MAX_KEY_SIZE)) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

    static std::string_view edge_out_key(uint64_t src_id, std::string_view label,
                                         double weight, uint64_t dst_id) noexcept {
        char* buf = get_buffer();
        const int64_t pfx = telos_abi::morphekvg_key_edge_out_prefix(
            src_id, as_slice(label), as_mut_slice(buf, MAX_KEY_SIZE));
        if (pfx < 0) return {};
        size_t pos = static_cast<size_t>(pfx);
        int wlen = std::snprintf(buf + pos, MAX_KEY_SIZE - pos, "%012.4f:{", weight);
        if (wlen < 0 || pos + static_cast<size_t>(wlen) + 17 >= MAX_KEY_SIZE) return {};
        pos += static_cast<size_t>(wlen);
        const int64_t hlen = telos_abi::morphekvg_key_format_hex64(
            dst_id, as_mut_slice(buf, MAX_KEY_SIZE), static_cast<int64_t>(pos));
        if (hlen != 16) return {};
        pos += 16;
        buf[pos++] = '}';
        return std::string_view(buf, pos);
    }

    static std::string_view edge_in_prefix(uint64_t dst_id, std::string_view label) noexcept {
        char* buf = get_buffer();
        const int64_t len = telos_abi::morphekvg_key_edge_in_prefix(
            dst_id, as_slice(label), as_mut_slice(buf, MAX_KEY_SIZE));
        if (len < 0) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

    static std::string_view edge_in_key(uint64_t dst_id, std::string_view label,
                                        uint64_t src_id) noexcept {
        char* buf = get_buffer();
        const int64_t len = telos_abi::morphekvg_key_edge_in(
            dst_id, as_slice(label), src_id, as_mut_slice(buf, MAX_KEY_SIZE));
        if (len < 0) return {};
        return std::string_view(buf, static_cast<size_t>(len));
    }

private:
    static char* get_buffer() noexcept {
        static thread_local std::array<std::array<char, MAX_KEY_SIZE>, 8> buffers;
        static thread_local size_t index = 0;
        char* buf = buffers[index].data();
        index = (index + 1) & 7;
        return buf;
    }
};

// ============================================================================
// Wave 1.3: 24-byte PackedEdge & 32-byte EdgeMutationOp (morphekvg_edge.telos)
// ============================================================================
struct alignas(8) PackedEdge {
    static constexpr uint16_t FLAG_ACTIVE         = 1u << 0;
    static constexpr uint16_t FLAG_HAS_PROPERTIES = 1u << 1;
    static constexpr uint16_t FLAG_DIRECTED       = 1u << 2;

    uint64_t target_id{0};
    uint16_t label_id{0};
    uint16_t flags{0};
    float    weight{1.0f};
    uint64_t hlc_timestamp{0};

    [[nodiscard]] bool is_active() const noexcept { return (flags & FLAG_ACTIVE) != 0; }
    [[nodiscard]] bool has_properties() const noexcept { return (flags & FLAG_HAS_PROPERTIES) != 0; }
    [[nodiscard]] bool is_directed() const noexcept { return (flags & FLAG_DIRECTED) != 0; }

    void set_active(bool active) noexcept {
        if (active) flags |= FLAG_ACTIVE; else flags &= static_cast<uint16_t>(~FLAG_ACTIVE);
    }
    void set_directed(bool directed) noexcept {
        if (directed) flags |= FLAG_DIRECTED; else flags &= static_cast<uint16_t>(~FLAG_DIRECTED);
    }
    void set_has_properties(bool has_props) noexcept {
        if (has_props) flags |= FLAG_HAS_PROPERTIES; else flags &= static_cast<uint16_t>(~FLAG_HAS_PROPERTIES);
    }

    bool operator==(const PackedEdge&) const noexcept = default;
};

static_assert(sizeof(PackedEdge) == 24, "PackedEdge must be 24 bytes");
static_assert(alignof(PackedEdge) == 8, "PackedEdge must be 8-byte aligned");
static_assert(offsetof(PackedEdge, label_id) == 8);
static_assert(offsetof(PackedEdge, flags) == 10);
static_assert(offsetof(PackedEdge, weight) == 12);
static_assert(offsetof(PackedEdge, hlc_timestamp) == 16);
static_assert(std::is_trivially_copyable_v<PackedEdge>);

struct alignas(8) EdgeMutationOp {
    static constexpr uint16_t OP_DELETE   = 1u << 15;
    static constexpr uint16_t FLAG_ACTIVE = 1u << 0;

    uint64_t src_id{0};
    uint64_t dst_id{0};
    uint64_t hlc_timestamp{0};
    uint16_t label_id{0};
    uint16_t flags{0};
    float    weight{1.0f};

    [[nodiscard]] bool is_delete() const noexcept { return telos_abi::morphekvg_edge_is_delete(flags); }
    [[nodiscard]] bool is_active() const noexcept { return telos_abi::morphekvg_edge_is_active(flags); }

    void set_delete(bool del = true) noexcept {
        if (del) flags |= OP_DELETE; else flags &= static_cast<uint16_t>(~OP_DELETE);
    }
    void set_active(bool active = true) noexcept {
        if (active) flags |= FLAG_ACTIVE; else flags &= static_cast<uint16_t>(~FLAG_ACTIVE);
    }

    telos_abi::MorphekvgEdgeOp to_telos() const noexcept {
        uint32_t wbits = 0;
        std::memcpy(&wbits, &weight, sizeof(wbits));
        return telos_abi::MorphekvgEdgeOp{src_id, dst_id, hlc_timestamp, label_id, flags, wbits};
    }

    static EdgeMutationOp from_telos(const telos_abi::MorphekvgEdgeOp& raw) noexcept {
        EdgeMutationOp op;
        op.src_id = raw.src_id;
        op.dst_id = raw.dst_id;
        op.hlc_timestamp = raw.hlc_timestamp;
        op.label_id = static_cast<uint16_t>(raw.label_id);
        op.flags = static_cast<uint16_t>(raw.flags);
        std::memcpy(&op.weight, &raw.weight_bits, sizeof(op.weight));
        return op;
    }

    bool operator==(const EdgeMutationOp&) const noexcept = default;
};

static_assert(sizeof(EdgeMutationOp) == 32, "EdgeMutationOp must be 32 bytes");
static_assert(alignof(EdgeMutationOp) == 8);
static_assert(std::is_trivially_copyable_v<EdgeMutationOp>);

// ============================================================================
// Wave 1.4: 1-Indexed Persistent LabelRegistry (morphekvg_labels.telos)
// ============================================================================
class LabelRegistry {
public:
    LabelRegistry() : instance_id_(next_instance_id()) {}
    ~LabelRegistry() = default;
    LabelRegistry(const LabelRegistry&) = delete;
    LabelRegistry& operator=(const LabelRegistry&) = delete;

    uint16_t get_or_register(std::string_view label) {
        if (label.empty()) return 0;
        if (label.find('\n') != std::string_view::npos || label.find('\r') != std::string_view::npos) {
            throw std::invalid_argument("LabelRegistry: edge label must not contain newline characters");
        }
        thread_local const LabelRegistry* tl_reg = nullptr;
        thread_local uint64_t tl_inst = 0;
        thread_local std::string tl_label;
        thread_local uint16_t tl_id = 0;
        if (tl_reg == this && tl_inst == instance_id_ && tl_id != 0 && tl_label == label) {
            return tl_id;
        }
        {
            std::shared_lock lk(mutex_);
            if (auto it = label_to_id_.find(label); it != label_to_id_.end()) {
                tl_reg = this; tl_inst = instance_id_; tl_label = label; tl_id = it->second;
                return it->second;
            }
        }
        std::unique_lock lk(mutex_);
        if (auto it = label_to_id_.find(label); it != label_to_id_.end()) {
            tl_reg = this; tl_inst = instance_id_; tl_label = label; tl_id = it->second;
            return it->second;
        }
        if (id_to_label_.size() > std::numeric_limits<uint16_t>::max()) {
            throw std::overflow_error("LabelRegistry capacity exceeded (max 65535 labels)");
        }
        const uint16_t new_id = static_cast<uint16_t>(id_to_label_.size());
        id_to_label_.emplace_back(label);
        std::string_view stored = id_to_label_.back();
        label_to_id_[stored] = new_id;
        if (!dict_path_.empty() && !persist_unlocked()) {
            label_to_id_.erase(stored);
            id_to_label_.pop_back();
            throw std::runtime_error("Failed to persist label dictionary to " + dict_path_);
        }
        tl_reg = this; tl_inst = instance_id_; tl_label = label; tl_id = new_id;
        return new_id;
    }

    [[nodiscard]] uint16_t lookup(std::string_view label) const noexcept {
        if (label.empty()) return 0;
        std::shared_lock lk(mutex_);
        auto it = label_to_id_.find(label);
        return it == label_to_id_.end() ? 0 : it->second;
    }

    [[nodiscard]] std::string_view get_label(uint16_t id) const noexcept {
        if (!telos_abi::morphekvg_labels_is_valid_id(id)) return {};
        std::shared_lock lk(mutex_);
        if (id >= id_to_label_.size()) return {};
        return id_to_label_[id];
    }

    [[nodiscard]] size_t size() const noexcept {
        std::shared_lock lk(mutex_);
        return id_to_label_.size() - 1;
    }

    [[nodiscard]] uint64_t instance_id() const noexcept { return instance_id_; }

    void set_dict_path(std::string path) {
        std::unique_lock lk(mutex_);
        dict_path_ = std::move(path);
        load_unlocked();
    }

    bool persist() const noexcept {
        std::unique_lock lk(mutex_);
        return persist_unlocked();
    }

private:
    static uint64_t next_instance_id() noexcept {
        static std::atomic<uint64_t> seq{1};
        return seq.fetch_add(1, std::memory_order_relaxed);
    }

    void load_unlocked() {
        if (dict_path_.empty() || !std::filesystem::exists(dict_path_)) return;
        int fd = ::open(dict_path_.c_str(), O_RDONLY);
        if (fd < 0) return;
        std::vector<uint8_t> raw;
        uint8_t chunk[4096];
        for (;;) {
            ssize_t r = ::read(fd, chunk, sizeof(chunk));
            if (r <= 0) break;
            raw.insert(raw.end(), chunk, chunk + r);
        }
        ::close(fd);

        // Decode Z3-verified binary dictionary entries [id:2][len:2][bytes]
        int64_t pos = 0;
        const telos_abi::telos_slice_u8 s = as_slice(raw.data(), raw.size());
        while (pos < s.len) {
            const auto ent = telos_abi::morphekvg_labels_decode_entry(s, pos);
            if (!ent.valid) break;
            pos = ent.next_pos;
            std::string_view lbl(
                reinterpret_cast<const char*>(raw.data() + ent.str_off),
                static_cast<size_t>(ent.str_len));
            while (id_to_label_.size() <= ent.label_id) id_to_label_.emplace_back();
            id_to_label_[ent.label_id].assign(lbl.data(), lbl.size());
            label_to_id_[id_to_label_[ent.label_id]] = static_cast<uint16_t>(ent.label_id);
        }
    }

    bool persist_unlocked() const noexcept {
        if (dict_path_.empty()) return true;
        size_t total = 0;
        for (size_t i = 1; i < id_to_label_.size(); ++i) {
            if (!id_to_label_[i].empty()) total += 4 + id_to_label_[i].size();
        }
        std::vector<uint8_t> buf(total);
        int64_t pos = 0;
        for (size_t i = 1; i < id_to_label_.size(); ++i) {
            if (id_to_label_[i].empty()) continue;
            const int64_t w = telos_abi::morphekvg_labels_encode_entry(
                static_cast<uint32_t>(i),
                as_slice(id_to_label_[i]),
                as_mut_slice(buf.data(), buf.size()),
                pos);
            if (w < 0) return false;
            pos += w;
        }
        std::filesystem::path p(dict_path_);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        const std::string tmp = dict_path_ + ".tmp";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        size_t written = 0;
        bool ok = true;
        while (written < static_cast<size_t>(pos)) {
            ssize_t r = ::write(fd, buf.data() + written, static_cast<size_t>(pos) - written);
            if (r < 0) { if (errno == EINTR) continue; ok = false; break; }
            if (r == 0) { ok = false; break; }
            written += static_cast<size_t>(r);
        }
        if (ok) ::fdatasync(fd);
        ::close(fd);
        if (!ok) { ::unlink(tmp.c_str()); return false; }
        std::error_code ec;
        std::filesystem::rename(tmp, dict_path_, ec);
        return !ec;
    }

    uint64_t instance_id_{0};
    mutable std::shared_mutex mutex_;
    std::string dict_path_;
    std::unordered_map<std::string_view, uint16_t> label_to_id_;
    std::deque<std::string> id_to_label_{""}; // 1-indexed (0 = NONE)
};

// ============================================================================
// Wave 1.5: Graph HLC Provider & SharedSpinLock
// ============================================================================
struct HLCTimestamp {
    uint64_t wall_time{0};
    uint16_t logical{0};
    uint32_t node_id{0};

    bool operator>(const HLCTimestamp& o) const noexcept {
        if (wall_time != o.wall_time) return wall_time > o.wall_time;
        if (logical != o.logical) return logical > o.logical;
        return node_id > o.node_id;
    }

    [[nodiscard]] uint64_t pack64() const noexcept {
        return ((wall_time & 0xFFFFFFFFFFFFULL) << 16) | logical;
    }

    void write_to_buffer(morphe::Buffer& buf, size_t parent_ofs = 0,
                         std::string_view key = "_hlc") const {
        using namespace morphe::literals;
        if (parent_ofs == 0 && buf.size() == 0) buf.init_object();
        const morphe::HashedKey hk = (key == "_hlc") ? "_hlc"_hk : morphe::HashedKey(key);
        const size_t hlc_ofs = buf.set_obj(parent_ofs, hk);
        buf.set_i64(hlc_ofs, "wall_time"_hk, static_cast<int64_t>(wall_time));
        buf.set_i64(hlc_ofs, "logical"_hk, static_cast<int64_t>(logical));
        buf.set_i64(hlc_ofs, "node_id"_hk, static_cast<int64_t>(node_id));
    }

    static HLCTimestamp read_from_buffer(morphe::BufferView buf, size_t parent_ofs = 0,
                                         std::string_view key = "_hlc") noexcept {
        using namespace morphe::literals;
        HLCTimestamp ts;
        if (buf.size() < morphe::config::node_size) return ts;
        const morphe::HashedKey hk = (key == "_hlc") ? "_hlc"_hk : morphe::HashedKey(key);
        auto meta_ofs = buf.try_get_obj(parent_ofs, hk);
        if (!meta_ofs) return ts;
        if (auto w = buf.try_get_i64(*meta_ofs, "wall_time"_hk)) ts.wall_time = static_cast<uint64_t>(*w);
        if (auto l = buf.try_get_i64(*meta_ofs, "logical"_hk)) ts.logical = static_cast<uint16_t>(*l);
        if (auto n = buf.try_get_i64(*meta_ofs, "node_id"_hk)) ts.node_id = static_cast<uint32_t>(*n);
        return ts;
    }
};

class HLCProvider {
public:
    explicit HLCProvider(uint32_t node_id) noexcept : node_id_(node_id) {}

    HLCTimestamp now() noexcept {
        const uint64_t cur_wall = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count()) & kWallMask;
        uint64_t expected = state_.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t last_w = expected >> 16;
            const uint16_t last_l = static_cast<uint16_t>(expected & 0xFFFFu);
            uint64_t next_w = last_w;
            uint16_t next_l = 0;
            if (cur_wall > last_w) {
                next_w = cur_wall;
            } else {
                next_l = static_cast<uint16_t>(last_l + 1u);
                if (next_l == 0) next_w = last_w + 1u;
            }
            const uint64_t desired = (next_w << 16) | next_l;
            if (state_.compare_exchange_weak(expected, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
                return {next_w, next_l, node_id_};
            }
        }
    }

    void update(const HLCTimestamp& remote) noexcept {
        const uint64_t cur_wall = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count()) & kWallMask;
        const uint64_t rw = remote.wall_time & kWallMask;
        uint64_t expected = state_.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t pw = expected >> 16;
            const uint16_t pl = static_cast<uint16_t>(expected & 0xFFFFu);
            const uint64_t nw = std::max({pw, rw, cur_wall});
            uint16_t nl = 0;
            if (nw == pw && nw == rw) nl = static_cast<uint16_t>(std::max(pl, remote.logical) + 1u);
            else if (nw == pw) nl = static_cast<uint16_t>(pl + 1u);
            else if (nw == rw) nl = static_cast<uint16_t>(remote.logical + 1u);
            const uint64_t desired = (nw << 16) | nl;
            if (state_.compare_exchange_weak(expected, desired,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
                return;
            }
        }
    }

private:
    static constexpr uint64_t kWallMask = (1ULL << 48) - 1ULL;
    uint32_t node_id_{1};
    std::atomic<uint64_t> state_{0};
};

// Lightweight cache-line reader-writer spinlock (for 64-shard sub-20ns AdjacencyStore hops)
class alignas(64) SharedSpinLock {
    static constexpr uint32_t kWriterMask = 1u << 31;
    std::atomic<uint32_t> state_{0};

public:
    void lock_shared() noexcept {
        for (;;) {
            uint32_t s = state_.load(std::memory_order_relaxed);
            if ((s & kWriterMask) == 0) {
                if (state_.compare_exchange_weak(s, s + 1u,
                                                 std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
            } else {
                std::this_thread::yield();
            }
        }
    }

    void unlock_shared() noexcept {
        state_.fetch_sub(1u, std::memory_order_release);
    }

    void lock() noexcept {
        for (;;) {
            uint32_t expected = 0;
            if (state_.compare_exchange_weak(expected, kWriterMask,
                                             std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
                return;
            }
            std::this_thread::yield();
        }
    }

    void unlock() noexcept {
        state_.store(0, std::memory_order_release);
    }
};

// ============================================================================
// Wave 1.6: High-Throughput 32B BinaryEdgeWAL (backed by morphekvg_edge.telos)
// ============================================================================
class BinaryEdgeWAL {
public:
    explicit BinaryEdgeWAL(std::string path) : path_(std::move(path)) {
        std::filesystem::path p(path_);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_APPEND, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("BinaryEdgeWAL: failed to open " + path_);
        }
        buf_.resize(65536);
    }

    ~BinaryEdgeWAL() { close(); }
    BinaryEdgeWAL(const BinaryEdgeWAL&) = delete;
    BinaryEdgeWAL& operator=(const BinaryEdgeWAL&) = delete;

    void append(const EdgeMutationOp& op) {
        std::lock_guard<std::mutex> lk(mu_);
        append_unlocked(op);
    }

    void append_batch(std::span<const EdgeMutationOp> ops) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& op : ops) append_unlocked(op);
    }

    void flush() {
        std::lock_guard<std::mutex> lk(mu_);
        flush_unlocked();
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ >= 0) {
            if (buf_len_ > 0) write_all(buf_.data(), buf_len_);
            buf_len_ = 0;
            ::fdatasync(fd_);
            ::close(fd_);
            fd_ = -1;
        }
    }

    template <typename Fn>
    size_t recover(Fn&& callback) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return 0;
        flush_unlocked();
        int rfd = ::open(path_.c_str(), O_RDONLY);
        if (rfd < 0) return 0;

        std::vector<uint8_t> chunk(65536);
        size_t total = 0;
        for (;;) {
            ssize_t r = ::read(rfd, chunk.data(), chunk.size());
            if (r <= 0) break;
            const int64_t nrec = telos_abi::morphekvg_edge_wal_record_count(r);
            const telos_abi::telos_slice_u8 s = as_slice(chunk.data(), static_cast<size_t>(r));
            for (int64_t i = 0; i < nrec; ++i) {
                telos_abi::MorphekvgEdgeOp raw{};
                if (telos_abi::morphekvg_edge_decode_op(s, i * 32, &raw)) {
                    callback(EdgeMutationOp::from_telos(raw));
                    ++total;
                }
            }
        }
        ::close(rfd);
        return total;
    }

    uint64_t file_size() const noexcept {
        std::error_code ec;
        auto sz = std::filesystem::file_size(path_, ec);
        return ec ? 0 : static_cast<uint64_t>(sz);
    }

private:
    void write_all(const uint8_t* data, size_t n) {
        size_t off = 0;
        while (off < n) {
            ssize_t w = ::write(fd_, data + off, n - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("BinaryEdgeWAL write failed");
            }
            off += static_cast<size_t>(w);
        }
    }

    void flush_unlocked() {
        if (fd_ < 0) return;
        if (buf_len_ > 0) {
            write_all(buf_.data(), buf_len_);
            buf_len_ = 0;
        }
        ::fdatasync(fd_);
    }

    void append_unlocked(const EdgeMutationOp& op) {
        if (fd_ < 0) throw std::runtime_error("BinaryEdgeWAL is closed");
        if (buf_len_ + 32 > buf_.size()) {
            write_all(buf_.data(), buf_len_);
            buf_len_ = 0;
        }
        const telos_abi::MorphekvgEdgeOp raw = op.to_telos();
        telos_abi::morphekvg_edge_encode_op(&raw, as_mut_slice(buf_.data(), buf_.size()),
                                      static_cast<int64_t>(buf_len_));
        buf_len_ += 32;
    }

    std::string path_;
    int fd_{-1};
    mutable std::mutex mu_;
    std::vector<uint8_t> buf_;
    size_t buf_len_{0};
};

} // namespace morphekvg

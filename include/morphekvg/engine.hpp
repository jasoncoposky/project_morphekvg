#pragma once

#include "morphekvg/adjacency_store.hpp"
#include "morphekvg/cdc_bus.hpp"
#include "morphekvg/federation_resolver.hpp"
#include "morphekvg/morphekvg.hpp"
#include "morphekvg/mutation_batch.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/simd_filter.hpp"
#include "morphekvg/thread_pool.hpp"

#include <morphekv/store.hpp>

#ifdef MORPHEKVG_HAS_DENDRON_ACTIVE
#include "dendron/active_lite3.hpp"
#include "dendron/synth.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace morphekvg {

static constexpr uint32_t INTERNAL_UID = morphekv::INTERNAL_UID;
static constexpr uint32_t ADMIN_UID = morphekv::ADMIN_UID;

struct Settings {
    uint32_t node_id = 1;
    uint32_t default_principal_id = INTERNAL_UID;
    size_t node_cache_size_per_shard = 2000;
    size_t node_cache_shards = 8;
    size_t edge_write_shards = 8;
    size_t prefix_scan_limit = 100000;
    int zmq_sndhwm = 1000;
    int edge_flush_interval_ms = 2;
    int fed_timeout_ms = 30000;
    size_t node_initial_buffer_size = 1024;
    double default_min_weight = -999999.0;
    bool fallback_to_full_scan_on_index_miss = false;
    std::vector<std::string> cluster_endpoints;
    std::string cdc_pub_endpoint;
    size_t cdc_max_queue_size = 65536;
    int cdc_sndhwm = 10000;
};

struct SREMetrics {
    std::atomic<uint64_t> hop_latency_us{0};
    std::atomic<uint64_t> serialization_time_us{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};

    [[nodiscard]] double get_hit_ratio() const noexcept {
        const uint64_t hits = cache_hits.load(std::memory_order_relaxed);
        const uint64_t total = hits + cache_misses.load(std::memory_order_relaxed);
        return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
    }
};

class Engine;

class Edge {
public:
    Edge(Engine* engine, uint64_t src, std::string label, double weight, uint64_t dst,
         std::optional<morphe::Buffer> payload = std::nullopt)
        : engine_(engine), src_(src), label_(std::move(label)),
          weight_(weight), dst_(dst), payload_(std::move(payload)) {}

    [[nodiscard]] uint64_t get_src() const noexcept { return src_; }
    [[nodiscard]] const std::string& get_label() const noexcept { return label_; }
    [[nodiscard]] double get_weight() const noexcept { return weight_; }
    [[nodiscard]] uint64_t get_dst() const noexcept { return dst_; }

    template <typename T>
    T get_attribute(std::string_view key) const {
        using namespace morphe::literals;
        if (!payload_ || payload_->size() < morphe::config::node_size) return T{};
        size_t props_ofs = 0;
        if (auto p = payload_->try_get_obj(0, "props"_hk)) props_ofs = *p;
        const morphe::HashedKey hk(key);
        if constexpr (std::is_same_v<T, std::string>) {
            if (auto sv = payload_->try_get_str(props_ofs, hk)) return std::string(*sv);
            return {};
        } else if constexpr (std::is_same_v<T, std::string_view>) {
            if (auto sv = payload_->try_get_str(props_ofs, hk)) return *sv;
            return {};
        } else if constexpr (std::is_same_v<T, bool>) {
            if (auto b = payload_->try_get_bool(props_ofs, hk)) return *b;
            if (auto iv = payload_->try_get_i64(props_ofs, hk)) return *iv != 0;
            if (auto sv = payload_->try_get_str(props_ofs, hk)) return *sv == "true" || *sv == "1";
            return false;
        } else if constexpr (std::is_integral_v<T>) {
            if (auto iv = payload_->try_get_i64(props_ofs, hk)) return static_cast<T>(*iv);
            if (auto fv = payload_->try_get_f64(props_ofs, hk)) return static_cast<T>(*fv);
            return T{};
        } else if constexpr (std::is_floating_point_v<T>) {
            if (auto fv = payload_->try_get_f64(props_ofs, hk)) return static_cast<T>(*fv);
            if (auto iv = payload_->try_get_i64(props_ofs, hk)) return static_cast<T>(*iv);
            return T{};
        }
        return T{};
    }

private:
    Engine* engine_;
    uint64_t src_;
    std::string label_;
    double weight_;
    uint64_t dst_;
    std::optional<morphe::Buffer> payload_;
};

class Node {
public:
    using AttrValue = std::variant<std::monostate, int64_t, double, bool, std::string_view>;

    Node(Engine* engine, uint64_t id) noexcept : engine_(engine), id_(id) {}
    ~Node() = default;

    inline void ensure_loaded();
    inline bool try_load_local(uint32_t principal_id = INTERNAL_UID);
    [[nodiscard]] bool is_loaded() const noexcept { return loaded_.load(std::memory_order_acquire); }

    void hydrate(std::string_view data) {
        using namespace morphe::literals;
        std::lock_guard<std::mutex> lock(loading_mutex_);
        blob_pin_ = morphekv::BlobPtr{};
        if (!data.empty()) {
            if (telos_abi::morphekvg_engine_is_packed_morphe(as_slice(data))) {
                payload_ = morphe::Buffer(reinterpret_cast<const uint8_t*>(data.data()), data.size());
            } else if (morphekv::is_json_payload(data)) {
                try {
                    payload_ = morphe::json::from_json_string(data);
                } catch (...) {
                    payload_ = morphe::Buffer(reinterpret_cast<const uint8_t*>(data.data()), data.size());
                }
            } else {
                payload_ = morphe::Buffer(reinterpret_cast<const uint8_t*>(data.data()), data.size());
            }
            if (payload_ && payload_->size() >= morphe::config::node_size) {
                if (auto b = payload_->try_get_i64(0, "bloom"_hk)) {
                    bloom_filter_.store(static_cast<uint64_t>(*b), std::memory_order_relaxed);
                } else {
                    bloom_filter_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_relaxed);
                }
            }
        }
        loaded_.store(true, std::memory_order_release);
    }

    AttrValue try_get_attr(morphe::HashedKey hk) {
        using namespace morphe::literals;
        ensure_loaded();
        if (!payload_ || payload_->size() < morphe::config::node_size) return std::monostate{};
        const morphe::BufferView pv = payload_->view();
        AttrValue v = extract_attr_at(pv, 0, hk);
        if (!std::holds_alternative<std::monostate>(v)) return v;

        if (auto bin = pv.try_get_bytes(0, "_binary"_hk); bin && bin->size() >= morphe::config::node_size) {
            const morphe::BufferView nested(*bin);
            v = extract_attr_at(nested, 0, hk);
            if (!std::holds_alternative<std::monostate>(v)) return v;
            if (auto p_ofs = nested.try_get_obj(0, "properties"_hk)) {
                v = extract_attr_at(nested, *p_ofs, hk);
                if (!std::holds_alternative<std::monostate>(v)) return v;
            }
        }
        if (auto p_ofs = pv.try_get_obj(0, "properties"_hk)) {
            v = extract_attr_at(pv, *p_ofs, hk);
            if (!std::holds_alternative<std::monostate>(v)) return v;
        }
        return std::monostate{};
    }

    AttrValue try_get_attr(std::string_view key) { return try_get_attr(morphe::HashedKey(key)); }

    [[nodiscard]] bool has_attribute(std::string_view key) {
        return !std::holds_alternative<std::monostate>(try_get_attr(key));
    }

    [[nodiscard]] std::string_view get_attribute_view(std::string_view key) {
        const auto v = try_get_attr(key);
        if (const auto* sv = std::get_if<std::string_view>(&v)) return *sv;
        return {};
    }

    [[nodiscard]] std::string_view get_raw_view(std::string_view key) {
        ensure_loaded();
        if (!payload_ || payload_->size() < morphe::config::node_size) return {};
        if (auto sv = payload_->try_get_str(0, morphe::HashedKey(key))) return *sv;
        return {};
    }

    [[nodiscard]] std::string get_attribute_as_string(std::string_view key) {
        return get_attribute<std::string>(key);
    }

    template <typename T>
    T get_attribute(std::string_view key) {
        const AttrValue val = try_get_attr(morphe::HashedKey(key));
        if (std::holds_alternative<std::monostate>(val)) return T{};
        if constexpr (std::is_same_v<T, std::string>) {
            if (const auto* sv = std::get_if<std::string_view>(&val)) return std::string(*sv);
            if (const auto* iv = std::get_if<int64_t>(&val)) return std::to_string(*iv);
            if (const auto* fv = std::get_if<double>(&val)) return std::to_string(*fv);
            if (const auto* bv = std::get_if<bool>(&val)) return *bv ? "true" : "false";
            return {};
        } else if constexpr (std::is_same_v<T, std::string_view>) {
            if (const auto* sv = std::get_if<std::string_view>(&val)) return *sv;
            return {};
        } else if constexpr (std::is_same_v<T, bool>) {
            if (const auto* bv = std::get_if<bool>(&val)) return *bv;
            if (const auto* iv = std::get_if<int64_t>(&val)) return *iv != 0;
            if (const auto* sv = std::get_if<std::string_view>(&val)) {
                return *sv == "true" || *sv == "1" || *sv == "True";
            }
            if (const auto* fv = std::get_if<double>(&val)) return *fv != 0.0;
            return false;
        } else if constexpr (std::is_integral_v<T>) {
            if (const auto* iv = std::get_if<int64_t>(&val)) return static_cast<T>(*iv);
            if (const auto* bv = std::get_if<bool>(&val)) return static_cast<T>(*bv ? 1 : 0);
            if (const auto* fv = std::get_if<double>(&val)) return static_cast<T>(*fv);
            if (const auto* sv = std::get_if<std::string_view>(&val); sv && !sv->empty()) {
                int64_t parsed = 0;
                auto [ptr, ec] = std::from_chars(sv->data(), sv->data() + sv->size(), parsed);
                if (ec == std::errc{} && ptr == sv->data() + sv->size()) return static_cast<T>(parsed);
            }
            return T{};
        } else if constexpr (std::is_floating_point_v<T>) {
            if (const auto* fv = std::get_if<double>(&val)) return static_cast<T>(*fv);
            if (const auto* iv = std::get_if<int64_t>(&val)) return static_cast<T>(*iv);
            if (const auto* bv = std::get_if<bool>(&val)) return static_cast<T>(*bv ? 1.0 : 0.0);
            if (const auto* sv = std::get_if<std::string_view>(&val); sv && !sv->empty()) {
                double parsed = 0.0;
                auto [ptr, ec] = std::from_chars(sv->data(), sv->data() + sv->size(), parsed);
                if (ec == std::errc{} && ptr == sv->data() + sv->size()) return static_cast<T>(parsed);
            }
            return T{};
        }
        return T{};
    }

    [[nodiscard]] bool might_have_edge(std::string_view label) const noexcept {
        const uint64_t bf = bloom_filter_.load(std::memory_order_relaxed);
        const uint64_t h = static_cast<uint64_t>(std::hash<std::string_view>{}(label));
        return telos_abi::morphekvg_engine_bloom_might_have(bf, h);
    }

    void register_edge_bloom(std::string_view label) noexcept {
        const uint64_t h = static_cast<uint64_t>(std::hash<std::string_view>{}(label));
        bloom_filter_.fetch_or(telos_abi::morphekvg_engine_bloom_bit(h), std::memory_order_relaxed);
    }

    inline void get_neighbors_into(std::vector<uint64_t>& out, std::string_view label,
                                   double min_weight = -999999.0, uint32_t principal_id = INTERNAL_UID);
    inline void get_in_neighbors_into(std::vector<uint64_t>& out, std::string_view label,
                                      uint32_t principal_id = INTERNAL_UID);
    inline std::vector<uint64_t> get_neighbors(std::string_view label, double min_weight = -999999.0,
                                               uint32_t principal_id = INTERNAL_UID);
    inline std::vector<uint64_t> get_in_neighbors(std::string_view label, uint32_t principal_id = INTERNAL_UID);
    inline std::vector<std::shared_ptr<Edge>> get_edges(std::string_view label, double min_weight = -999999.0,
                                                        uint32_t principal_id = INTERNAL_UID);
    inline std::vector<std::shared_ptr<Node>> get_hot_neighbors(std::string_view label,
                                                                double min_weight = -999999.0);

    [[nodiscard]] uint64_t get_id() const noexcept { return id_; }

    [[nodiscard]] morphe::BufferView payload_view() {
        ensure_loaded();
        return payload_ ? payload_->view() : morphe::BufferView{};
    }

private:
    static AttrValue extract_attr_at(morphe::BufferView buf, size_t ofs, morphe::HashedKey hk) noexcept {
        const auto t = buf.get_type_noexcept(ofs, hk);
        switch (t) {
            case morphe::Type::String:
                if (auto sv = buf.try_get_str(ofs, hk)) return *sv;
                break;
            case morphe::Type::Int64:
                if (auto iv = buf.try_get_i64(ofs, hk)) return *iv;
                break;
            case morphe::Type::Float64:
                if (auto fv = buf.try_get_f64(ofs, hk)) return *fv;
                break;
            case morphe::Type::Bool:
                if (auto bv = buf.try_get_bool(ofs, hk)) return *bv;
                break;
            default:
                break;
        }
        return std::monostate{};
    }

    Engine* engine_;
    uint64_t id_;
    morphekv::BlobPtr blob_pin_;
    std::optional<morphe::Buffer> payload_;
    std::atomic<bool> loaded_{false};
    std::mutex loading_mutex_;
    std::atomic<uint64_t> bloom_filter_{0};
};

/**
 * @brief MorpheKVG Bifurcated Graph Engine (pure Telos-verified MorpheKV + 64-shard AdjacencyStore).
 */
class Engine {
public:
    explicit Engine(const std::string& db_path, uint32_t node_id, void* /*unused_net*/,
                    size_t /*unused_threads*/, Settings settings = {})
        : Engine(db_path, node_id, std::move(settings)) {}

    [[nodiscard]] static std::string format_weight(double w) {
        return std::string(KeyBuilder::format_weight(w));
    }

    explicit Engine(const std::string& db_path, uint32_t node_id = 1, Settings settings = {})
        : db_path_(db_path),
          resolver_(node_id),
          settings_(std::move(settings)),
          engine_instance_id_(next_engine_instance_id()),
          hlc_(node_id) {
        settings_.node_id = node_id;
        std::string store_wal_path = db_path;
        std::string edge_wal_path;

        if (!db_path.empty() && db_path != ":memory:") {
            std::error_code ec;
            if (std::filesystem::is_regular_file(db_path, ec)) {
                store_wal_path = db_path;
                edge_wal_path = db_path + ".edges.wal";
                dict_path_ = db_path + ".labels.dict";
            } else if (std::filesystem::is_directory(db_path, ec) ||
                       std::filesystem::create_directories(db_path, ec) ||
                       std::filesystem::is_directory(db_path, ec)) {
                store_wal_path = db_path + "/kv.wal";
                edge_wal_path = db_path + "/edges.wal";
                dict_path_ = db_path + "/labels.dict";
            } else {
                store_wal_path = db_path;
                edge_wal_path = db_path + ".edges.wal";
                dict_path_ = db_path + ".labels.dict";
            }
        }

        store_ = std::make_unique<morphekv::Engine>(store_wal_path, node_id);
        for (size_t i = 0; i < settings_.node_cache_shards; ++i) {
            cache_shards_.push_back(std::make_unique<CacheShard>());
        }

        if (!dict_path_.empty()) {
            label_registry_.set_dict_path(dict_path_);
        }

        if (!edge_wal_path.empty()) {
            edge_wal_ = std::make_unique<BinaryEdgeWAL>(edge_wal_path);
            const size_t recovered = adjacency_store_.recover_from_wal(*edge_wal_);
            const size_t active = adjacency_store_.total_active_edges();
            if (telos_abi::morphekvg_batch_wal_compact_needed(edge_wal_->file_size(), recovered, active)) {
                compact_edge_wal();
            }
        }

        if (!settings_.cdc_pub_endpoint.empty()) {
            enable_cdc(settings_.cdc_pub_endpoint, settings_.cdc_max_queue_size, settings_.cdc_sndhwm);
        }
    }

    ~Engine() {
        disable_cdc();
        if (edge_wal_) {
            edge_wal_->flush();
            edge_wal_->close();
        }
        if (!dict_path_.empty()) {
            label_registry_.persist();
        }
        store_.reset();
    }

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // ---- Node APIs ----
    const std::shared_ptr<Node>& get_node(uint64_t id) {
        thread_local const Engine* tl_last_engine = nullptr;
        thread_local uint64_t tl_engine_instance_id = 0;
        thread_local uint64_t tl_epoch = 0;
        thread_local uint64_t tl_last_id = UINT64_MAX;
        thread_local std::shared_ptr<Node> tl_last_node;

        const uint64_t curr_epoch = cache_epoch_.load(std::memory_order_relaxed);
        if (tl_last_engine == this && tl_engine_instance_id == engine_instance_id_ &&
            tl_last_node && tl_last_id == id && tl_epoch == curr_epoch) {
            return tl_last_node;
        }

        const size_t h = get_cache_shard(id);
        auto& shard = *cache_shards_[h];
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (auto it = shard.map.find(id); it != shard.map.end()) {
            if (shard.lru.begin() != it->second.lru_it) {
                shard.lru.splice(shard.lru.begin(), shard.lru, it->second.lru_it);
            }
            tl_last_engine = this;
            tl_engine_instance_id = engine_instance_id_;
            tl_epoch = curr_epoch;
            tl_last_id = id;
            tl_last_node = it->second.node;
            return tl_last_node;
        }

        if (shard.map.size() >= settings_.node_cache_size_per_shard && !shard.lru.empty()) {
            const uint64_t victim = shard.lru.back();
            shard.map.erase(victim);
            shard.lru.pop_back();
        }
        shard.lru.push_front(id);
        auto node = std::make_shared<Node>(this, id);
        shard.map[id] = {node, shard.lru.begin()};
        shard.count.store(shard.map.size(), std::memory_order_relaxed);
        has_cached_nodes_.store(true, std::memory_order_relaxed);
        metrics_.cache_misses.fetch_add(1, std::memory_order_relaxed);

        tl_last_engine = this;
        tl_engine_instance_id = engine_instance_id_;
        tl_epoch = curr_epoch;
        tl_last_id = id;
        tl_last_node = node;
        return tl_last_node;
    }

    std::vector<std::shared_ptr<Node>> fetch_nodes(const std::vector<uint64_t>& ids,
                                                   uint32_t principal_id = INTERNAL_UID) {
        std::vector<std::shared_ptr<Node>> out;
        out.reserve(ids.size());
        for (uint64_t id : ids) {
            auto n = get_node(id);
            if (n && n->try_load_local(principal_id)) out.push_back(std::move(n));
            else out.push_back(nullptr);
        }
        return out;
    }

    std::vector<std::shared_ptr<Node>> get_nodes_by_prefix(const std::string& prefix,
                                                           uint32_t principal_id = INTERNAL_UID) {
        auto kvs = store_->scan_prefix_kv(prefix, "", settings_.prefix_scan_limit, principal_id);
        std::vector<uint64_t> ids;
        ids.reserve(kvs.size());
        for (const auto& [k, _] : kvs) {
            if (telos_abi::morphekvg_engine_is_node_key(as_slice(k))) {
                uint64_t parsed = 0;
                auto [ptr, ec] = std::from_chars(k.data() + 3, k.data() + 19, parsed, 16);
                if (ec == std::errc{} && ptr == k.data() + 19) ids.push_back(parsed);
            }
        }
        return fetch_nodes(ids, principal_id);
    }

    std::vector<std::pair<std::string, morphe::Buffer>> scan_kv_prefix(
        const std::string& prefix, const std::string& start_key = "",
        size_t limit = 1000, uint32_t principal_id = INTERNAL_UID) {
        return store_->scan_prefix_kv(prefix, start_key, limit, principal_id);
    }

    int64_t atomic_incr(std::string_view key, int64_t delta, uint32_t principal_id = INTERNAL_UID) {
        using namespace morphe::literals;
        if (!store_) {
            throw std::runtime_error("Engine::atomic_incr: store is unavailable");
        }
        if (key.empty()) {
            throw std::invalid_argument("Engine::atomic_incr: key must not be empty");
        }
        if (principal_id != INTERNAL_UID && principal_id != ADMIN_UID) {
            const auto perm = store_->credentials().check_permission(principal_id, key);
            const bool can_read = (perm & morphekv::Permission::READ) || (perm & morphekv::Permission::ADMIN);
            const bool can_write = (perm & morphekv::Permission::WRITE) || (perm & morphekv::Permission::ADMIN);
            if (!can_read || !can_write) {
                throw std::runtime_error("Unauthorized: Access Denied for key " + std::string(key));
            }
        }

        const uint64_t hash = XXH3_64bits(key.data(), key.size());
        const size_t stripe = static_cast<size_t>(hash) & (atomic_incr_locks_.size() - 1);
        std::lock_guard<std::mutex> lock(atomic_incr_locks_[stripe]);

        int64_t cur = 0;
        if (auto blob = store_->get_blob(key, INTERNAL_UID)) {
            const auto v = blob->view();
            if (v.size() >= morphe::config::node_size) {
                const morphe::BufferView bv(v.data(), v.size());
                if (auto iv = bv.try_get_i64(0, "v"_hk)) {
                    cur = *iv;
                }
            } else if (v.size() == sizeof(int64_t)) {
                uint64_t raw = 0;
                for (size_t i = 0; i < sizeof(uint64_t); ++i) {
                    raw |= static_cast<uint64_t>(v[i]) << (i * 8);
                }
                cur = static_cast<int64_t>(raw);
            }
        }

        if ((delta > 0 && cur > std::numeric_limits<int64_t>::max() - delta) ||
            (delta < 0 && cur < std::numeric_limits<int64_t>::min() - delta)) {
            throw std::overflow_error("Engine::atomic_incr: signed int64 overflow");
        }
        const int64_t next = cur + delta;

        thread_local morphe::Buffer tl_buf;
        tl_buf.clear();
        tl_buf.init_object();
        tl_buf.set_i64(0, "v"_hk, next);
        std::string payload(reinterpret_cast<const char*>(tl_buf.data()), tl_buf.size());
        const bool want_cdc = cdc_enabled_.load(std::memory_order_relaxed) && cdc_bus_ != nullptr;
        std::string cdc_copy;
        if (want_cdc) [[unlikely]] {
            cdc_copy = payload;
        }
        store_->put(std::string(key), std::move(payload), principal_id);
        if (want_cdc) [[unlikely]] {
            emit_kv_cdc(GraphCdcOp::KV_PUT, key, cdc_copy);
        }
        return next;
    }

    [[nodiscard]] std::optional<std::string> get_raw_key(
        std::string_view key, uint32_t principal_id = INTERNAL_UID) const {
        if (!store_) return std::nullopt;
        auto blob = store_->get_blob(key, principal_id);
        if (!blob) return std::nullopt;
        const auto v = blob->view();
        if (v.empty()) return std::nullopt;
        return std::string(reinterpret_cast<const char*>(v.data()), v.size());
    }

    [[nodiscard]] std::optional<std::string> get_node_payload_raw(
        uint64_t id, uint32_t principal_id = INTERNAL_UID) const {
        return get_raw_key(KeyBuilder::node_key(id), principal_id);
    }

    [[nodiscard]] std::vector<std::pair<uint64_t, float>> get_out_neighbors_weighted(
        uint64_t src, std::string_view label, double min_weight = -999999.0) const {
        if (std::isnan(min_weight)) return {};
        uint16_t lid = 0;
        if (!label.empty()) {
            lid = label_registry_.lookup(label);
            if (lid == 0) return {};
        }
        float min_w = -std::numeric_limits<float>::infinity();
        if (std::isinf(min_weight)) {
            min_w = (min_weight > 0.0) ? std::numeric_limits<float>::infinity()
                                       : -std::numeric_limits<float>::infinity();
        } else {
            const double max_f = static_cast<double>(std::numeric_limits<float>::max());
            min_w = static_cast<float>(std::clamp(min_weight, -max_f, max_f));
        }
        std::vector<std::pair<uint64_t, float>> out;
        adjacency_store_.for_each_outgoing_edge(src, [&](const PackedEdge& pe) {
            if (pe.is_active() && (lid == 0 || pe.label_id == lid) && pe.weight >= min_w) {
                out.emplace_back(pe.target_id, pe.weight);
            }
        });
        return out;
    }

    [[nodiscard]] std::vector<std::pair<uint64_t, float>> get_in_neighbors_weighted(
        uint64_t dst, std::string_view label) const {
        uint16_t lid = 0;
        if (!label.empty()) {
            lid = label_registry_.lookup(label);
            if (lid == 0) return {};
        }
        std::vector<std::pair<uint64_t, float>> out;
        adjacency_store_.for_each_incoming_edge(dst, [&](const PackedEdge& pe) {
            if (pe.is_active() && (lid == 0 || pe.label_id == lid)) {
                out.emplace_back(pe.target_id, pe.weight);
            }
        });
        return out;
    }

    void put_node(uint64_t id, std::string payload) {
        const auto ts = hlc_.now();
        std::string binary_payload;
        if (telos_abi::morphekvg_engine_is_packed_morphe(as_slice(payload))) {
            try {
                morphe::Buffer buf(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
                ts.write_to_buffer(buf, 0, "_hlc");
                binary_payload.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            } catch (...) {
                binary_payload = std::move(payload);
            }
        } else {
            try {
                thread_local morphe::Buffer tl_buf;
                morphe::json::from_json_into(payload.empty() ? std::string_view("{}") : std::string_view(payload), tl_buf);
                ts.write_to_buffer(tl_buf, 0, "_hlc");
                binary_payload.assign(reinterpret_cast<const char*>(tl_buf.data()), tl_buf.size());
            } catch (...) {
                binary_payload = std::move(payload);
            }
        }

        std::string key(KeyBuilder::node_key(id));
        const bool want_cdc = cdc_enabled_.load(std::memory_order_relaxed) && cdc_bus_ != nullptr;
        GraphCdcEvent cdc_ev;
        if (want_cdc) [[unlikely]] {
            cdc_ev.op = GraphCdcOp::NODE_PUT;
            cdc_ev.hlc = ts;
            cdc_ev.node_id = id;
            cdc_ev.key = key;
            cdc_ev.payload = binary_payload;
        }

        {
            const size_t stripe = static_cast<size_t>(telos_abi::morphekvg_engine_rmw_stripe(id));
            std::lock_guard<std::mutex> rmw_lock(node_rmw_locks_[stripe]);
            store_->put(std::move(key), std::move(binary_payload), INTERNAL_UID);
        }

        if (want_cdc) [[unlikely]] cdc_bus_->publish(std::move(cdc_ev));
        invalidate_node_cache(id);
    }

    void del_node(uint64_t id) {
        std::string key(KeyBuilder::node_key(id));
        {
            const size_t stripe = static_cast<size_t>(telos_abi::morphekvg_engine_rmw_stripe(id));
            std::lock_guard<std::mutex> rmw_lock(node_rmw_locks_[stripe]);
            store_->del(key, INTERNAL_UID);
        }

        const auto hlc_ts = hlc_.now();
        std::vector<AdjacencyStore::IncidentEdgeRecord> removed;
        {
            std::unique_lock<std::shared_mutex> edge_lock(edge_global_mu_);
            removed = adjacency_store_.remove_vertex(id);
            if (edge_wal_ && !removed.empty()) {
                std::vector<EdgeMutationOp> del_ops;
                del_ops.reserve(removed.size());
                for (const auto& rec : removed) {
                    del_ops.push_back(EdgeMutationOp{
                        rec.src_id, rec.dst_id, hlc_ts.wall_time, rec.label_id,
                        EdgeMutationOp::OP_DELETE, rec.weight});
                }
                edge_wal_->append_batch(del_ops);
            }
        }

        for (const auto& rec : removed) {
            if ((rec.flags & PackedEdge::FLAG_HAS_PROPERTIES) != 0) {
                const std::string_view lbl = label_registry_.get_label(rec.label_id);
                if (!lbl.empty()) {
                    store_->del(std::string(KeyBuilder::edge_out_key(rec.src_id, lbl, rec.weight, rec.dst_id)), INTERNAL_UID);
                    store_->del(std::string(KeyBuilder::edge_in_key(rec.dst_id, lbl, rec.src_id)), INTERNAL_UID);
                }
            }
            if (rec.src_id != id) invalidate_node_cache(rec.src_id);
            if (rec.dst_id != id) invalidate_node_cache(rec.dst_id);
        }

        if (cdc_enabled_.load(std::memory_order_relaxed) && cdc_bus_) [[unlikely]] {
            for (const auto& rec : removed) {
                GraphCdcEvent eev;
                eev.op = GraphCdcOp::EDGE_DEL;
                eev.hlc = hlc_ts;
                eev.src_id = rec.src_id;
                eev.dst_id = rec.dst_id;
                eev.label = std::string(label_registry_.get_label(rec.label_id));
                eev.weight = static_cast<double>(rec.weight);
                cdc_bus_->publish(std::move(eev));
            }
            GraphCdcEvent nev;
            nev.op = GraphCdcOp::NODE_DEL;
            nev.hlc = hlc_ts;
            nev.node_id = id;
            nev.key = std::move(key);
            cdc_bus_->publish(std::move(nev));
        }

        invalidate_node_cache(id);
    }

    // ---- Edge APIs ----
    void add_edge(uint64_t src_id, std::string_view label, double weight,
                  uint64_t dst_id, std::string_view payload = "") {
        const uint16_t lid = label_registry_.get_or_register(label);
        const auto hlc_ts = hlc_.now();
        const bool has_props = !payload.empty() && payload != "{}";
        const uint16_t flags = static_cast<uint16_t>(telos_abi::morphekvg_batch_make_add_edge_flags(has_props));
        {
            std::shared_lock<std::shared_mutex> global_lk(edge_global_mu_);
            const size_t stripe = static_cast<size_t>(telos_abi::morphekvg_batch_edge_stripe(src_id, dst_id));
            std::lock_guard<std::mutex> op_lk(edge_op_locks_[stripe]);
            const bool inserted = adjacency_store_.add_edge(
                src_id, dst_id, lid, static_cast<float>(weight), flags, 0, hlc_ts.wall_time);
            if (edge_wal_ && (inserted || has_props)) {
                EdgeMutationOp op{src_id, dst_id, hlc_ts.wall_time, lid, flags, static_cast<float>(weight)};
                edge_wal_->append(op);
            }
        }
        if (has_props) [[unlikely]] {
            std::string prop_blob = build_edge_props_blob(hlc_ts, payload);
            store_->put(std::string(KeyBuilder::edge_out_key(src_id, label, weight, dst_id)), prop_blob, INTERNAL_UID);
            store_->put(std::string(KeyBuilder::edge_in_key(dst_id, label, src_id)), std::move(prop_blob), INTERNAL_UID);
        }

        if (cdc_enabled_.load(std::memory_order_relaxed) && cdc_bus_) [[unlikely]] {
            GraphCdcEvent ev;
            ev.op = GraphCdcOp::EDGE_PUT;
            ev.hlc = hlc_ts;
            ev.src_id = src_id;
            ev.dst_id = dst_id;
            ev.label.assign(label.data(), label.size());
            ev.weight = weight;
            if (has_props) ev.payload.assign(payload.data(), payload.size());
            cdc_bus_->publish(std::move(ev));
        }

        if (has_cached_nodes_.load(std::memory_order_relaxed)) {
            invalidate_node_cache(src_id);
            invalidate_node_cache(dst_id);
        }
    }

    void del_edge(uint64_t src_id, std::string_view label, double weight, uint64_t dst_id) {
        const uint16_t lid = label_registry_.get_or_register(label);
        const auto hlc_ts = hlc_.now();
        uint16_t removed_flags = 0;
        float removed_weight = static_cast<float>(weight);
        bool deleted = false;
        {
            std::shared_lock<std::shared_mutex> global_lk(edge_global_mu_);
            const size_t stripe = static_cast<size_t>(telos_abi::morphekvg_batch_edge_stripe(src_id, dst_id));
            std::lock_guard<std::mutex> op_lk(edge_op_locks_[stripe]);
            deleted = adjacency_store_.del_edge(
                src_id, dst_id, lid, static_cast<float>(weight), &removed_flags, &removed_weight);
            if (edge_wal_ && deleted) {
                EdgeMutationOp op{src_id, dst_id, hlc_ts.wall_time, lid, EdgeMutationOp::OP_DELETE, removed_weight};
                edge_wal_->append(op);
            }
        }
        if ((removed_flags & PackedEdge::FLAG_HAS_PROPERTIES) != 0) {
            store_->del(std::string(KeyBuilder::edge_out_key(src_id, label, removed_weight, dst_id)), INTERNAL_UID);
            store_->del(std::string(KeyBuilder::edge_in_key(dst_id, label, src_id)), INTERNAL_UID);
        }

        if (cdc_enabled_.load(std::memory_order_relaxed) && cdc_bus_) [[unlikely]] {
            GraphCdcEvent ev;
            ev.op = GraphCdcOp::EDGE_DEL;
            ev.hlc = hlc_ts;
            ev.src_id = src_id;
            ev.dst_id = dst_id;
            ev.label.assign(label.data(), label.size());
            ev.weight = static_cast<double>(removed_weight);
            cdc_bus_->publish(std::move(ev));
        }

        if (has_cached_nodes_.load(std::memory_order_relaxed)) {
            invalidate_node_cache(src_id);
            invalidate_node_cache(dst_id);
        }
    }

    // ---- Atomic MutationBatch Execution ----
    bool apply_batch(const morphe::Buffer& batch_buf, uint32_t principal_id = INTERNAL_UID) {
        const size_t n = MutationBatch::item_count(batch_buf);
        if (n == 0) return true;

        std::vector<MutationItem> items;
        items.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            items.push_back(MutationBatch::read_item(batch_buf, i));
        }

        // Phase 1: Validate any CasRaw preconditions first (atomic fail-closed)
        for (const auto& it : items) {
            if (it.op == MutationOp::CasRaw) {
                auto res = store_->cas_put(std::string(it.key), std::string(it.value),
                                           it.expected_hash, principal_id, it.ttl_ms);
                if (!res.ok) return false;
                if (const auto nid = parse_node_key_id(it.key)) {
                    invalidate_node_cache(*nid);
                }
            }
        }

        // Phase 2: Apply remaining mutations
        for (const auto& it : items) {
            switch (it.op) {
                case MutationOp::PutRaw:
                    store_->put(std::string(it.key), std::string(it.value), principal_id);
                    emit_kv_cdc(GraphCdcOp::KV_PUT, it.key, it.value);
                    break;
                case MutationOp::CasRaw:
                    break; // already committed in phase 1
                case MutationOp::PutNode:
                    put_node(it.src, std::string(it.value));
                    break;
                case MutationOp::AddEdge:
                    add_edge(it.src, it.label, it.weight, it.dst, it.value);
                    break;
                case MutationOp::DelRaw:
                    store_->del(std::string(it.key), principal_id);
                    emit_kv_cdc(GraphCdcOp::KV_DEL, it.key, {});
                    break;
                case MutationOp::DelNode:
                    del_node(it.src);
                    break;
                case MutationOp::DelEdge:
                    del_edge(it.src, it.label, it.weight, it.dst);
                    break;
                case MutationOp::IncNodeInt: {
                    const size_t stripe = static_cast<size_t>(telos_abi::morphekvg_engine_rmw_stripe(it.src));
                    std::lock_guard<std::mutex> rmw_lock(node_rmw_locks_[stripe]);
                    const std::string nkey(KeyBuilder::node_key(it.src));
                    morphe::Buffer nbuf = store_->get(nkey, INTERNAL_UID);
                    if (nbuf.size() < morphe::config::node_size) nbuf.init_object();
                    morphe::HashedKey hk(it.key);
                    int64_t cur = 0;
                    if (auto iv = nbuf.try_get_i64(0, hk)) cur = *iv;
                    nbuf.set_i64(0, hk, cur + it.int_delta);
                    std::string out_bytes(reinterpret_cast<const char*>(nbuf.data()), nbuf.size());
                    store_->put(nkey, std::move(out_bytes), INTERNAL_UID);
                    invalidate_node_cache(it.src);
                    break;
                }
            }
        }
        return true;
    }

    void put_system_key(const std::string& key, const std::string& payload, uint32_t principal_id = ADMIN_UID) {
        if (!telos_abi::morphekvg_engine_can_write_system_key(principal_id)) {
            throw std::runtime_error("Unauthorized: Only ADMIN can modify system metadata");
        }
        store_->put(key, payload, INTERNAL_UID);
        emit_kv_cdc(GraphCdcOp::KV_PUT, key, payload);
    }

    void flush() {
        if (edge_wal_) edge_wal_->flush();
        if (!dict_path_.empty()) label_registry_.persist();
        store_->wait_all_shards();
        store_->flush();
    }

    void compact_wal() {
        if (store_) store_->compact_wal();
        compact_edge_wal();
        if (!dict_path_.empty()) label_registry_.persist();
    }

    // ---- Pointer Swizzling & Cache ----
    void swizzle_node(uint64_t id, std::shared_ptr<Node> ptr) {
        const size_t h = get_cache_shard(id);
        auto& shard = *cache_shards_[h];
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (auto it = shard.map.find(id); it != shard.map.end()) {
            it->second.node = std::move(ptr);
            if (shard.lru.begin() != it->second.lru_it) {
                shard.lru.splice(shard.lru.begin(), shard.lru, it->second.lru_it);
            }
            metrics_.cache_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (shard.map.size() >= settings_.node_cache_size_per_shard && !shard.lru.empty()) {
                shard.map.erase(shard.lru.back());
                shard.lru.pop_back();
            }
            shard.lru.push_front(id);
            shard.map[id] = {std::move(ptr), shard.lru.begin()};
            shard.count.store(shard.map.size(), std::memory_order_relaxed);
            has_cached_nodes_.store(true, std::memory_order_relaxed);
        }
    }

    std::shared_ptr<Node> get_swizzled(uint64_t id) {
        const size_t h = get_cache_shard(id);
        auto& shard = *cache_shards_[h];
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (auto it = shard.map.find(id); it != shard.map.end()) {
            if (shard.lru.begin() != it->second.lru_it) {
                shard.lru.splice(shard.lru.begin(), shard.lru, it->second.lru_it);
            }
            metrics_.cache_hits.fetch_add(1, std::memory_order_relaxed);
            return it->second.node;
        }
        metrics_.cache_misses.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    // ---- ZeroMQ PUB CDC ----
    bool enable_cdc(const std::string& endpoint, size_t max_queue_size = 65536, int sndhwm = 10000) {
        if (!cdc_bus_) cdc_bus_ = std::make_unique<CdcBus>(max_queue_size, sndhwm);
        const bool ok = cdc_bus_->start(endpoint);
        cdc_enabled_.store(ok, std::memory_order_release);
        return ok;
    }

    void disable_cdc() {
        cdc_enabled_.store(false, std::memory_order_release);
        if (cdc_bus_) cdc_bus_->stop();
    }

    [[nodiscard]] CdcBus* cdc_bus() const noexcept { return cdc_bus_.get(); }
    [[nodiscard]] bool is_cdc_enabled() const noexcept { return cdc_enabled_.load(std::memory_order_relaxed); }

    // ---- Substrate Accessors ----
    [[nodiscard]] morphekv::Engine* get_store() const noexcept { return store_.get(); }
    [[nodiscard]] PropertyIndex property_index() const noexcept { return PropertyIndex(store_.get()); }
    [[nodiscard]] FederationResolver& get_resolver() noexcept { return resolver_; }
    [[nodiscard]] const FederationResolver& get_resolver() const noexcept { return resolver_; }
    [[nodiscard]] ThreadPool& get_thread_pool() { return *get_thread_pool_ptr(); }
    [[nodiscard]] std::shared_ptr<ThreadPool> get_thread_pool_ptr() {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!pool_) {
            pool_ = std::make_shared<ThreadPool>();
        }
        return pool_;
    }

#ifdef MORPHEKVG_HAS_DENDRON_ACTIVE
    // ---- Optional Dendron ActiveType Governance ----
    [[nodiscard]] dendron::ActiveTypeRegistry& active_type_registry() noexcept { return active_types_; }
    [[nodiscard]] const dendron::ActiveTypeRegistry& active_type_registry() const noexcept { return active_types_; }

    [[nodiscard]] dendron::Result<std::shared_ptr<const dendron::ActiveType>>
    register_active_type_bundle(
        morphe::BufferView bundle_view,
        const dendron::synth::IBundleSealer& sealer,
        dendron::synth::UnpackOptions opts = {}) {
        using Ret = dendron::Result<std::shared_ptr<const dendron::ActiveType>>;
        auto fail = [](dendron::ErrorCode code, std::string msg) {
            return Ret::failure(dendron::Diagnostic{
                dendron::Severity::Error, code, std::move(msg), dendron::kInvalidNode, {}});
        };
        try {
            opts.allow_verified_only = false;
            auto schema = dendron::default_active_schema();
            auto unpacked = dendron::synth::unpack_verified_bundle(
                bundle_view, "l3kvg.active_type.v1", schema->fingerprint(), sealer, opts);
            if (!unpacked.ok()) return Ret::failure(unpacked.diagnostics());

            const auto& view = unpacked.value();
            if (view.lifecycle.status != dendron::synth::BundleStatus::Approved) {
                return fail(dendron::ErrorCode::DomainValidationFailed,
                            "ActiveType bundle must have APPROVED lifecycle status");
            }
            if (view.artifact_kind != dendron::synth::ArtifactKind::ActiveTypeSpec) {
                return fail(dendron::ErrorCode::DomainValidationFailed,
                            "ActiveType bundle artifact_kind mismatch");
            }
            if (view.payload_bytes.empty()) {
                return fail(dendron::ErrorCode::WireDecodeError,
                            "ActiveType bundle payload_lite3 is empty");
            }

            const morphe::Buffer payload_buf =
                morphe::Buffer::from_view(view.payload_bytes.data(), view.payload_bytes.size());
            auto compiled_res = dendron::ActiveType::compile_lite3(
                payload_buf, &active_types_, schema, view.exec_limits.vm_limits);
            if (!compiled_res.ok()) return Ret::failure(compiled_res.diagnostics());

            auto compiled = std::move(compiled_res.value());
            if (!compiled) {
                return fail(dendron::ErrorCode::DomainValidationFailed, "Compiled ActiveType is null");
            }
            if (compiled->max_program_bytecode_ops() > view.exec_limits.max_bytecode_ops) {
                return fail(dendron::ErrorCode::DomainValidationFailed,
                            "Compiled ActiveType exceeds max_bytecode_ops");
            }

            std::lock_guard<std::mutex> reg_lock(active_type_reg_mu_);
            if (auto existing =
                    active_types_.find_by_name_version(compiled->name(), compiled->version())) {
                if (existing->type_fingerprint() == compiled->type_fingerprint()) {
                    return Ret::success(std::move(existing));
                }
                return fail(dendron::ErrorCode::DuplicateDefinition,
                            "ActiveType '" + compiled->qualified_name() +
                                "' is already registered with a different fingerprint");
            }
            if (!active_types_.register_type(compiled)) {
                return fail(dendron::ErrorCode::DomainValidationFailed,
                            "Failed to register ActiveType '" + compiled->qualified_name() + "'");
            }
            return Ret::success(std::move(compiled));
        } catch (const std::exception& e) {
            return fail(dendron::ErrorCode::WireDecodeError, e.what());
        } catch (...) {
            return fail(dendron::ErrorCode::WireDecodeError,
                        "Unknown exception in register_active_type_bundle");
        }
    }

    void bind_active_type_prefix(std::string prefix, std::shared_ptr<const dendron::ActiveType> type) {
        if (prefix.empty() || !type) return;
        active_types_.register_type(type);
        std::unique_lock<std::shared_mutex> lock(active_prefix_mu_);
        bool replaced = false;
        for (auto& [p, t] : active_prefixes_) {
            if (p == prefix) {
                t = std::move(type);
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            active_prefixes_.emplace_back(std::move(prefix), std::move(type));
            std::sort(active_prefixes_.begin(), active_prefixes_.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                          return a.first < b.first;
                      });
        }
        has_active_prefixes_.store(!active_prefixes_.empty(), std::memory_order_release);
    }

    bool unbind_active_type_prefix(std::string_view prefix) {
        if (prefix.empty()) return false;
        std::unique_lock<std::shared_mutex> lock(active_prefix_mu_);
        auto it = std::find_if(active_prefixes_.begin(), active_prefixes_.end(),
                               [&](const auto& entry) { return entry.first == prefix; });
        if (it == active_prefixes_.end()) return false;
        active_prefixes_.erase(it);
        has_active_prefixes_.store(!active_prefixes_.empty(), std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::shared_ptr<const dendron::ActiveType> resolve_active_type(
        std::string_view key,
        morphe::BufferView payload = {}) const {
        if (has_active_prefixes_.load(std::memory_order_acquire)) {
            std::shared_lock<std::shared_mutex> lock(active_prefix_mu_);
            for (const auto& [prefix, type] : active_prefixes_) {
                if (key.starts_with(prefix)) return type;
            }
        }
        if (!payload.empty()) {
            return active_types_.resolve_from_buffer(payload);
        }
        return nullptr;
    }

    [[nodiscard]] dendron::ActiveValidationResult put_active(
        std::string_view key,
        morphe::BufferView payload,
        std::shared_ptr<const dendron::ActiveType> explicit_type = nullptr,
        uint32_t principal_id = INTERNAL_UID,
        morphe::BufferView ctx = {}) {
        if (!store_ || key.empty()) {
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::DomainValidationFailed, {},
                "key is empty or store is unavailable"};
        }
        if (principal_id != INTERNAL_UID && principal_id != ADMIN_UID) {
            const auto perm = store_->credentials().check_permission(principal_id, key);
            if (!(perm & morphekv::Permission::WRITE) && !(perm & morphekv::Permission::ADMIN)) {
                return dendron::ActiveValidationResult{
                    false, dendron::ErrorCode::DomainValidationFailed, {},
                    "Unauthorized: Access Denied for key " + std::string(key)};
            }
        }

        const auto node_id = parse_node_key_id(key);
        const size_t stripe = key_rmw_stripe(key, node_id, node_rmw_locks_.size());
        std::lock_guard<std::mutex> lock(node_rmw_locks_[stripe]);

        auto bound_type = resolve_active_type(key);
        auto type = explicit_type ? explicit_type : resolve_active_type(key, payload);
        if (!type) {
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::UnknownOp, {}, "no ActiveType resolved for key"};
        }

        dendron::EvalFrame frame;
        auto vr = type->validate(payload, frame, ctx);
        if (!vr.ok) return vr;

        try {
            auto existing_blob = store_->get_blob(key, INTERNAL_UID);
            if (existing_blob) {
                auto bv = existing_blob->view();
                if (bv.size() < sizeof(morphe::PackedNodeLayout)) {
                    return dendron::ActiveValidationResult{
                        false, dendron::ErrorCode::WireDecodeError, {},
                        "Existing stored blob is malformed or truncated"};
                }
                morphe::BufferView old_view(bv.data(), bv.size());
                if (!bound_type) {
                    if (auto stored_type = active_types_.resolve_from_buffer(old_view)) {
                        const bool name_diff = (type->name() != stored_type->name());
                        const bool same_ver_fp_diff =
                            (type->version() == stored_type->version() &&
                             type->type_fingerprint() != stored_type->type_fingerprint());
                        if (name_diff || same_ver_fp_diff) {
                            return dendron::ActiveValidationResult{
                                false, dendron::ErrorCode::TypeMismatch, {},
                                "Cannot override existing ActiveType '" +
                                    stored_type->qualified_name() + "' with '" +
                                    type->qualified_name() + "'"};
                        }
                    }
                }
                morphe::Buffer migrated_buf;
                morphe::BufferView cur_old_view;
                auto mig_res = maybe_migrate_old_view(
                    *type, active_types_, old_view, migrated_buf, frame, ctx, cur_old_view);
                if (!mig_res.ok) return mig_res;
                auto gr = type->can_transition(cur_old_view, payload, frame, ctx);
                if (!gr.ok) return gr;
            }

            std::string key_str(key.data(), key.size());
            std::string payload_str(reinterpret_cast<const char*>(payload.data()), payload.size());
            store_->put(std::move(key_str), std::move(payload_str), principal_id);
        } catch (const std::exception& e) {
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::DomainValidationFailed, {}, e.what()};
        }

        if (node_id.has_value()) invalidate_node_cache(*node_id);
        emit_kv_cdc(GraphCdcOp::KV_PUT, key,
                    std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()));
        return dendron::ActiveValidationResult{true, dendron::ErrorCode::Ok, {}, {}};
    }

    [[nodiscard]] dendron::ActiveValidationResult invoke_active_method(
        std::string_view key,
        std::string_view method_name,
        morphe::Buffer& out,
        std::shared_ptr<const dendron::ActiveType> explicit_type = nullptr,
        uint32_t principal_id = INTERNAL_UID,
        morphe::BufferView ctx = {}) {
        if (!store_ || key.empty()) {
            out.clear();
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::DomainValidationFailed,
                std::string(method_name), "key is empty or store is unavailable"};
        }
        if (principal_id != INTERNAL_UID && principal_id != ADMIN_UID) {
            const auto perm = store_->credentials().check_permission(principal_id, key);
            const bool can_read = (perm & morphekv::Permission::READ) || (perm & morphekv::Permission::ADMIN);
            const bool can_write = (perm & morphekv::Permission::WRITE) || (perm & morphekv::Permission::ADMIN);
            if (!can_read || !can_write) {
                out.clear();
                return dendron::ActiveValidationResult{
                    false, dendron::ErrorCode::DomainValidationFailed,
                    std::string(method_name), "Unauthorized: Access Denied for key " + std::string(key)};
            }
        }

        const auto node_id = parse_node_key_id(key);
        const size_t stripe = key_rmw_stripe(key, node_id, node_rmw_locks_.size());
        std::lock_guard<std::mutex> lock(node_rmw_locks_[stripe]);

        try {
            auto existing_blob = store_->get_blob(key, principal_id);
            if (!existing_blob || existing_blob->view().size() < sizeof(morphe::PackedNodeLayout)) {
                out.clear();
                return dendron::ActiveValidationResult{
                    false, dendron::ErrorCode::DomainValidationFailed,
                    std::string(method_name), "key not found"};
            }
            auto bv = existing_blob->view();
            morphe::BufferView raw_view(bv.data(), bv.size());
            auto bound_type = resolve_active_type(key);
            auto type = explicit_type ? explicit_type : resolve_active_type(key, raw_view);
            if (!type) {
                out.clear();
                return dendron::ActiveValidationResult{
                    false, dendron::ErrorCode::UnknownOp,
                    std::string(method_name), "no ActiveType resolved for key"};
            }
            if (!bound_type && explicit_type) {
                if (auto stored_type = active_types_.resolve_from_buffer(raw_view)) {
                    const bool name_diff = (type->name() != stored_type->name());
                    const bool same_ver_fp_diff =
                        (type->version() == stored_type->version() &&
                         type->type_fingerprint() != stored_type->type_fingerprint());
                    if (name_diff || same_ver_fp_diff) {
                        out.clear();
                        return dendron::ActiveValidationResult{
                            false, dendron::ErrorCode::TypeMismatch,
                            std::string(method_name),
                            "Cannot override existing ActiveType '" +
                                stored_type->qualified_name() + "' with '" +
                                type->qualified_name() + "'"};
                    }
                }
            }

            dendron::EvalFrame frame;
            morphe::Buffer migrated_buf;
            morphe::BufferView cur_view;
            auto mig_res = maybe_migrate_old_view(
                *type, active_types_, raw_view, migrated_buf, frame, ctx, cur_view);
            if (!mig_res.ok) {
                out.clear();
                return mig_res;
            }
            auto mr = type->invoke_method(cur_view, method_name, out, frame, ctx);
            if (!mr.ok) {
                out.clear();
                return mr;
            }

            std::string key_str(key.data(), key.size());
            std::string out_str(reinterpret_cast<const char*>(out.data()), out.size());
            store_->put(std::move(key_str), std::move(out_str), principal_id);
            if (node_id.has_value()) invalidate_node_cache(*node_id);
            emit_kv_cdc(GraphCdcOp::KV_PUT, key,
                        std::string_view(reinterpret_cast<const char*>(out.data()), out.size()));
            return mr;
        } catch (const std::exception& e) {
            out.clear();
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::DomainValidationFailed,
                std::string(method_name), e.what()};
        }
    }
#endif
    [[nodiscard]] AdjacencyStore& get_adjacency_store() noexcept { return adjacency_store_; }
    [[nodiscard]] const AdjacencyStore& get_adjacency_store() const noexcept { return adjacency_store_; }
    [[nodiscard]] LabelRegistry& get_label_registry() noexcept { return label_registry_; }
    [[nodiscard]] const LabelRegistry& get_label_registry() const noexcept { return label_registry_; }
    [[nodiscard]] BinaryEdgeWAL* get_edge_wal() noexcept { return edge_wal_.get(); }
    [[nodiscard]] HLCProvider& get_hlc() noexcept { return hlc_; }
    [[nodiscard]] SREMetrics& get_metrics() noexcept { return metrics_; }
    [[nodiscard]] const Settings& get_settings() const noexcept { return settings_; }
    [[nodiscard]] uint64_t get_cache_epoch() const noexcept { return cache_epoch_.load(std::memory_order_relaxed); }

private:
    struct CacheShard {
        mutable std::mutex mutex;
        using LruList = std::list<uint64_t>;
        struct CacheEntry {
            std::shared_ptr<Node> node;
            LruList::iterator lru_it;
        };
        std::unordered_map<uint64_t, CacheEntry> map;
        LruList lru;
        std::atomic<size_t> count{0};
    };

    static uint64_t next_engine_instance_id() noexcept {
        static std::atomic<uint64_t> s_id{1};
        return s_id.fetch_add(1, std::memory_order_relaxed);
    }

    size_t get_cache_shard(uint64_t id) const noexcept {
        return static_cast<size_t>(telos_abi::morphekvg_engine_cache_shard(id, settings_.node_cache_shards));
    }

    void invalidate_node_cache(uint64_t id) {
        cache_epoch_.fetch_add(1, std::memory_order_relaxed);
        if (!has_cached_nodes_.load(std::memory_order_relaxed)) return;
        auto& shard = *cache_shards_[get_cache_shard(id)];
        if (shard.count.load(std::memory_order_relaxed) == 0) return;
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (auto it = shard.map.find(id); it != shard.map.end()) {
            shard.lru.erase(it->second.lru_it);
            shard.map.erase(it);
            shard.count.store(shard.map.size(), std::memory_order_relaxed);
        }
    }

    void emit_kv_cdc(GraphCdcOp op, std::string_view key, std::string_view payload) {
        if (!cdc_enabled_.load(std::memory_order_relaxed) || !cdc_bus_) return;
        GraphCdcEvent ev;
        ev.op = op;
        ev.hlc = hlc_.now();
        ev.key.assign(key.data(), key.size());
        if (!payload.empty()) ev.payload.assign(payload.data(), payload.size());
        cdc_bus_->publish(std::move(ev));
    }

    static std::string build_edge_props_blob(const HLCTimestamp& ts, std::string_view payload) {
        using namespace morphe::literals;
        morphe::Buffer buf;
        buf.init_object();
        ts.write_to_buffer(buf, 0, "ts");
        if (!payload.empty()) {
            if (morphekv::is_json_payload(payload)) {
                try {
                    morphe::Buffer pbuf = morphe::json::from_json_string(payload);
                    buf.set_bytes(0, "props_raw"_hk,
                                  std::span<const std::byte>(reinterpret_cast<const std::byte*>(pbuf.data()),
                                                             pbuf.size()));
                    // Also store parsed properties under "props" for direct Edge::get_attribute lookup
                    const size_t pofs = buf.set_obj(0, "props"_hk);
                    for (auto it = pbuf.begin(0), end = pbuf.end(0); it != end; ++it) {
                        morphe::HashedKey hk(it->key);
                        switch (it->value_type) {
                            case morphe::Type::Int64:
                                if (auto v = pbuf.try_get_i64(0, hk)) buf.set_i64(pofs, hk, *v);
                                break;
                            case morphe::Type::Float64:
                                if (auto v = pbuf.try_get_f64(0, hk)) buf.set_f64(pofs, hk, *v);
                                break;
                            case morphe::Type::String:
                                if (auto v = pbuf.try_get_str(0, hk)) buf.set_str(pofs, hk, *v);
                                break;
                            case morphe::Type::Bool:
                                if (auto v = pbuf.try_get_bool(0, hk)) buf.set_bool(pofs, hk, *v);
                                break;
                            default:
                                break;
                        }
                    }
                } catch (...) {
                    buf.set_str(0, "props"_hk, payload);
                }
            } else {
                buf.set_str(0, "props"_hk, payload);
            }
        }
        return std::string(reinterpret_cast<const char*>(buf.data()), buf.size());
    }

    void compact_edge_wal() {
        if (!edge_wal_) return;
        std::unique_lock<std::shared_mutex> edge_lock(edge_global_mu_);
        std::vector<EdgeMutationOp> live;
        adjacency_store_.snapshot_active_edges(
            [&](size_t n) { live.reserve(n); },
            [&](uint64_t src, const PackedEdge& pe) {
                live.push_back(EdgeMutationOp{src, pe.target_id, pe.hlc_timestamp, pe.label_id, pe.flags, pe.weight});
            });
        // Rewrite compacted snapshot cleanly
        const std::string path = (std::filesystem::is_directory(db_path_) ? (db_path_ + "/edges.wal") : (db_path_ + ".edges.wal"));
        const std::string tmp = path + ".compact";
        {
            BinaryEdgeWAL new_wal(tmp);
            new_wal.append_batch(live);
            new_wal.flush();
            new_wal.close();
        }
        edge_wal_->close();
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        edge_wal_ = std::make_unique<BinaryEdgeWAL>(path);
    }

    static std::optional<uint64_t> parse_node_key_id(std::string_view key) noexcept {
        if (key.size() > 4 && key.starts_with("n:{") && key.back() == '}') {
            uint64_t nid = 0;
            const std::string_view hex = key.substr(3, key.size() - 4);
            auto [ptr, ec] = std::from_chars(hex.data(), hex.data() + hex.size(), nid, 16);
            if (ec == std::errc{} && ptr == hex.data() + hex.size()) return nid;
        }
        return std::nullopt;
    }

#ifdef MORPHEKVG_HAS_DENDRON_ACTIVE
    static size_t key_rmw_stripe(std::string_view key, std::optional<uint64_t> node_id, size_t num_stripes) noexcept {
        if (node_id.has_value()) return static_cast<size_t>(*node_id & (num_stripes - 1));
        return std::hash<std::string_view>{}(key) & (num_stripes - 1);
    }

    static dendron::ActiveValidationResult maybe_migrate_old_view(
        const dendron::ActiveType& target_type,
        const dendron::ActiveTypeRegistry& registry,
        morphe::BufferView old_view,
        morphe::Buffer& migrated_buf,
        dendron::EvalFrame& frame,
        morphe::BufferView ctx,
        morphe::BufferView& out_view) {
        out_view = old_view;
        static constexpr morphe::HashedKey kHkType("__type");
        static constexpr morphe::HashedKey kHkFp("__fp");
        std::string old_ver;
        try {
            if (auto fp_opt = old_view.try_get_i64(0, kHkFp); fp_opt.has_value()) {
                const uint64_t fp = static_cast<uint64_t>(*fp_opt);
                if (fp == target_type.type_fingerprint()) {
                    return dendron::ActiveValidationResult{true, dendron::ErrorCode::Ok, {}, {}};
                }
                if (auto fp_type = registry.find_by_fingerprint(fp)) {
                    if (fp_type->name() == target_type.name() && fp_type->version() != target_type.version()) {
                        old_ver = fp_type->version();
                    }
                }
            }
            if (old_ver.empty()) {
                if (auto type_tag = old_view.try_get_str(0, kHkType); type_tag.has_value()) {
                    const size_t at = type_tag->find('@');
                    if (at != std::string_view::npos && at > 0 && at + 1 < type_tag->size()) {
                        const std::string_view tag_name = type_tag->substr(0, at);
                        const std::string_view tag_ver = type_tag->substr(at + 1);
                        if (tag_name == target_type.name() && tag_ver != target_type.version()) {
                            old_ver.assign(tag_ver.data(), tag_ver.size());
                        }
                    }
                }
            }
        } catch (...) {
            return dendron::ActiveValidationResult{
                false, dendron::ErrorCode::WireDecodeError, {},
                "Failed to inspect stored object type tags"};
        }
        if (old_ver.empty()) {
            return dendron::ActiveValidationResult{true, dendron::ErrorCode::Ok, {}, {}};
        }
        auto mig_res = target_type.migrate(old_view, old_ver, migrated_buf, frame, ctx);
        if (!mig_res.ok) return mig_res;
        out_view = migrated_buf.view();
        return dendron::ActiveValidationResult{true, dendron::ErrorCode::Ok, {}, {}};
    }

    dendron::ActiveTypeRegistry active_types_;
    std::mutex active_type_reg_mu_;
    mutable std::shared_mutex active_prefix_mu_;
    std::vector<std::pair<std::string, std::shared_ptr<const dendron::ActiveType>>> active_prefixes_;
    std::atomic<bool> has_active_prefixes_{false};
#endif

    std::string db_path_;
    std::string dict_path_;
    FederationResolver resolver_;
    std::mutex pool_mu_;
    std::shared_ptr<ThreadPool> pool_;
    LabelRegistry label_registry_;
    AdjacencyStore adjacency_store_;
    std::unique_ptr<BinaryEdgeWAL> edge_wal_;
    std::shared_mutex edge_global_mu_;
    std::array<std::mutex, 256> edge_op_locks_;
    std::array<std::mutex, 64> node_rmw_locks_;
    std::array<std::mutex, 64> atomic_incr_locks_;

    std::unique_ptr<morphekv::Engine> store_;
    Settings settings_;
    std::vector<std::unique_ptr<CacheShard>> cache_shards_;
    std::atomic<uint64_t> cache_epoch_{1};
    std::atomic<bool> has_cached_nodes_{false};
    uint64_t engine_instance_id_{0};
    HLCProvider hlc_;
    SREMetrics metrics_;

    std::unique_ptr<CdcBus> cdc_bus_;
    std::atomic<bool> cdc_enabled_{false};
};

// ---- Out-of-line Node methods needing Engine definition ----
inline bool Node::try_load_local(uint32_t principal_id) {
    using namespace morphe::literals;
    const std::string_view key = KeyBuilder::node_key(id_);
    if (!telos_abi::morphekvg_engine_is_privileged_uid(principal_id)) {
        const auto perm = engine_->get_store()->credentials().check_permission(principal_id, key);
        if (!(perm & morphekv::Permission::READ) && !(perm & morphekv::Permission::ADMIN)) return false;
    }
    if (loaded_.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lock(loading_mutex_);
    if (loaded_.load(std::memory_order_relaxed)) return true;

    auto blob = engine_->get_store()->get_blob(key, INTERNAL_UID);
    if (blob && !blob->view().empty()) {
        blob_pin_ = std::move(blob);
        auto v = blob_pin_->view();
        payload_ = morphe::Buffer::from_view(v.data(), v.size());
        if (payload_->size() >= morphe::config::node_size) {
            if (auto b = payload_->try_get_i64(0, "bloom"_hk)) {
                bloom_filter_.store(static_cast<uint64_t>(*b), std::memory_order_relaxed);
            } else {
                bloom_filter_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_relaxed);
            }
        }
        loaded_.store(true, std::memory_order_release);
        return true;
    }
    loaded_.store(true, std::memory_order_release);
    return true;
}

inline void Node::ensure_loaded() {
    if (!loaded_.load(std::memory_order_acquire)) {
        (void)try_load_local(INTERNAL_UID);
    }
}

inline void Node::get_neighbors_into(std::vector<uint64_t>& out, std::string_view label,
                                     double min_weight, uint32_t principal_id) {
    (void)principal_id;
    out.clear();
    uint16_t lid = 0;
    if (!label.empty()) {
        lid = engine_->get_label_registry().lookup(label);
        if (lid == 0) return;
    }
    engine_->get_adjacency_store().filter_outgoing_edges(id_, lid, static_cast<float>(min_weight), out);
}

inline void Node::get_in_neighbors_into(std::vector<uint64_t>& out, std::string_view label,
                                        uint32_t principal_id) {
    (void)principal_id;
    out.clear();
    uint16_t lid = 0;
    if (!label.empty()) {
        lid = engine_->get_label_registry().lookup(label);
        if (lid == 0) return;
    }
    engine_->get_adjacency_store().for_each_incoming_edge(id_, [&](const PackedEdge& pe) {
        if (pe.is_active() && (lid == 0 || pe.label_id == lid)) {
            out.push_back(pe.target_id);
        }
    });
}

inline std::vector<uint64_t> Node::get_neighbors(std::string_view label, double min_weight,
                                                 uint32_t principal_id) {
    std::vector<uint64_t> out;
    get_neighbors_into(out, label, min_weight, principal_id);
    return out;
}

inline std::vector<uint64_t> Node::get_in_neighbors(std::string_view label, uint32_t principal_id) {
    std::vector<uint64_t> out;
    get_in_neighbors_into(out, label, principal_id);
    return out;
}

inline std::vector<std::shared_ptr<Edge>> Node::get_edges(std::string_view label, double min_weight,
                                                          uint32_t principal_id) {
    uint16_t lid = 0;
    if (!label.empty()) {
        lid = engine_->get_label_registry().lookup(label);
        if (lid == 0) return {};
    }
    auto snap = engine_->get_adjacency_store().get_outgoing_edges_snapshot(id_);
    std::vector<std::shared_ptr<Edge>> edges;
    edges.reserve(snap.size());
    for (const auto& pe : snap) {
        if (pe.is_active() && (lid == 0 || pe.label_id == lid) && pe.weight >= min_weight) {
            std::string edge_label(engine_->get_label_registry().get_label(pe.label_id));
            std::optional<morphe::Buffer> payload_buf;
            if (pe.has_properties()) {
                const std::string_view key = KeyBuilder::edge_out_key(id_, edge_label, pe.weight, pe.target_id);
                morphe::Buffer buf = engine_->get_store()->get(key, principal_id);
                if (buf.size() > 0) payload_buf = std::move(buf);
            }
            edges.push_back(std::make_shared<Edge>(engine_, id_, std::move(edge_label),
                                                   pe.weight, pe.target_id, std::move(payload_buf)));
        }
    }
    return edges;
}

inline std::vector<std::shared_ptr<Node>> Node::get_hot_neighbors(std::string_view label, double min_weight) {
    auto ids = get_neighbors(label, min_weight);
    std::vector<std::shared_ptr<Node>> out;
    out.reserve(ids.size());
    for (uint64_t nid : ids) out.push_back(engine_->get_node(nid));
    return out;
}

} // namespace morphekvg

#pragma once

#include "morphekvg/morphekvg.hpp"

#include <xxhash.h>

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace morphekvg {

enum class CircuitState : uint32_t {
    CLOSED = 0,
    OPEN = 1,
    HALF_OPEN = 2,
};

class CircuitBreaker {
public:
    explicit CircuitBreaker(uint32_t failure_threshold = 3, int64_t reset_timeout_ms = 5000) noexcept
        : threshold_(failure_threshold), reset_timeout_ms_(reset_timeout_ms) {}

    [[nodiscard]] bool allow_request() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        const int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_failure_).count();
        const bool ok = telos_abi::morphekvg_fed_breaker_allow_request(
            static_cast<uint32_t>(state_), elapsed, reset_timeout_ms_);
        if (ok && state_ == CircuitState::OPEN) {
            state_ = CircuitState::HALF_OPEN;
        }
        return ok;
    }

    void record_success() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        failures_ = 0;
        state_ = CircuitState::CLOSED;
    }

    void record_failure() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++failures_;
        last_failure_ = std::chrono::steady_clock::now();
        state_ = static_cast<CircuitState>(
            telos_abi::morphekvg_fed_breaker_on_failure(failures_, threshold_));
    }

    [[nodiscard]] CircuitState state() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

private:
    uint32_t threshold_;
    int64_t reset_timeout_ms_;
    mutable std::mutex mu_;
    CircuitState state_{CircuitState::CLOSED};
    uint32_t failures_{0};
    std::chrono::steady_clock::time_point last_failure_{};
};

class FederationResolver {
public:
    explicit FederationResolver(uint32_t local_node_id = 1) noexcept
        : local_node_id_(local_node_id) {}

    void register_local_cluster(std::string name, uint16_t id) {
        std::unique_lock lk(mutex_);
        local_cluster_id_ = id;
        cluster_name_to_id_[name] = id;
        federation_map_[id] = {std::move(name), nullptr};
    }

    void register_federation(std::string name, uint16_t id, std::vector<std::string> endpoints) {
        std::unique_lock lk(mutex_);
        cluster_name_to_id_[name] = id;
        federation_map_[id] = {std::move(name), std::make_shared<const std::vector<std::string>>(std::move(endpoints))};
        if (id != local_cluster_id_) {
            has_remote_clusters_.store(true, std::memory_order_relaxed);
        }
    }

    void add_local_ring_node(uint32_t node_id) {
        std::unique_lock lk(mutex_);
        for (uint32_t id : ring_nodes_) {
            if (id == node_id) return;
        }
        ring_nodes_.push_back(node_id);
        std::sort(ring_nodes_.begin(), ring_nodes_.end());
    }

    [[nodiscard]] uint32_t get_node_owner(uint64_t vertex_id) const noexcept {
        std::shared_lock lk(mutex_);
        const bool has_ring = !ring_nodes_.empty();
        const uint32_t ring_owner = has_ring ? pick_ring_owner_locked(vertex_id) : local_node_id_;
        return telos_abi::morphekvg_fed_resolve_owner(
            vertex_id, local_cluster_id_, ring_owner, local_node_id_, has_ring);
    }

    [[nodiscard]] bool is_local(uint64_t vertex_id) const noexcept {
        std::shared_lock lk(mutex_);
        const bool has_ring = !ring_nodes_.empty();
        const uint32_t ring_owner = has_ring ? pick_ring_owner_locked(vertex_id) : local_node_id_;
        return telos_abi::morphekvg_fed_is_local_vertex(
            vertex_id, local_cluster_id_, ring_owner, local_node_id_, has_ring);
    }

    [[nodiscard]] bool should_broadcast(uint16_t origin_cluster_id) const noexcept {
        std::shared_lock lk(mutex_);
        return telos_abi::morphekvg_fed_should_broadcast(origin_cluster_id, local_cluster_id_);
    }

    [[nodiscard]] bool is_local_cluster(uint16_t cluster_id) const noexcept {
        std::shared_lock lk(mutex_);
        return cluster_id == local_cluster_id_;
    }

    [[nodiscard]] uint32_t get_local_node_id() const noexcept { return local_node_id_; }
    [[nodiscard]] uint16_t get_local_cluster_id() const noexcept {
        std::shared_lock lk(mutex_);
        return local_cluster_id_;
    }
    [[nodiscard]] bool has_remote_clusters() const noexcept {
        return has_remote_clusters_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::vector<uint16_t> get_remote_cluster_ids() const {
        std::shared_lock lk(mutex_);
        std::vector<uint16_t> ids;
        for (const auto& [id, _] : federation_map_) {
            if (id != local_cluster_id_) ids.push_back(id);
        }
        return ids;
    }

    [[nodiscard]] std::shared_ptr<const std::vector<std::string>>
    get_federation_endpoints(uint16_t cluster_id) const noexcept {
        std::shared_lock lk(mutex_);
        if (auto it = federation_map_.find(cluster_id); it != federation_map_.end()) {
            return it->second.endpoints;
        }
        return nullptr;
    }

    [[nodiscard]] uint64_t parse_uuid(std::string_view uuid_str) const {
        std::string_view local_uuid = uuid_str;
        uint16_t cluster_id = 0;
        bool found_cluster = false;

        if (const size_t colon_pos = uuid_str.find(':'); colon_pos != std::string_view::npos) {
            const std::string_view cname = uuid_str.substr(0, colon_pos);
            std::shared_lock lk(mutex_);
            if (auto it = cluster_name_to_id_.find(std::string(cname)); it != cluster_name_to_id_.end()) {
                local_uuid = uuid_str.substr(colon_pos + 1);
                cluster_id = it->second;
                found_cluster = true;
            } else if (!cluster_name_to_id_.empty()) {
                throw std::runtime_error("Unknown cluster in UUID: " + std::string(cname));
            }
        }
        if (!found_cluster) {
            std::shared_lock lk(mutex_);
            cluster_id = local_cluster_id_;
        }

        if (telos_abi::morphekvg_fed_is_hex16_uuid(as_slice(local_uuid))) {
            uint64_t parsed = 0;
            auto [ptr, ec] = std::from_chars(local_uuid.data(), local_uuid.data() + 16, parsed, 16);
            if (ec == std::errc{} && ptr == local_uuid.data() + 16) return parsed;
        }

        const uint64_t hash = XXH3_64bits(local_uuid.data(), local_uuid.size());
        return FederationID::pack(cluster_id, hash);
    }

private:
    struct ClusterInfo {
        std::string name;
        std::shared_ptr<const std::vector<std::string>> endpoints;
    };

    uint32_t pick_ring_owner_locked(uint64_t vertex_id) const noexcept {
        if (ring_nodes_.empty()) return local_node_id_;
        const uint64_t h = XXH3_64bits(&vertex_id, sizeof(vertex_id));
        return ring_nodes_[static_cast<size_t>(h % ring_nodes_.size())];
    }

    mutable std::shared_mutex mutex_;
    uint32_t local_node_id_{1};
    uint16_t local_cluster_id_{0};
    std::atomic<bool> has_remote_clusters_{false};
    std::vector<uint32_t> ring_nodes_;
    std::unordered_map<uint16_t, ClusterInfo> federation_map_;
    std::unordered_map<std::string, uint16_t> cluster_name_to_id_;
};

} // namespace morphekvg

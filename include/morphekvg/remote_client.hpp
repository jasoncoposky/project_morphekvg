#pragma once

#include "morphekvg/mutation_batch.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/rpc_protocol.hpp"

#include <zmq.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace morphekvg {

namespace remote_client_detail {

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return (static_cast<uint32_t>(src[0])) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline float read_f32_le(const uint8_t* src) noexcept {
    const uint32_t bits = read_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline bool is_valid_lite3_object(std::string_view sv) noexcept {
    if (sv.size() < morphe::config::node_size) {
        return false;
    }
    morphe::PackedNodeLayout root{};
    std::memcpy(&root, sv.data(), sizeof(root));
    const morphe::NodeView nv(&root);
    return nv.type() == morphe::Type::Object &&
           nv.key_count() <= morphe::config::node_key_count &&
           nv.size() <= sv.size();
}

struct AlignedLite3View {
    morphe::Buffer owned;
    morphe::BufferView view{};

    explicit AlignedLite3View(std::string_view sv) {
        if (sv.empty()) {
            return;
        }
        const auto addr = reinterpret_cast<uintptr_t>(sv.data());
        if ((addr % alignof(morphe::PackedNodeLayout)) == 0) {
            view = morphe::BufferView(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
        } else {
            owned = morphe::Buffer(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
            view = owned.view();
        }
    }
};

} // namespace remote_client_detail

/**
 * @brief Thread-safe, fork-safe ZeroMQ DEALER client for MorphekvgRpcServer.
 *
 * Uses per-thread ZMQ_DEALER sockets keyed by (client_instance, fork_epoch, cluster_id).
 * On POSIX fork(), the child calls reset_after_fork(), which marks the inherited pre-fork
 * ZMQ context and sockets as abandoned (never invoking zmq_close/zmq_ctx_term on them,
 * avoiding libzmq post-fork deadlocks) and establishes a clean ZMQ context for the child.
 * During normal non-forked destruction, all sockets are cleanly closed with ZMQ_LINGER=0
 * before terminating the ZMQ context.
 */
class RemoteClient {
public:
    RemoteClient()
        : instance_id_(next_instance_id()),
          ctx_(std::make_shared<ContextHolder>(1)) {}

    ~RemoteClient() {
        std::shared_ptr<ContextHolder> holder;
        {
            std::lock_guard<std::mutex> lk(ctx_mu_);
            holder = std::move(ctx_);
        }
        if (holder) {
            holder->shutdown();
        }
    }

    RemoteClient(const RemoteClient&) = delete;
    RemoteClient& operator=(const RemoteClient&) = delete;

    void add_peer(uint32_t cluster_id, std::string endpoint) {
        std::unique_lock<std::shared_mutex> lk(peers_mu_);
        peers_[cluster_id] = std::move(endpoint);
    }

    void set_timeout_ms(int timeout_ms) noexcept {
        timeout_ms_.store(timeout_ms > 0 ? timeout_ms : 1, std::memory_order_release);
    }

    void reset_after_fork() {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        if (ctx_ && ctx_->abandoned) {
            // Abandon inherited libzmq context & sockets without calling zmq_close/zmq_ctx_term
            ctx_->abandoned->store(true, std::memory_order_release);
        }
        const uint64_t new_epoch = fork_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        ctx_ = std::make_shared<ContextHolder>(new_epoch);
    }

    // ---- All 14 RPC Opcodes ----

    [[nodiscard]] bool health(uint32_t cluster_id) {
        using namespace morphe::literals;
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::Health, "", st, resp) || st != RpcStatus::Ok) {
            return false;
        }
        if (!remote_client_detail::is_valid_lite3_object(resp)) {
            return false;
        }
        const remote_client_detail::AlignedLite3View av(resp);
        const auto ok = av.view.try_get_bool(0, "ok"_hk);
        return ok.has_value() && *ok;
    }

    [[nodiscard]] std::optional<std::string> get_node_payload_raw(uint32_t cluster_id, uint64_t vid) {
        uint8_t req[sizeof(uint64_t)];
        rpc_detail::write_u64_le(req, vid);
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::GetNode,
                      std::string_view(reinterpret_cast<const char*>(req), sizeof(req)),
                      st, resp)) {
            return std::nullopt;
        }
        if (st != RpcStatus::Ok) {
            return std::nullopt;
        }
        return resp;
    }

    [[nodiscard]] std::optional<morphe::Buffer> get_node_payload(uint32_t cluster_id, uint64_t vid) {
        auto raw = get_node_payload_raw(cluster_id, vid);
        if (!raw) {
            return std::nullopt;
        }
        if (raw->empty()) {
            return morphe::Buffer{};
        }
        return morphe::Buffer(reinterpret_cast<const uint8_t*>(raw->data()), raw->size());
    }

    [[nodiscard]] bool put_node(uint32_t cluster_id, uint64_t vid, std::string_view payload) {
        std::string req;
        req.resize(sizeof(uint64_t) + payload.size());
        rpc_detail::write_u64_le(reinterpret_cast<uint8_t*>(req.data()), vid);
        if (!payload.empty()) {
            std::memcpy(req.data() + sizeof(uint64_t), payload.data(), payload.size());
        }
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        return rpc_call(cluster_id, RpcOpcode::PutNode, req, st, resp) && st == RpcStatus::Ok;
    }

    [[nodiscard]] bool del_node(uint32_t cluster_id, uint64_t vid) {
        uint8_t req[sizeof(uint64_t)];
        rpc_detail::write_u64_le(req, vid);
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        return rpc_call(cluster_id, RpcOpcode::DelNode,
                        std::string_view(reinterpret_cast<const char*>(req), sizeof(req)),
                        st, resp) &&
               st == RpcStatus::Ok;
    }

    [[nodiscard]] bool execute_batch(uint32_t cluster_id, const MutationBatch& batch) {
        const auto& buf = batch.get_buffer();
        const std::string_view payload =
            buf.size() == 0
                ? std::string_view{}
                : std::string_view(reinterpret_cast<const char*>(buf.data()), buf.size());
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        return rpc_call(cluster_id, RpcOpcode::ExecBatch, payload, st, resp) &&
               st == RpcStatus::Ok;
    }

    [[nodiscard]] std::vector<std::pair<uint64_t, float>> get_neighbors_weighted(
        uint32_t cluster_id,
        uint64_t src,
        std::string_view label,
        double min_weight = -999999.0) {
        using namespace morphe::literals;
        if (!std::isfinite(min_weight)) {
            return {};
        }
        morphe::Buffer req;
        req.init_object();
        req.set_i64(0, "s"_hk, static_cast<int64_t>(src));
        req.set_bytes(0, "l"_hk, rpc_detail::as_bytes(label));
        req.set_f64(0, "w"_hk, min_weight);

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::OutNeighbors,
                      std::string_view(reinterpret_cast<const char*>(req.data()), req.size()),
                      st, resp) ||
            st != RpcStatus::Ok) {
            return {};
        }
        return decode_weighted_neighbors(resp);
    }

    [[nodiscard]] std::vector<uint64_t> get_neighbors(
        uint32_t cluster_id,
        uint64_t src,
        std::string_view label,
        double min_weight = -999999.0) {
        auto weighted = get_neighbors_weighted(cluster_id, src, label, min_weight);
        std::vector<uint64_t> ids;
        ids.reserve(weighted.size());
        for (const auto& [dst, _] : weighted) {
            ids.push_back(dst);
        }
        return ids;
    }

    [[nodiscard]] std::vector<std::pair<uint64_t, float>> get_in_neighbors_weighted(
        uint32_t cluster_id,
        uint64_t dst,
        std::string_view label) {
        using namespace morphe::literals;
        morphe::Buffer req;
        req.init_object();
        req.set_i64(0, "d"_hk, static_cast<int64_t>(dst));
        req.set_bytes(0, "l"_hk, rpc_detail::as_bytes(label));

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::InNeighbors,
                      std::string_view(reinterpret_cast<const char*>(req.data()), req.size()),
                      st, resp) ||
            st != RpcStatus::Ok) {
            return {};
        }
        return decode_weighted_neighbors(resp);
    }

    [[nodiscard]] std::vector<uint64_t> get_in_neighbors(
        uint32_t cluster_id,
        uint64_t dst,
        std::string_view label) {
        auto weighted = get_in_neighbors_weighted(cluster_id, dst, label);
        std::vector<uint64_t> ids;
        ids.reserve(weighted.size());
        for (const auto& [src, _] : weighted) {
            ids.push_back(src);
        }
        return ids;
    }

    [[nodiscard]] std::optional<std::string> get_raw_key(uint32_t cluster_id, std::string_view key) {
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::GetRawKey, key, st, resp) || st != RpcStatus::Ok) {
            return std::nullopt;
        }
        return resp;
    }

    [[nodiscard]] std::vector<std::pair<std::string, std::string>> get_prefix_entries(
        uint32_t cluster_id,
        std::string_view prefix,
        size_t limit = 100000) {
        using namespace morphe::literals;
        morphe::Buffer req;
        req.init_object();
        req.set_bytes(0, "p"_hk, rpc_detail::as_bytes(prefix));
        req.set_i64(0, "l"_hk, rpc_detail::clamp_limit_i64(limit));

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::PrefixScan,
                      std::string_view(reinterpret_cast<const char*>(req.data()), req.size()),
                      st, resp) ||
            st != RpcStatus::Ok) {
            return {};
        }
        if (!remote_client_detail::is_valid_lite3_object(resp)) {
            return {};
        }
        const remote_client_detail::AlignedLite3View av(resp);
        const auto kv_arr = av.view.try_get_arr(0, "kv"_hk);
        if (!kv_arr) {
            return {};
        }
        const size_t max_objs = av.view.size() / morphe::config::node_size;
        const uint32_t count = av.view.arr_size(*kv_arr);
        if (count > max_objs) {
            return {};
        }
        std::vector<std::pair<std::string, std::string>> out;
        out.reserve(count);
        size_t total_bytes = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto obj = av.view.arr_try_get_obj(*kv_arr, i);
            if (!obj) return {};
            std::string_view k_sv;
            bool k_p = false;
            std::string_view v_sv;
            bool v_p = false;
            if (!rpc_detail::read_optional_binary_view(av.view, *obj, "k"_hk, k_sv, k_p) || !k_p ||
                !rpc_detail::read_optional_binary_view(av.view, *obj, "v"_hk, v_sv, v_p) || !v_p) {
                return {};
            }
            if (!rpc_detail::consume_byte_budget(total_bytes, av.view.size(), k_sv.size()) ||
                !rpc_detail::consume_byte_budget(total_bytes, av.view.size(), v_sv.size())) {
                return {};
            }
            out.emplace_back(
                k_sv.empty() ? std::string{} : std::string(k_sv.data(), k_sv.size()),
                v_sv.empty() ? std::string{} : std::string(v_sv.data(), v_sv.size()));
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> scan_property_index(
        uint32_t cluster_id,
        std::string_view scope,
        const PropertyQuery& q,
        size_t limit = 100000) {
        using namespace morphe::literals;
        morphe::Buffer req;
        serialize_prop_index_scan(scope, q, limit, req);

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::PropIndexScan,
                      std::string_view(reinterpret_cast<const char*>(req.data()), req.size()),
                      st, resp) ||
            st != RpcStatus::Ok) {
            return {};
        }
        if (!remote_client_detail::is_valid_lite3_object(resp)) {
            return {};
        }
        const remote_client_detail::AlignedLite3View av(resp);
        const auto e_arr = av.view.try_get_arr(0, "e"_hk);
        if (!e_arr) {
            return {};
        }
        const uint32_t count = av.view.arr_size(*e_arr);
        if (count > av.view.size() / 4) {
            return {};
        }
        std::vector<std::string> out;
        out.reserve(std::min<size_t>(count, 4096));
        size_t total_bytes = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto b = av.view.arr_try_get_bytes(*e_arr, i);
            if (!b) return {};
            if (!rpc_detail::consume_byte_budget(total_bytes, av.view.size(), b->size())) {
                return {};
            }
            if (b->empty()) {
                out.emplace_back();
            } else {
                out.emplace_back(reinterpret_cast<const char*>(b->data()), b->size());
            }
        }
        return out;
    }

    [[nodiscard]] int64_t atomic_incr(uint32_t cluster_id,
                                      std::string_view key,
                                      int64_t delta = 1) {
        if (key.empty()) {
            throw std::runtime_error("RemoteClient::atomic_incr: key must not be empty");
        }
        std::string req;
        req.resize(sizeof(int64_t) + key.size());
        rpc_detail::write_u64_le(reinterpret_cast<uint8_t*>(req.data()),
                                 static_cast<uint64_t>(delta));
        std::memcpy(req.data() + sizeof(int64_t), key.data(), key.size());

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::AtomicIncr, req, st, resp)) {
            throw std::runtime_error("RemoteClient::atomic_incr: RPC transport failure");
        }
        if (st != RpcStatus::Ok || resp.size() != sizeof(int64_t)) {
            throw std::runtime_error(
                "RemoteClient::atomic_incr: RPC failed with status " +
                std::to_string(static_cast<unsigned>(st)));
        }
        return static_cast<int64_t>(rpc_detail::read_u64_le(
            reinterpret_cast<const uint8_t*>(resp.data())));
    }

    [[nodiscard]] std::vector<GraphReadResult> execute_multi_read(
        uint32_t cluster_id,
        std::span<const GraphReadOp> ops) {
        morphe::Buffer req;
        serialize_multi_read_request(ops, req);

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::MultiRead,
                      std::string_view(reinterpret_cast<const char*>(req.data()), req.size()),
                      st, resp) ||
            st != RpcStatus::Ok) {
            return {};
        }
        if (!remote_client_detail::is_valid_lite3_object(resp)) {
            return {};
        }
        const remote_client_detail::AlignedLite3View av(resp);
        std::vector<GraphReadResult> results;
        if (!deserialize_multi_read_response(av.view, results)) {
            return {};
        }
        return results;
    }

    [[nodiscard]] morphe::Buffer resume_query_buffer(
        uint32_t cluster_id,
        const std::vector<uint64_t>& starting_nodes,
        morphe::BufferView plan) {
        if (starting_nodes.size() > std::numeric_limits<uint32_t>::max()) {
            return {};
        }
        const size_t starts_bytes = starting_nodes.size() * sizeof(uint64_t);
        if (sizeof(uint32_t) + starts_bytes + plan.size() >
            static_cast<size_t>(kRpcMaxPayloadBytes)) {
            return {};
        }
        std::string req;
        req.resize(sizeof(uint32_t) + starts_bytes + plan.size());
        remote_client_detail::write_u32_le(
            reinterpret_cast<uint8_t*>(req.data()),
            static_cast<uint32_t>(starting_nodes.size()));
        auto* raw_starts = reinterpret_cast<uint8_t*>(req.data() + sizeof(uint32_t));
        for (size_t i = 0; i < starting_nodes.size(); ++i) {
            rpc_detail::write_u64_le(raw_starts + i * sizeof(uint64_t), starting_nodes[i]);
        }
        if (plan.size() > 0 && plan.data() != nullptr) {
            std::memcpy(req.data() + sizeof(uint32_t) + starts_bytes, plan.data(), plan.size());
        }

        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::ResumeQuery, req, st, resp) ||
            st != RpcStatus::Ok || resp.empty()) {
            return {};
        }
        return morphe::Buffer(reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
    }

    [[nodiscard]] morphe::Buffer execute_dendron_query(
        uint32_t cluster_id,
        morphe::BufferView envelope,
        RpcStatus* out_status = nullptr) {
        const std::string_view payload =
            (envelope.size() > 0 && envelope.data() != nullptr)
                ? std::string_view(reinterpret_cast<const char*>(envelope.data()), envelope.size())
                : std::string_view{};
        RpcStatus st = RpcStatus::InternalError;
        std::string resp;
        if (!rpc_call(cluster_id, RpcOpcode::DendronQuery, payload, st, resp)) {
            if (out_status) *out_status = RpcStatus::InternalError;
            return {};
        }
        if (out_status) *out_status = st;
        if (st != RpcStatus::Ok || resp.empty()) {
            return {};
        }
        return morphe::Buffer(reinterpret_cast<const uint8_t*>(resp.data()), resp.size());
    }

private:
    struct SocketEntry {
        void* sock = nullptr;
        std::string endpoint;
        int timeout_ms = 0;
    };

    struct ContextHolder;

    struct ThreadSockets {
        uint64_t epoch = 0;
        std::shared_ptr<std::atomic<bool>> abandoned;
        std::weak_ptr<ContextHolder> ctx_weak;
        std::mutex mu;
        std::atomic<bool> closed{false};
        std::unordered_map<uint32_t, SocketEntry> sockets;

        ThreadSockets(uint64_t ep,
                      std::shared_ptr<std::atomic<bool>> ab,
                      std::weak_ptr<ContextHolder> cw)
            : epoch(ep), abandoned(std::move(ab)), ctx_weak(std::move(cw)) {}

        ~ThreadSockets() {
            close_all();
        }

        void close_all() noexcept {
            std::lock_guard<std::mutex> lk(mu);
            if (closed.load(std::memory_order_acquire)) return;
            if (abandoned && abandoned->load(std::memory_order_acquire)) {
                sockets.clear();
                closed.store(true, std::memory_order_release);
                return;
            }
            for (auto& [_, entry] : sockets) {
                if (entry.sock) {
                    const int linger = 0;
                    ::zmq_setsockopt(entry.sock, ZMQ_LINGER, &linger, sizeof(linger));
                    ::zmq_close(entry.sock);
                    entry.sock = nullptr;
                }
            }
            sockets.clear();
            closed.store(true, std::memory_order_release);
        }
    };

    struct ContextHolder {
        uint64_t epoch = 0;
        std::shared_ptr<std::atomic<bool>> abandoned;
        std::mutex mu;
        void* zmq_ctx = nullptr;
        bool shutting_down = false;
        std::vector<std::weak_ptr<ThreadSockets>> thread_sockets;

        explicit ContextHolder(uint64_t ep)
            : epoch(ep), abandoned(std::make_shared<std::atomic<bool>>(false)) {}

        ~ContextHolder() {
            shutdown();
        }

        void* ensure_zmq_ctx() {
            std::lock_guard<std::mutex> lk(mu);
            if (shutting_down || (abandoned && abandoned->load(std::memory_order_acquire))) {
                return nullptr;
            }
            if (!zmq_ctx) {
                zmq_ctx = ::zmq_ctx_new();
            }
            return zmq_ctx;
        }

        void register_thread_sockets(const std::shared_ptr<ThreadSockets>& ts) {
            std::lock_guard<std::mutex> lk(mu);
            if (shutting_down) return;
            thread_sockets.erase(
                std::remove_if(thread_sockets.begin(), thread_sockets.end(),
                               [](const std::weak_ptr<ThreadSockets>& w) { return w.expired(); }),
                thread_sockets.end());
            thread_sockets.push_back(ts);
        }

        void shutdown() noexcept {
            if (abandoned && abandoned->load(std::memory_order_acquire)) {
                // Forked child abandoned pre-fork context: NEVER call zmq_close/zmq_ctx_term!
                std::lock_guard<std::mutex> lk(mu);
                shutting_down = true;
                thread_sockets.clear();
                zmq_ctx = nullptr;
                return;
            }
            std::vector<std::weak_ptr<ThreadSockets>> registered;
            void* ctx_to_term = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (shutting_down) return;
                shutting_down = true;
                registered.swap(thread_sockets);
                ctx_to_term = zmq_ctx;
                zmq_ctx = nullptr;
            }
            for (auto& w : registered) {
                if (auto ts = w.lock()) {
                    ts->close_all();
                }
            }
            if (ctx_to_term) {
                ::zmq_ctx_term(ctx_to_term);
            }
        }
    };

    static uint64_t next_instance_id() noexcept {
        static std::atomic<uint64_t> s_id{1};
        return s_id.fetch_add(1, std::memory_order_relaxed);
    }

    static std::vector<std::pair<uint64_t, float>> decode_weighted_neighbors(std::string_view resp) {
        static constexpr size_t kRecSz = sizeof(uint64_t) + sizeof(float); // 12 bytes
        if (resp.empty() || (resp.size() % kRecSz) != 0) {
            return {};
        }
        const size_t count = resp.size() / kRecSz;
        std::vector<std::pair<uint64_t, float>> out;
        out.reserve(count);
        const auto* raw = reinterpret_cast<const uint8_t*>(resp.data());
        for (size_t i = 0; i < count; ++i) {
            const uint64_t id = rpc_detail::read_u64_le(raw + i * kRecSz);
            const float w = remote_client_detail::read_f32_le(raw + i * kRecSz + sizeof(uint64_t));
            out.emplace_back(id, w);
        }
        return out;
    }

    std::shared_ptr<ContextHolder> current_context() const {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        return ctx_;
    }

    std::optional<std::string> lookup_peer(uint32_t cluster_id) const {
        std::shared_lock<std::shared_mutex> lk(peers_mu_);
        auto it = peers_.find(cluster_id);
        if (it == peers_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    std::shared_ptr<ThreadSockets> get_thread_sockets(const std::shared_ptr<ContextHolder>& holder) {
        struct TlCache {
            std::unordered_map<uint64_t, std::shared_ptr<ThreadSockets>> by_client;
            ~TlCache() {
                for (auto& [_, ts] : by_client) {
                    if (ts) ts->close_all();
                }
            }
        };
        thread_local TlCache tl_cache;

        auto it = tl_cache.by_client.find(instance_id_);
        if (it != tl_cache.by_client.end() && it->second &&
            it->second->epoch == holder->epoch &&
            !it->second->closed.load(std::memory_order_acquire) &&
            !it->second->ctx_weak.expired()) {
            return it->second;
        }

        // Opportunistically prune expired entries from destroyed RemoteClient instances
        for (auto pit = tl_cache.by_client.begin(); pit != tl_cache.by_client.end();) {
            if (!pit->second || pit->second->ctx_weak.expired() ||
                pit->second->closed.load(std::memory_order_acquire)) {
                pit = tl_cache.by_client.erase(pit);
            } else {
                ++pit;
            }
        }

        auto ts = std::make_shared<ThreadSockets>(holder->epoch, holder->abandoned, holder);
        holder->register_thread_sockets(ts);
        tl_cache.by_client[instance_id_] = ts;
        return ts;
    }

    static void close_and_drop_socket(ThreadSockets& ts, uint32_t cluster_id) noexcept {
        auto it = ts.sockets.find(cluster_id);
        if (it == ts.sockets.end()) return;
        if (it->second.sock) {
            if (!ts.abandoned || !ts.abandoned->load(std::memory_order_acquire)) {
                const int linger = 0;
                ::zmq_setsockopt(it->second.sock, ZMQ_LINGER, &linger, sizeof(linger));
                ::zmq_close(it->second.sock);
            }
            it->second.sock = nullptr;
        }
        ts.sockets.erase(it);
    }

    static void* ensure_dealer_socket(const std::shared_ptr<ContextHolder>& holder,
                                      ThreadSockets& ts,
                                      uint32_t cluster_id,
                                      const std::string& endpoint,
                                      int timeout_ms) {
        auto it = ts.sockets.find(cluster_id);
        if (it != ts.sockets.end() && it->second.sock) {
            if (it->second.endpoint == endpoint) {
                if (it->second.timeout_ms != timeout_ms) {
                    ::zmq_setsockopt(it->second.sock, ZMQ_RCVTIMEO, &timeout_ms, sizeof(timeout_ms));
                    ::zmq_setsockopt(it->second.sock, ZMQ_SNDTIMEO, &timeout_ms, sizeof(timeout_ms));
                    it->second.timeout_ms = timeout_ms;
                }
                return it->second.sock;
            }
            close_and_drop_socket(ts, cluster_id);
        }

        void* zctx = holder->ensure_zmq_ctx();
        if (!zctx) {
            return nullptr;
        }
        void* sock = ::zmq_socket(zctx, ZMQ_DEALER);
        if (!sock) {
            return nullptr;
        }
        const int linger = 0;
        const int hwm = 10000;
        const int64_t max_msg = static_cast<int64_t>(kRpcHeaderSize) +
                                static_cast<int64_t>(kRpcMaxPayloadBytes);
        ::zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof(linger));
        ::zmq_setsockopt(sock, ZMQ_RCVHWM, &hwm, sizeof(hwm));
        ::zmq_setsockopt(sock, ZMQ_SNDHWM, &hwm, sizeof(hwm));
        ::zmq_setsockopt(sock, ZMQ_RCVTIMEO, &timeout_ms, sizeof(timeout_ms));
        ::zmq_setsockopt(sock, ZMQ_SNDTIMEO, &timeout_ms, sizeof(timeout_ms));
        ::zmq_setsockopt(sock, ZMQ_MAXMSGSIZE, &max_msg, sizeof(max_msg));

        if (::zmq_connect(sock, endpoint.c_str()) != 0) {
            ::zmq_close(sock);
            return nullptr;
        }
        ts.sockets[cluster_id] = SocketEntry{sock, endpoint, timeout_ms};
        return sock;
    }

    bool rpc_call(uint32_t cluster_id,
                  RpcOpcode opcode,
                  std::string_view payload,
                  RpcStatus& out_status,
                  std::string& out_payload) {
        out_status = RpcStatus::InternalError;
        out_payload.clear();

        auto endpoint_opt = lookup_peer(cluster_id);
        if (!endpoint_opt || endpoint_opt->empty()) {
            return false;
        }
        auto holder = current_context();
        if (!holder) {
            return false;
        }

        const uint64_t req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        RpcHeader hdr{};
        hdr.opcode = opcode;
        hdr.flags = 0;
        hdr.cluster_id = cluster_id;
        hdr.payload_len = static_cast<uint32_t>(payload.size());
        hdr.request_id = req_id;
        const std::string req_frame = encode_rpc_frame(hdr, payload);
        if (req_frame.empty()) {
            return false;
        }

        const int timeout_ms = timeout_ms_.load(std::memory_order_acquire);
        auto ts = get_thread_sockets(holder);
        std::lock_guard<std::mutex> sock_lk(ts->mu);
        if (ts->closed.load(std::memory_order_acquire)) {
            return false;
        }

        void* sock = ensure_dealer_socket(holder, *ts, cluster_id, *endpoint_opt, timeout_ms);
        if (!sock) {
            return false;
        }

        // Send 1-part frame from DEALER (ROUTER receives [identity, frame])
        int send_rc = -1;
        do {
            send_rc = ::zmq_send(sock, req_frame.data(), req_frame.size(), 0);
        } while (send_rc < 0 && errno == EINTR);
        if (send_rc < 0) {
            close_and_drop_socket(*ts, cluster_id);
            return false;
        }

        // Receive 1-part reply frame
        zmq_msg_t msg;
        ::zmq_msg_init(&msg);
        int recv_rc = -1;
        do {
            recv_rc = ::zmq_msg_recv(&msg, sock, 0);
        } while (recv_rc < 0 && errno == EINTR);
        if (recv_rc < 0) {
            ::zmq_msg_close(&msg);
            close_and_drop_socket(*ts, cluster_id);
            return false;
        }

        int more = 0;
        size_t more_sz = sizeof(more);
        (void)::zmq_getsockopt(sock, ZMQ_RCVMORE, &more, &more_sz);

        const std::string_view reply_sv(
            static_cast<const char*>(::zmq_msg_data(&msg)),
            ::zmq_msg_size(&msg));

        if (more != 0) {
            // Unexpected extra frames -> drain and reset socket
            ::zmq_msg_close(&msg);
            close_and_drop_socket(*ts, cluster_id);
            return false;
        }

        RpcStatus dec_status = RpcStatus::InternalError;
        uint64_t dec_req_id = 0;
        std::string_view dec_payload;
        const bool decoded = decode_rpc_response(reply_sv, dec_status, dec_req_id, dec_payload);
        if (!decoded || dec_req_id != req_id) {
            ::zmq_msg_close(&msg);
            close_and_drop_socket(*ts, cluster_id);
            return false;
        }

        out_status = dec_status;
        if (!dec_payload.empty()) {
            out_payload.assign(dec_payload.data(), dec_payload.size());
        }
        ::zmq_msg_close(&msg);
        return true;
    }

    uint64_t instance_id_{0};
    mutable std::shared_mutex peers_mu_;
    std::unordered_map<uint32_t, std::string> peers_;

    std::atomic<int> timeout_ms_{30000};
    std::atomic<uint64_t> next_req_id_{1};
    std::atomic<uint64_t> fork_epoch_{1};

    mutable std::mutex ctx_mu_;
    std::shared_ptr<ContextHolder> ctx_;
};

} // namespace morphekvg

#pragma once

#include "morphekvg/morphekvg.hpp"

#include <zmq.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace morphekvg {

enum class GraphCdcOp : uint8_t {
    NODE_PUT = 1,
    NODE_DEL = 2,
    EDGE_PUT = 3,
    EDGE_DEL = 4,
    KV_PUT   = 5,
    KV_DEL   = 6,
};

struct GraphCdcEvent {
    GraphCdcOp op{GraphCdcOp::NODE_PUT};
    uint64_t seq{0};
    HLCTimestamp hlc{};
    uint64_t node_id{0};
    uint64_t src_id{0};
    uint64_t dst_id{0};
    double weight{0.0};
    std::string label;
    std::string key;
    std::string payload;
};

/**
 * @brief Non-blocking ZeroMQ PUB/XPUB Change-Data-Capture (CDC) event bus for MorpheKVG.
 *
 * Wire-compatible with `morphe_cdc_relay` and Prisma Studio:
 *   Frame 0 (topic): `graph.{node|edge|kv}.{put|del}...` formatted by `morphekvg_cdc.telos`
 *   Frame 1 (body):  binary Morphe Object (`v=1`, `seq`, `op`, `topic`, `hlc_*`, op fields)
 */
class CdcBus {
public:
    using LocalListener = std::function<void(std::string_view topic, const GraphCdcEvent& ev)>;

    explicit CdcBus(size_t max_queue_size = 65536, int sndhwm = 10000)
        : max_queue_size_(max_queue_size), sndhwm_(sndhwm) {}

    ~CdcBus() { stop(); }

    CdcBus(const CdcBus&) = delete;
    CdcBus& operator=(const CdcBus&) = delete;

    [[nodiscard]] static std::string format_hex_id(uint64_t id) {
        char buf[16];
        telos_abi::morphekvg_key_format_hex64(id, as_mut_slice(buf, 16), 0);
        return std::string(buf, 16);
    }

    [[nodiscard]] static std::string format_topic(const GraphCdcEvent& ev) {
        char stack_buf[512];
        int64_t n = -1;
        switch (ev.op) {
            case GraphCdcOp::NODE_PUT:
                n = telos_abi::morphekvg_cdc_format_node_topic(false, ev.node_id, as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
            case GraphCdcOp::NODE_DEL:
                n = telos_abi::morphekvg_cdc_format_node_topic(true, ev.node_id, as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
            case GraphCdcOp::EDGE_PUT:
                n = telos_abi::morphekvg_cdc_format_edge_topic(false, as_slice(ev.label), ev.src_id, as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
            case GraphCdcOp::EDGE_DEL:
                n = telos_abi::morphekvg_cdc_format_edge_topic(true, as_slice(ev.label), ev.src_id, as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
            case GraphCdcOp::KV_PUT:
                n = telos_abi::morphekvg_cdc_format_kv_topic(false, as_slice(ev.key), as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
            case GraphCdcOp::KV_DEL:
                n = telos_abi::morphekvg_cdc_format_kv_topic(true, as_slice(ev.key), as_mut_slice(stack_buf, sizeof(stack_buf)));
                break;
        }
        if (n > 0) return std::string(stack_buf, static_cast<size_t>(n));
        // Fallback for very long keys (>500 bytes)
        switch (ev.op) {
            case GraphCdcOp::EDGE_PUT: return "graph.edge.put." + ev.label + "." + format_hex_id(ev.src_id);
            case GraphCdcOp::EDGE_DEL: return "graph.edge.del." + ev.label + "." + format_hex_id(ev.src_id);
            case GraphCdcOp::KV_PUT:   return "graph.kv.put." + ev.key;
            case GraphCdcOp::KV_DEL:   return "graph.kv.del." + ev.key;
            default:                   return "graph.unknown";
        }
    }

    static constexpr std::string_view op_name(GraphCdcOp op) noexcept {
        switch (op) {
            case GraphCdcOp::NODE_PUT: return "node_put";
            case GraphCdcOp::NODE_DEL: return "node_del";
            case GraphCdcOp::EDGE_PUT: return "edge_put";
            case GraphCdcOp::EDGE_DEL: return "edge_del";
            case GraphCdcOp::KV_PUT:   return "kv_put";
            case GraphCdcOp::KV_DEL:   return "kv_del";
        }
        return "node_put";
    }

    static void encode_envelope(const GraphCdcEvent& ev, std::string_view topic, morphe::Buffer& out) {
        using namespace morphe::literals;
        out.init_object();
        out.set_i64(0, "v"_hk, 1);
        out.set_i64(0, "seq"_hk, static_cast<int64_t>(ev.seq));
        out.set_str(0, "op"_hk, op_name(ev.op));
        out.set_str(0, "topic"_hk, topic);
        out.set_i64(0, "hlc_wall"_hk, static_cast<int64_t>(ev.hlc.wall_time));
        out.set_i64(0, "hlc_logical"_hk, static_cast<int64_t>(ev.hlc.logical));
        out.set_i64(0, "hlc_node"_hk, static_cast<int64_t>(ev.hlc.node_id));

        char hex[16];
        switch (ev.op) {
            case GraphCdcOp::NODE_PUT:
            case GraphCdcOp::NODE_DEL:
                out.set_i64(0, "node_id"_hk, static_cast<int64_t>(ev.node_id));
                telos_abi::morphekvg_key_format_hex64(ev.node_id, as_mut_slice(hex, 16), 0);
                out.set_str(0, "node_hex"_hk, std::string_view(hex, 16));
                if (!ev.key.empty()) out.set_str(0, "key"_hk, ev.key);
                if (ev.op == GraphCdcOp::NODE_PUT && !ev.payload.empty()) {
                    out.set_bytes(0, "payload"_hk,
                                  std::span<const std::byte>(reinterpret_cast<const std::byte*>(ev.payload.data()),
                                                             ev.payload.size()));
                }
                break;
            case GraphCdcOp::EDGE_PUT:
            case GraphCdcOp::EDGE_DEL:
                out.set_i64(0, "src_id"_hk, static_cast<int64_t>(ev.src_id));
                telos_abi::morphekvg_key_format_hex64(ev.src_id, as_mut_slice(hex, 16), 0);
                out.set_str(0, "src_hex"_hk, std::string_view(hex, 16));
                out.set_i64(0, "dst_id"_hk, static_cast<int64_t>(ev.dst_id));
                telos_abi::morphekvg_key_format_hex64(ev.dst_id, as_mut_slice(hex, 16), 0);
                out.set_str(0, "dst_hex"_hk, std::string_view(hex, 16));
                out.set_str(0, "label"_hk, ev.label);
                out.set_f64(0, "weight"_hk, ev.weight);
                if (ev.op == GraphCdcOp::EDGE_PUT && !ev.payload.empty()) {
                    out.set_bytes(0, "payload"_hk,
                                  std::span<const std::byte>(reinterpret_cast<const std::byte*>(ev.payload.data()),
                                                             ev.payload.size()));
                }
                break;
            case GraphCdcOp::KV_PUT:
            case GraphCdcOp::KV_DEL:
                out.set_str(0, "key"_hk, ev.key);
                if (ev.op == GraphCdcOp::KV_PUT && !ev.payload.empty()) {
                    out.set_bytes(0, "payload"_hk,
                                  std::span<const std::byte>(reinterpret_cast<const std::byte*>(ev.payload.data()),
                                                             ev.payload.size()));
                }
                break;
        }
    }

    bool start(const std::string& endpoint) {
        if (running_.load(std::memory_order_acquire)) return true;
        stop_requested_.store(false, std::memory_order_release);

        std::promise<std::pair<bool, std::string>> bound_promise;
        auto bound_future = bound_promise.get_future();

        pub_thread_ = std::thread([this, endpoint, p = std::move(bound_promise)]() mutable {
            publisher_loop(endpoint, [&p](bool ok, std::string resolved) {
                p.set_value({ok, std::move(resolved)});
            });
        });

        auto [ok, resolved] = bound_future.get();
        if (!ok) {
            if (pub_thread_.joinable()) pub_thread_.join();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(endpoint_mu_);
            bound_endpoint_ = std::move(resolved);
        }
        return true;
    }

    void stop() {
        if (!pub_thread_.joinable()) {
            running_.store(false, std::memory_order_release);
            return;
        }
        stop_requested_.store(true, std::memory_order_release);
        q_cv_.notify_all();
        pub_thread_.join();
        running_.store(false, std::memory_order_release);
    }

    void publish(GraphCdcEvent ev) {
        if (!running_.load(std::memory_order_relaxed)) return;
        const size_t cur = approx_queued_.load(std::memory_order_relaxed);
        if (telos_abi::morphekvg_cdc_should_drop(cur, max_queue_size_)) [[unlikely]] {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        ev.seq = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            queue_.push_back(std::move(ev));
            approx_queued_.store(queue_.size(), std::memory_order_relaxed);
        }
        q_cv_.notify_one();
    }

    void add_local_listener(LocalListener listener) {
        std::lock_guard<std::mutex> lk(listeners_mu_);
        listeners_.push_back(std::move(listener));
    }

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] std::string bound_endpoint() const {
        std::lock_guard<std::mutex> lk(endpoint_mu_);
        return bound_endpoint_;
    }
    [[nodiscard]] uint64_t published_count() const noexcept { return published_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t last_seq() const noexcept { return seq_.load(std::memory_order_relaxed); }

private:
    void emit_one(void* zmq_pub, const GraphCdcEvent& ev, morphe::Buffer& scratch) {
        if (ev.seq == 0) return;
        const std::string topic = format_topic(ev);
        {
            std::lock_guard<std::mutex> lk(listeners_mu_);
            for (const auto& fn : listeners_) {
                if (fn) fn(topic, ev);
            }
        }
        encode_envelope(ev, topic, scratch);

        const int r1 = ::zmq_send(zmq_pub, topic.data(), topic.size(), ZMQ_SNDMORE | ZMQ_DONTWAIT);
        if (r1 >= 0) {
            const int r2 = ::zmq_send(zmq_pub, scratch.data(), scratch.size(), ZMQ_DONTWAIT);
            if (r2 >= 0) {
                published_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        dropped_.fetch_add(1, std::memory_order_relaxed);
    }

    void publisher_loop(const std::string& endpoint,
                        std::function<void(bool, std::string)> on_bound) {
        void* ctx = ::zmq_ctx_new();
        if (!ctx) {
            on_bound(false, {});
            return;
        }
        const int64_t pfx_len = telos_abi::morphekvg_cdc_connect_prefix_len(as_slice(endpoint));
        const bool connect_mode = pfx_len > 0;
        const std::string target_ep = endpoint.substr(static_cast<size_t>(pfx_len));

        void* pub = ::zmq_socket(ctx, connect_mode ? ZMQ_XPUB : ZMQ_PUB);
        if (!pub) {
            ::zmq_ctx_term(ctx);
            on_bound(false, {});
            return;
        }

        const int hwm = sndhwm_;
        const int linger = connect_mode ? 250 : 0;
        ::zmq_setsockopt(pub, ZMQ_SNDHWM, &hwm, sizeof(hwm));
        ::zmq_setsockopt(pub, ZMQ_LINGER, &linger, sizeof(linger));

        if (connect_mode) {
            if (::zmq_connect(pub, target_ep.c_str()) != 0) {
                ::zmq_close(pub);
                ::zmq_ctx_term(ctx);
                on_bound(false, {});
                return;
            }
            zmq_pollitem_t item{pub, 0, ZMQ_POLLIN, 0};
            if (::zmq_poll(&item, 1, 200) > 0 && (item.revents & ZMQ_POLLIN)) {
                char sub_buf[256];
                (void)::zmq_recv(pub, sub_buf, sizeof(sub_buf), ZMQ_DONTWAIT);
            }
            running_.store(true, std::memory_order_release);
            on_bound(true, target_ep);
        } else {
            if (::zmq_bind(pub, target_ep.c_str()) != 0) {
                ::zmq_close(pub);
                ::zmq_ctx_term(ctx);
                on_bound(false, {});
                return;
            }
            char resolved_buf[256]{};
            size_t resolved_len = sizeof(resolved_buf);
            std::string resolved = target_ep;
            if (::zmq_getsockopt(pub, ZMQ_LAST_ENDPOINT, resolved_buf, &resolved_len) == 0 && resolved_len > 1) {
                resolved.assign(resolved_buf, resolved_len - 1);
            }
            running_.store(true, std::memory_order_release);
            on_bound(true, std::move(resolved));
        }

        morphe::Buffer scratch(4096);
        std::deque<GraphCdcEvent> local_batch;

        for (;;) {
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                    return stop_requested_.load(std::memory_order_acquire) || !queue_.empty();
                });
                local_batch.swap(queue_);
                approx_queued_.store(0, std::memory_order_relaxed);
            }
            while (!local_batch.empty()) {
                emit_one(pub, local_batch.front(), scratch);
                local_batch.pop_front();
            }
            if (stop_requested_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (queue_.empty()) break;
            }
        }

        ::zmq_close(pub);
        ::zmq_ctx_term(ctx);
    }

    size_t max_queue_size_;
    int sndhwm_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> seq_{0};
    std::atomic<uint64_t> published_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<size_t> approx_queued_{0};

    mutable std::mutex endpoint_mu_;
    std::string bound_endpoint_;

    mutable std::mutex listeners_mu_;
    std::vector<LocalListener> listeners_;

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<GraphCdcEvent> queue_;
    std::thread pub_thread_;
};

} // namespace morphekvg

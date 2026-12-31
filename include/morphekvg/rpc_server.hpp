#pragma once

#include "morphekvg/engine.hpp"
#include "morphekvg/mutation_batch.hpp"
#include "morphekvg/property_index.hpp"
#include "morphekvg/query.hpp"
#include "morphekvg/rpc_protocol.hpp"
#include "morphekvg/thread_pool.hpp"

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
#include "morphekvg/dendron_query.hpp"
#endif

#include <zmq.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace morphekvg {

struct RpcServerConfig {
    std::string bind_endpoint = "tcp://127.0.0.1:5555";
    uint32_t cluster_id = 1;
    size_t worker_threads = 4;
    int poll_timeout_ms = 25;
    size_t max_in_flight_requests = 1024;
    size_t max_in_flight_bytes = 256u * 1024u * 1024u;
};

namespace rpc_server_detail {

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

inline void write_f32_le(uint8_t* dst, float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u32_le(dst, bits);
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

inline bool validate_mutation_batch(const morphe::Buffer& buf) noexcept {
    using namespace morphe::literals;
    if (buf.size() < morphe::config::node_size) {
        return false;
    }
    const morphe::BufferView bv = buf.view();
    const auto arr_ofs = bv.try_get_arr(0, "m"_hk);
    if (!arr_ofs) {
        return false;
    }
    const size_t max_objs = buf.size() / morphe::config::node_size;
    const uint32_t count = bv.arr_size(*arr_ofs);
    if (count > max_objs) {
        return false;
    }
    size_t decoded_bytes = 0;
    auto check_opt_str_budget = [&](size_t ofs, const morphe::HashedKey& hk) noexcept -> bool {
        const morphe::Type ty = bv.get_type_noexcept(ofs, hk);
        if (ty == morphe::Type::Invalid) return true;
        if (ty != morphe::Type::String) return false;
        const auto sv = bv.try_get_str(ofs, hk);
        if (!sv) return false;
        return rpc_detail::consume_byte_budget(decoded_bytes, buf.size(), sv->size());
    };
    for (uint32_t i = 0; i < count; ++i) {
        const auto item_ofs = bv.arr_try_get_obj(*arr_ofs, i);
        if (!item_ofs) {
            return false;
        }
        const auto op_v = bv.try_get_i64(*item_ofs, "op"_hk);
        if (!op_v || *op_v < 0 ||
            *op_v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
            !telos_abi::morphekvg_batch_is_valid_op(static_cast<uint32_t>(*op_v))) {
            return false;
        }
        if (!check_opt_str_budget(*item_ofs, "k"_hk) ||
            !check_opt_str_budget(*item_ofs, "v"_hk) ||
            !check_opt_str_budget(*item_ofs, "l"_hk) ||
            !check_opt_str_budget(*item_ofs, "lbl"_hk)) {
            return false;
        }
        const auto op = static_cast<MutationOp>(*op_v);
        if (op == MutationOp::AddEdge || op == MutationOp::DelEdge) {
            const morphe::Type w_ty = bv.get_type_noexcept(*item_ofs, "w"_hk);
            if (w_ty != morphe::Type::Invalid) {
                if (w_ty != morphe::Type::Float64) {
                    return false;
                }
                const auto w = bv.try_get_f64(*item_ofs, "w"_hk);
                if (!w || !std::isfinite(*w)) {
                    return false;
                }
            }
        }
    }
    return true;
}

inline std::string pack_weighted_neighbors(const std::vector<std::pair<uint64_t, float>>& nbrs) {
    static constexpr size_t kRecordSize = sizeof(uint64_t) + sizeof(float); // 12 bytes
    if (nbrs.size() > static_cast<size_t>(kRpcMaxPayloadBytes) / kRecordSize) {
        return {};
    }
    std::string out(nbrs.size() * kRecordSize, '\0');
    auto* raw = reinterpret_cast<uint8_t*>(out.data());
    for (size_t i = 0; i < nbrs.size(); ++i) {
        rpc_detail::write_u64_le(raw + i * kRecordSize, nbrs[i].first);
        write_f32_le(raw + i * kRecordSize + sizeof(uint64_t), nbrs[i].second);
    }
    return out;
}

inline void set_nonblocking_cloexec(int fd) noexcept {
    if (fd < 0) return;
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
    const int fd_flags = ::fcntl(fd, F_GETFD, 0);
    if (fd_flags >= 0) {
        (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
    }
}

} // namespace rpc_server_detail

/**
 * @brief Multi-threaded ZeroMQ ROUTER RPC server for MorpheKVG.
 *
 * Strict ZMQ thread-safety invariant: ONLY the dedicated I/O loop thread touches the
 * ZMQ_ROUTER socket. Worker threads execute decoded requests concurrently and push
 * completed replies onto a mutex-guarded queue, waking zmq_poll immediately via a
 * non-blocking POSIX wakeup pipe for sub-millisecond latency.
 */
class MorphekvgRpcServer {
public:
    explicit MorphekvgRpcServer(Engine& engine, RpcServerConfig cfg = {})
        : engine_(engine), cfg_(std::move(cfg)) {
        if (cfg_.worker_threads == 0) {
            cfg_.worker_threads = 1;
        }
        if (cfg_.poll_timeout_ms <= 0) {
            cfg_.poll_timeout_ms = 25;
        }
        if (cfg_.max_in_flight_requests == 0) {
            cfg_.max_in_flight_requests = 1024;
        }
        if (cfg_.max_in_flight_bytes == 0) {
            cfg_.max_in_flight_bytes = 256u * 1024u * 1024u;
        }
    }

    ~MorphekvgRpcServer() { stop(); }

    MorphekvgRpcServer(const MorphekvgRpcServer&) = delete;
    MorphekvgRpcServer& operator=(const MorphekvgRpcServer&) = delete;

    bool start() {
        std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
        if (running_.load(std::memory_order_acquire)) {
            return true;
        }

        if (::pipe(wake_pipe_) != 0) {
            wake_pipe_[0] = -1;
            wake_pipe_[1] = -1;
            return false;
        }
        rpc_server_detail::set_nonblocking_cloexec(wake_pipe_[0]);
        rpc_server_detail::set_nonblocking_cloexec(wake_pipe_[1]);

        stop_requested_.store(false, std::memory_order_release);
        wake_pending_.store(false, std::memory_order_release);
        in_flight_requests_.store(0, std::memory_order_release);
        in_flight_bytes_.store(0, std::memory_order_release);

        auto cleanup_failed_start = [&]() noexcept {
            stop_requested_.store(true, std::memory_order_release);
            wake_io_thread();
            if (io_thread_.joinable()) {
                io_thread_.join();
            }
            workers_.reset();
            close_wake_pipe();
        };

        try {
            workers_ = std::make_unique<ThreadPool>(cfg_.worker_threads);

            std::promise<std::pair<bool, std::string>> ready_promise;
            auto ready_future = ready_promise.get_future();

            io_thread_ = std::thread([this, p = std::move(ready_promise)]() mutable {
                io_loop(p);
            });

            auto [ok, resolved] = ready_future.get();
            if (!ok) {
                cleanup_failed_start();
                return false;
            }

            {
                std::lock_guard<std::mutex> ep_lk(endpoint_mu_);
                bound_endpoint_ = std::move(resolved);
            }
            running_.store(true, std::memory_order_release);
            return true;
        } catch (...) {
            cleanup_failed_start();
            return false;
        }
    }

    void stop() {
        std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
        if (!io_thread_.joinable() && !workers_) {
            running_.store(false, std::memory_order_release);
            close_wake_pipe();
            return;
        }
        stop_requested_.store(true, std::memory_order_release);
        wake_io_thread();

        if (io_thread_.joinable()) {
            io_thread_.join();
        }
        // Drain/join all workers before closing wake_pipe_ or releasing state
        workers_.reset();
        close_wake_pipe();
        {
            std::lock_guard<std::mutex> lk(reply_mu_);
            reply_queue_.clear();
        }
        running_.store(false, std::memory_order_release);
    }

    [[nodiscard]] bool is_running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::string bound_endpoint() const {
        std::lock_guard<std::mutex> lk(endpoint_mu_);
        return bound_endpoint_;
    }

    [[nodiscard]] Engine& engine() noexcept { return engine_; }

#ifdef MORPHEKVG_HAS_DENDRON_QUERY
    [[nodiscard]] DendronQueryExecutor& dendron_executor() noexcept {
        return dendron_executor_;
    }
#endif

private:
    struct PendingReply {
        std::string identity;
        bool has_empty_delimiter = false;
        std::string frame;
    };

    void wake_io_thread() noexcept {
        const int fd = wake_pipe_[1];
        if (fd < 0) return;
        const uint8_t b = 1;
        for (;;) {
            const ssize_t rc = ::write(fd, &b, 1);
            if (rc >= 0 || errno != EINTR) {
                break;
            }
        }
    }

    void drain_wake_pipe() noexcept {
        const int fd = wake_pipe_[0];
        if (fd < 0) return;
        uint8_t buf[64];
        for (;;) {
            const ssize_t rc = ::read(fd, buf, sizeof(buf));
            if (rc > 0) continue;
            if (rc < 0 && errno == EINTR) continue;
            break;
        }
    }

    void close_wake_pipe() noexcept {
        if (wake_pipe_[0] >= 0) {
            ::close(wake_pipe_[0]);
            wake_pipe_[0] = -1;
        }
        if (wake_pipe_[1] >= 0) {
            ::close(wake_pipe_[1]);
            wake_pipe_[1] = -1;
        }
    }

    void enqueue_reply(PendingReply reply) {
        if (stop_requested_.load(std::memory_order_acquire)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(reply_mu_);
            reply_queue_.push_back(std::move(reply));
        }
        if (!wake_pending_.exchange(true, std::memory_order_acq_rel)) {
            wake_io_thread();
        }
    }

    [[nodiscard]] bool at_capacity() const noexcept {
        return in_flight_requests_.load(std::memory_order_acquire) >= cfg_.max_in_flight_requests ||
               in_flight_bytes_.load(std::memory_order_acquire) >= cfg_.max_in_flight_bytes;
    }

    static int zmq_send_retry_eintr(void* sock, const void* data, size_t len, int flags) noexcept {
        for (;;) {
            const int rc = ::zmq_send(sock, data, len, flags);
            if (rc < 0 && errno == EINTR) {
                continue;
            }
            return rc;
        }
    }

    static void send_reply(void* router, const PendingReply& reply) noexcept {
        if (reply.identity.empty() || reply.frame.empty()) {
            return;
        }
        const int rc1 = zmq_send_retry_eintr(
            router, reply.identity.data(), reply.identity.size(), ZMQ_SNDMORE | ZMQ_DONTWAIT);
        if (rc1 < 0) {
            return;
        }
        // Frame 0 was accepted with ZMQ_SNDMORE; complete remaining frames without abandoning on EINTR.
        if (reply.has_empty_delimiter) {
            const int rc_del = zmq_send_retry_eintr(router, "", 0, ZMQ_SNDMORE);
            if (rc_del < 0) {
                return;
            }
        }
        (void)zmq_send_retry_eintr(router, reply.frame.data(), reply.frame.size(), 0);
    }

    void flush_replies(void* router, std::deque<PendingReply>& local_replies) {
        wake_pending_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(reply_mu_);
            if (!reply_queue_.empty()) {
                local_replies.swap(reply_queue_);
            }
        }
        while (!local_replies.empty()) {
            send_reply(router, local_replies.front());
            local_replies.pop_front();
        }
    }

    bool recv_and_dispatch_one(void* router) {
        std::vector<std::string> frames;
        frames.reserve(3);
        int more = 0;
        size_t more_sz = sizeof(more);
        bool first = true;
        size_t frame_count = 0;

        do {
            zmq_msg_t msg;
            ::zmq_msg_init(&msg);
            int rc = -1;
            do {
                rc = ::zmq_msg_recv(&msg, router, first ? ZMQ_DONTWAIT : 0);
            } while (rc < 0 && errno == EINTR);
            if (rc < 0) {
                ::zmq_msg_close(&msg);
                return false;
            }
            ++frame_count;
            const bool should_capture =
                (frames.size() < 2) || (frames.size() == 2 && frames[1].empty());
            if (should_capture) {
                const size_t sz = ::zmq_msg_size(&msg);
                if (sz > 0) {
                    frames.emplace_back(static_cast<const char*>(::zmq_msg_data(&msg)), sz);
                } else {
                    frames.emplace_back();
                }
            }
            more = 0;
            more_sz = sizeof(more);
            (void)::zmq_getsockopt(router, ZMQ_RCVMORE, &more, &more_sz);
            ::zmq_msg_close(&msg);
            first = false;
        } while (more != 0);

        if (frames.empty() || frames[0].empty()) {
            return true;
        }

        std::string identity = std::move(frames[0]);
        bool has_empty_delimiter = false;
        std::string raw_frame;

        if (frame_count == 2) {
            raw_frame = std::move(frames[1]);
        } else if (frame_count == 3 && frames[1].empty()) {
            has_empty_delimiter = true;
            raw_frame = std::move(frames[2]);
        } else {
            std::string err = encode_rpc_response(
                RpcOpcode::Health, RpcStatus::InvalidFrame, cfg_.cluster_id, 0, "");
            send_reply(router, PendingReply{std::move(identity), has_empty_delimiter, std::move(err)});
            return true;
        }

        RpcHeader hdr{};
        std::string_view body_sv;
        if (!decode_rpc_frame(raw_frame, hdr, body_sv)) {
            std::string err = encode_rpc_response(
                RpcOpcode::Health, RpcStatus::InvalidFrame, cfg_.cluster_id, 0, "");
            send_reply(router, PendingReply{std::move(identity), has_empty_delimiter, std::move(err)});
            return true;
        }

        const size_t req_bytes = raw_frame.size() + identity.size();
        in_flight_requests_.fetch_add(1, std::memory_order_acq_rel);
        in_flight_bytes_.fetch_add(req_bytes, std::memory_order_acq_rel);

        try {
            workers_->enqueue([this,
                               id = std::move(identity),
                               delim = has_empty_delimiter,
                               hdr,
                               req_bytes,
                               frame_buf = std::move(raw_frame)]() mutable {
                struct InFlightGuard {
                    MorphekvgRpcServer* self;
                    size_t bytes;
                    ~InFlightGuard() {
                        const size_t prev_reqs =
                            self->in_flight_requests_.fetch_sub(1, std::memory_order_acq_rel);
                        const size_t prev_bytes =
                            self->in_flight_bytes_.fetch_sub(bytes, std::memory_order_acq_rel);
                        const bool was_full =
                            (prev_reqs >= self->cfg_.max_in_flight_requests) ||
                            (prev_bytes >= self->cfg_.max_in_flight_bytes);
                        if (was_full && !self->at_capacity()) {
                            if (!self->wake_pending_.exchange(true, std::memory_order_acq_rel)) {
                                self->wake_io_thread();
                            }
                        }
                    }
                } guard{this, req_bytes};

                if (stop_requested_.load(std::memory_order_acquire)) {
                    return;
                }
                const std::string_view body(frame_buf.data() + kRpcHeaderSize, hdr.payload_len);
                std::string reply_frame = dispatch_request(hdr, body);
                enqueue_reply(PendingReply{std::move(id), delim, std::move(reply_frame)});
            });
        } catch (...) {
            in_flight_requests_.fetch_sub(1, std::memory_order_acq_rel);
            in_flight_bytes_.fetch_sub(req_bytes, std::memory_order_acq_rel);
        }
        return true;
    }

    void io_loop(std::promise<std::pair<bool, std::string>>& ready_promise) {
        void* ctx = ::zmq_ctx_new();
        if (!ctx) {
            ready_promise.set_value({false, {}});
            return;
        }

        void* router = ::zmq_socket(ctx, ZMQ_ROUTER);
        if (!router) {
            ::zmq_ctx_term(ctx);
            ready_promise.set_value({false, {}});
            return;
        }

        const int linger = 0;
        const int hwm = 10000;
        const int64_t max_msg = static_cast<int64_t>(kRpcHeaderSize) +
                                static_cast<int64_t>(kRpcMaxPayloadBytes);
        ::zmq_setsockopt(router, ZMQ_LINGER, &linger, sizeof(linger));
        ::zmq_setsockopt(router, ZMQ_RCVHWM, &hwm, sizeof(hwm));
        ::zmq_setsockopt(router, ZMQ_SNDHWM, &hwm, sizeof(hwm));
        ::zmq_setsockopt(router, ZMQ_MAXMSGSIZE, &max_msg, sizeof(max_msg));

        if (::zmq_bind(router, cfg_.bind_endpoint.c_str()) != 0) {
            ::zmq_close(router);
            ::zmq_ctx_term(ctx);
            ready_promise.set_value({false, {}});
            return;
        }

        char resolved_buf[256]{};
        size_t resolved_len = sizeof(resolved_buf);
        std::string resolved = cfg_.bind_endpoint;
        if (::zmq_getsockopt(router, ZMQ_LAST_ENDPOINT, resolved_buf, &resolved_len) == 0 &&
            resolved_len > 1) {
            resolved.assign(resolved_buf, resolved_len - 1);
        }

        ready_promise.set_value({true, std::move(resolved)});

        std::deque<PendingReply> local_replies;
        while (!stop_requested_.load(std::memory_order_acquire)) {
            flush_replies(router, local_replies);

            const bool accept_more = !at_capacity();
            zmq_pollitem_t items[2]{};
            int nitems = 0;
            int router_idx = -1;
            int wake_idx = 0;

            if (accept_more) {
                router_idx = 0;
                wake_idx = 1;
                items[0].socket = router;
                items[0].fd = 0;
                items[0].events = ZMQ_POLLIN;
                items[1].socket = nullptr;
                items[1].fd = wake_pipe_[0];
                items[1].events = ZMQ_POLLIN;
                nitems = 2;
            } else {
                // Exert ZMQ backpressure by polling only the wakeup pipe until capacity frees up
                wake_idx = 0;
                items[0].socket = nullptr;
                items[0].fd = wake_pipe_[0];
                items[0].events = ZMQ_POLLIN;
                nitems = 1;
            }

            const int poll_rc = ::zmq_poll(items, nitems, cfg_.poll_timeout_ms);
            if (poll_rc < 0) {
                if (errno == EINTR) continue;
                break;
            }

            if (items[wake_idx].revents & ZMQ_POLLIN) {
                drain_wake_pipe();
            }

            if (router_idx >= 0 && (items[router_idx].revents & ZMQ_POLLIN)) {
                for (int i = 0; i < 128 && !at_capacity(); ++i) {
                    if (!recv_and_dispatch_one(router)) {
                        break;
                    }
                }
            }

            flush_replies(router, local_replies);
        }

        ::zmq_close(router);
        ::zmq_ctx_term(ctx);
    }

    std::string make_reply(RpcOpcode op, RpcStatus st, uint64_t req_id, std::string_view body) const {
        if (body.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
            return encode_rpc_response(op, RpcStatus::BudgetExceeded, cfg_.cluster_id, req_id, "");
        }
        return encode_rpc_response(op, st, cfg_.cluster_id, req_id, body);
    }

    std::string make_buf_reply(RpcOpcode op, RpcStatus st, uint64_t req_id, const morphe::Buffer& buf) const {
        if (buf.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
            return encode_rpc_response(op, RpcStatus::BudgetExceeded, cfg_.cluster_id, req_id, "");
        }
        const std::string_view sv =
            buf.size() == 0 ? std::string_view{}
                            : std::string_view(reinterpret_cast<const char*>(buf.data()), buf.size());
        return encode_rpc_response(op, st, cfg_.cluster_id, req_id, sv);
    }

    std::string dispatch_request(const RpcHeader& hdr, std::string_view body) {
        using namespace morphe::literals;
        try {
            switch (hdr.opcode) {
                case RpcOpcode::Health: {
                    morphe::Buffer out;
                    out.init_object();
                    out.set_bool(0, "ok"_hk, true);
                    out.set_i64(0, "cluster_id"_hk, static_cast<int64_t>(cfg_.cluster_id));
                    out.set_i64(0, "active_edges"_hk,
                                static_cast<int64_t>(engine_.get_adjacency_store().total_active_edges()));
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
                }

                case RpcOpcode::GetNode: {
                    if (body.size() != sizeof(uint64_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const uint64_t vid = rpc_detail::read_u64_le(
                        reinterpret_cast<const uint8_t*>(body.data()));
                    auto raw = engine_.get_node_payload_raw(vid);
                    if (!raw) {
                        return make_reply(hdr.opcode, RpcStatus::NotFound, hdr.request_id, "");
                    }
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, *raw);
                }

                case RpcOpcode::PutNode: {
                    if (body.size() < sizeof(uint64_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const uint64_t vid = rpc_detail::read_u64_le(
                        reinterpret_cast<const uint8_t*>(body.data()));
                    const std::string_view payload = body.substr(sizeof(uint64_t));
                    engine_.put_node(vid, std::string(payload.data(), payload.size()));
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, "");
                }

                case RpcOpcode::DelNode: {
                    if (body.size() != sizeof(uint64_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const uint64_t vid = rpc_detail::read_u64_le(
                        reinterpret_cast<const uint8_t*>(body.data()));
                    engine_.del_node(vid);
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, "");
                }

                case RpcOpcode::ExecBatch: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    morphe::Buffer batch_buf(
                        reinterpret_cast<const uint8_t*>(body.data()), body.size());
                    if (!rpc_server_detail::validate_mutation_batch(batch_buf)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const bool ok = engine_.apply_batch(batch_buf);
                    return make_reply(hdr.opcode,
                                      ok ? RpcStatus::Ok : RpcStatus::InternalError,
                                      hdr.request_id, "");
                }

                case RpcOpcode::OutNeighbors: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(body);
                    const auto src_v = av.view.try_get_i64(0, "s"_hk);
                    if (!src_v) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    std::string_view label;
                    bool present = false;
                    if (!rpc_detail::read_optional_binary_view(av.view, 0, "l"_hk, label, present)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    double min_w = -999999.0;
                    if (!rpc_detail::read_optional_f64(av.view, 0, "w"_hk, min_w, present)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    if (!std::isfinite(min_w)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    auto nbrs = engine_.get_out_neighbors_weighted(
                        static_cast<uint64_t>(*src_v), label, min_w);
                    static constexpr size_t kRecSz = sizeof(uint64_t) + sizeof(float);
                    if (nbrs.size() > static_cast<size_t>(kRpcMaxPayloadBytes) / kRecSz) {
                        return make_reply(hdr.opcode, RpcStatus::BudgetExceeded, hdr.request_id, "");
                    }
                    const std::string packed = rpc_server_detail::pack_weighted_neighbors(nbrs);
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, packed);
                }

                case RpcOpcode::InNeighbors: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(body);
                    const auto dst_v = av.view.try_get_i64(0, "d"_hk);
                    if (!dst_v) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    std::string_view label;
                    bool present = false;
                    if (!rpc_detail::read_optional_binary_view(av.view, 0, "l"_hk, label, present)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    auto nbrs = engine_.get_in_neighbors_weighted(
                        static_cast<uint64_t>(*dst_v), label);
                    static constexpr size_t kRecSz = sizeof(uint64_t) + sizeof(float);
                    if (nbrs.size() > static_cast<size_t>(kRpcMaxPayloadBytes) / kRecSz) {
                        return make_reply(hdr.opcode, RpcStatus::BudgetExceeded, hdr.request_id, "");
                    }
                    const std::string packed = rpc_server_detail::pack_weighted_neighbors(nbrs);
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, packed);
                }

                case RpcOpcode::GetRawKey: {
                    if (body.empty()) {
                        return make_reply(hdr.opcode, RpcStatus::NotFound, hdr.request_id, "");
                    }
                    auto raw = engine_.get_raw_key(body);
                    if (!raw) {
                        return make_reply(hdr.opcode, RpcStatus::NotFound, hdr.request_id, "");
                    }
                    return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, *raw);
                }

                case RpcOpcode::PrefixScan: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(body);
                    std::string_view prefix;
                    bool p_present = false;
                    if (!rpc_detail::read_optional_binary_view(av.view, 0, "p"_hk, prefix, p_present) ||
                        !p_present) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const size_t max_lim = engine_.get_settings().prefix_scan_limit;
                    size_t lim = max_lim;
                    int64_t l_val = 0;
                    bool l_present = false;
                    if (!rpc_detail::read_optional_i64(av.view, 0, "l"_hk, l_val, l_present)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    if (l_present) {
                        if (l_val < 0) {
                            return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                        }
                        lim = std::min<size_t>(static_cast<size_t>(l_val), max_lim);
                    }
                    auto kvs = engine_.scan_kv_prefix(std::string(prefix.data(), prefix.size()), "", lim);
                    morphe::Buffer out;
                    out.init_object();
                    const size_t arr = out.set_arr(0, "kv"_hk);
                    for (const auto& [k, vbuf] : kvs) {
                        const size_t obj = out.arr_append_obj(arr);
                        out.set_bytes(obj, "k"_hk, rpc_detail::as_bytes(k));
                        const std::span<const std::byte> vspan =
                            vbuf.size() == 0
                                ? std::span<const std::byte>{}
                                : std::span<const std::byte>(
                                      reinterpret_cast<const std::byte*>(vbuf.data()), vbuf.size());
                        out.set_bytes(obj, "v"_hk, vspan);
                        if (out.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
                            return make_reply(hdr.opcode, RpcStatus::BudgetExceeded, hdr.request_id, "");
                        }
                    }
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
                }

                case RpcOpcode::PropIndexScan: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(body);
                    std::string scope;
                    PropertyQuery pq{};
                    size_t limit = 0;
                    if (!deserialize_prop_index_scan(av.view, scope, pq, limit)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    if (std::isnan(pq.num_min) || std::isnan(pq.num_max)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    limit = std::min<size_t>(limit, engine_.get_settings().prefix_scan_limit);
                    auto entries = engine_.property_index().query(scope, pq, limit);

                    morphe::Buffer out;
                    out.init_object();
                    const size_t arr = out.set_arr(0, "e"_hk);
                    for (const auto& e : entries) {
                        out.arr_append_bytes(arr, rpc_detail::as_bytes(e));
                        if (out.size() > static_cast<size_t>(kRpcMaxPayloadBytes)) {
                            return make_reply(hdr.opcode, RpcStatus::BudgetExceeded, hdr.request_id, "");
                        }
                    }
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
                }

                case RpcOpcode::AtomicIncr: {
                    if (body.size() <= sizeof(int64_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const int64_t delta = static_cast<int64_t>(rpc_detail::read_u64_le(
                        reinterpret_cast<const uint8_t*>(body.data())));
                    const std::string_view key = body.substr(sizeof(int64_t));
                    try {
                        const int64_t next_val = engine_.atomic_incr(key, delta);
                        uint8_t out_le[sizeof(int64_t)];
                        rpc_detail::write_u64_le(out_le, static_cast<uint64_t>(next_val));
                        return make_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id,
                                          std::string_view(reinterpret_cast<const char*>(out_le),
                                                           sizeof(out_le)));
                    } catch (const std::invalid_argument&) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    } catch (const std::overflow_error&) {
                        return make_reply(hdr.opcode, RpcStatus::InternalError, hdr.request_id, "");
                    }
                }

                case RpcOpcode::MultiRead: {
                    if (!rpc_server_detail::is_valid_lite3_object(body)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(body);
                    std::vector<GraphReadOp> ops;
                    if (!deserialize_multi_read_request(av.view, ops)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const size_t max_lim = engine_.get_settings().prefix_scan_limit;
                    const size_t max_budget = static_cast<size_t>(kRpcMaxPayloadBytes);
                    size_t cumulative_bytes = 0;
                    std::vector<GraphReadResult> results;
                    results.reserve(ops.size());
                    for (const auto& op : ops) {
                        GraphReadResult r{};
                        switch (op.kind) {
                            case GraphReadKind::NodePayload: {
                                auto raw = engine_.get_node_payload_raw(op.node_id);
                                if (raw) {
                                    if (!rpc_detail::consume_byte_budget(
                                            cumulative_bytes, max_budget, raw->size())) {
                                        return make_reply(hdr.opcode, RpcStatus::BudgetExceeded,
                                                          hdr.request_id, "");
                                    }
                                    r.found = true;
                                    r.bytes = std::move(*raw);
                                }
                                break;
                            }
                            case GraphReadKind::OutNeighbors: {
                                if (!std::isfinite(op.min_weight)) {
                                    return make_reply(hdr.opcode, RpcStatus::InvalidFrame,
                                                      hdr.request_id, "");
                                }
                                auto nbrs = engine_.get_out_neighbors_weighted(
                                    op.node_id, op.key_or_label, op.min_weight);
                                const size_t eff_lim = std::min<size_t>(op.limit, max_lim);
                                const size_t cap = std::min<size_t>(nbrs.size(), eff_lim);
                                if (cap > max_budget / sizeof(uint64_t) ||
                                    !rpc_detail::consume_byte_budget(
                                        cumulative_bytes, max_budget, cap * sizeof(uint64_t))) {
                                    return make_reply(hdr.opcode, RpcStatus::BudgetExceeded,
                                                      hdr.request_id, "");
                                }
                                r.neighbors.reserve(cap);
                                for (size_t i = 0; i < cap; ++i) {
                                    r.neighbors.push_back(nbrs[i].first);
                                }
                                r.found = !r.neighbors.empty();
                                break;
                            }
                            case GraphReadKind::InNeighbors: {
                                auto nbrs = engine_.get_in_neighbors_weighted(
                                    op.node_id, op.key_or_label);
                                const size_t eff_lim = std::min<size_t>(op.limit, max_lim);
                                const size_t cap = std::min<size_t>(nbrs.size(), eff_lim);
                                if (cap > max_budget / sizeof(uint64_t) ||
                                    !rpc_detail::consume_byte_budget(
                                        cumulative_bytes, max_budget, cap * sizeof(uint64_t))) {
                                    return make_reply(hdr.opcode, RpcStatus::BudgetExceeded,
                                                      hdr.request_id, "");
                                }
                                r.neighbors.reserve(cap);
                                for (size_t i = 0; i < cap; ++i) {
                                    r.neighbors.push_back(nbrs[i].first);
                                }
                                r.found = !r.neighbors.empty();
                                break;
                            }
                            case GraphReadKind::RawKey: {
                                auto raw = engine_.get_raw_key(op.key_or_label);
                                if (raw) {
                                    if (!rpc_detail::consume_byte_budget(
                                            cumulative_bytes, max_budget, raw->size())) {
                                        return make_reply(hdr.opcode, RpcStatus::BudgetExceeded,
                                                          hdr.request_id, "");
                                    }
                                    r.found = true;
                                    r.bytes = std::move(*raw);
                                }
                                break;
                            }
                            case GraphReadKind::PrefixScan: {
                                const size_t lim = std::min<size_t>(op.limit, max_lim);
                                auto kvs = engine_.scan_kv_prefix(op.key_or_label, "", lim);
                                r.kv_entries.reserve(kvs.size());
                                for (auto& [k, vbuf] : kvs) {
                                    if (!rpc_detail::consume_byte_budget(
                                            cumulative_bytes, max_budget, k.size()) ||
                                        !rpc_detail::consume_byte_budget(
                                            cumulative_bytes, max_budget, vbuf.size())) {
                                        return make_reply(hdr.opcode, RpcStatus::BudgetExceeded,
                                                          hdr.request_id, "");
                                    }
                                    std::string vs =
                                        vbuf.size() == 0
                                            ? std::string{}
                                            : std::string(reinterpret_cast<const char*>(vbuf.data()),
                                                          vbuf.size());
                                    r.kv_entries.emplace_back(std::move(k), std::move(vs));
                                }
                                r.found = !r.kv_entries.empty();
                                break;
                            }
                        }
                        results.push_back(std::move(r));
                    }
                    morphe::Buffer out;
                    serialize_multi_read_response(results, out);
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
                }

                case RpcOpcode::ResumeQuery: {
                    if (body.size() < sizeof(uint32_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const uint32_t num_starts = rpc_server_detail::read_u32_le(
                        reinterpret_cast<const uint8_t*>(body.data()));
                    const size_t starts_bytes = static_cast<size_t>(num_starts) * sizeof(uint64_t);
                    if (starts_bytes > body.size() - sizeof(uint32_t)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    std::vector<uint64_t> starts;
                    starts.reserve(num_starts);
                    const auto* raw_starts =
                        reinterpret_cast<const uint8_t*>(body.data() + sizeof(uint32_t));
                    for (uint32_t i = 0; i < num_starts; ++i) {
                        starts.push_back(rpc_detail::read_u64_le(raw_starts + i * sizeof(uint64_t)));
                    }
                    const std::string_view plan_sv = body.substr(sizeof(uint32_t) + starts_bytes);
                    if (!rpc_server_detail::is_valid_lite3_object(plan_sv)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    const rpc_server_detail::AlignedLite3View av(plan_sv);
                    morphe::Buffer out;
                    if (!Query::resume(engine_, starts, av.view, out)) {
                        return make_reply(hdr.opcode, RpcStatus::InvalidFrame, hdr.request_id, "");
                    }
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
                }

                case RpcOpcode::DendronQuery: {
#ifdef MORPHEKVG_HAS_DENDRON_QUERY
                    const rpc_server_detail::AlignedLite3View av(body);
                    morphe::Buffer out;
                    const RpcStatus st = dendron_executor_.execute(engine_, av.view, out);
                    if (st != RpcStatus::Ok) {
                        return make_reply(hdr.opcode, st, hdr.request_id, "");
                    }
                    return make_buf_reply(hdr.opcode, RpcStatus::Ok, hdr.request_id, out);
#else
                    return make_reply(hdr.opcode, RpcStatus::InternalError, hdr.request_id, "");
#endif
                }
            }
            return make_reply(RpcOpcode::Health, RpcStatus::InvalidFrame, hdr.request_id, "");
        } catch (...) {
            return make_reply(hdr.opcode, RpcStatus::InternalError, hdr.request_id, "");
        }
    }

    Engine& engine_;
    RpcServerConfig cfg_;
#ifdef MORPHEKVG_HAS_DENDRON_QUERY
    DendronQueryExecutor dendron_executor_;
#endif

    std::mutex lifecycle_mu_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> wake_pending_{false};
    std::atomic<size_t> in_flight_requests_{0};
    std::atomic<size_t> in_flight_bytes_{0};
    int wake_pipe_[2] = {-1, -1};

    mutable std::mutex endpoint_mu_;
    std::string bound_endpoint_;

    std::mutex reply_mu_;
    std::deque<PendingReply> reply_queue_;

    std::unique_ptr<ThreadPool> workers_;
    std::thread io_thread_;
};

} // namespace morphekvg

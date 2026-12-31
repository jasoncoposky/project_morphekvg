#include "morphekvg/engine.hpp"
#include "morphekvg/rpc_server.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) noexcept {
    g_stop_requested = 1;
}

void print_usage(std::ostream& os, const char* argv0) {
    os << "Usage: " << (argv0 ? argv0 : "morphekvg_server")
       << " [--db <dir>] [--bind <endpoint>] [--cluster-id <u32>]"
       << " [--threads <N>] [--cdc-pub <endpoint>]\n"
       << "  --db <dir>          Database directory (default: ./morphekvg_db)\n"
       << "  --bind <endpoint>   ZMQ ROUTER bind endpoint (default: tcp://127.0.0.1:5555)\n"
       << "  --cluster-id <u32>  Cluster/node ID (default: 1)\n"
       << "  --threads <N>       Worker thread count (default: 4)\n"
       << "  --cdc-pub <ep>      Optional ZMQ PUB CDC endpoint\n";
}

bool parse_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0;
    auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string db_dir = "./morphekvg_db";
    std::string bind_endpoint = "tcp://127.0.0.1:5555";
    uint32_t cluster_id = 1;
    size_t worker_threads = 4;
    std::string cdc_pub_endpoint;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(std::cout, argv[0]);
            return 0;
        }
        auto need_val = [&](std::string_view flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "[morphekvg_server] Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--db") {
            const char* v = need_val(arg);
            if (!v) return 2;
            db_dir = v;
        } else if (arg == "--bind") {
            const char* v = need_val(arg);
            if (!v) return 2;
            bind_endpoint = v;
        } else if (arg == "--cluster-id") {
            const char* v = need_val(arg);
            if (!v) return 2;
            uint64_t parsed = 0;
            if (!parse_u64(v, parsed) || parsed > std::numeric_limits<uint32_t>::max()) {
                std::cerr << "[morphekvg_server] Invalid --cluster-id: " << v << "\n";
                return 2;
            }
            cluster_id = static_cast<uint32_t>(parsed);
        } else if (arg == "--threads") {
            const char* v = need_val(arg);
            if (!v) return 2;
            uint64_t parsed = 0;
            if (!parse_u64(v, parsed) || parsed == 0 || parsed > 1024) {
                std::cerr << "[morphekvg_server] Invalid --threads: " << v << "\n";
                return 2;
            }
            worker_threads = static_cast<size_t>(parsed);
        } else if (arg == "--cdc-pub") {
            const char* v = need_val(arg);
            if (!v) return 2;
            cdc_pub_endpoint = v;
        } else {
            std::cerr << "[morphekvg_server] Unknown argument: " << arg << "\n";
            print_usage(std::cerr, argv[0]);
            return 2;
        }
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif

    try {
        morphekvg::Settings settings{};
        settings.node_id = cluster_id;
        morphekvg::Engine engine(db_dir, cluster_id, settings);

        if (!cdc_pub_endpoint.empty()) {
            if (!engine.enable_cdc(cdc_pub_endpoint)) {
                std::cerr << "[morphekvg_server] Failed to enable CDC on "
                          << cdc_pub_endpoint << std::endl;
                return 1;
            }
        }

        morphekvg::RpcServerConfig srv_cfg{};
        srv_cfg.bind_endpoint = bind_endpoint;
        srv_cfg.cluster_id = cluster_id;
        srv_cfg.worker_threads = worker_threads;

        morphekvg::MorphekvgRpcServer server(engine, srv_cfg);
        if (!server.start()) {
            std::cerr << "[morphekvg_server] Failed to bind ZMQ ROUTER on "
                      << bind_endpoint << std::endl;
            return 1;
        }

        std::cout << "[morphekvg_server] listening on " << server.bound_endpoint()
                  << " (cluster_id=" << cluster_id
                  << ", threads=" << worker_threads
                  << ", db=" << db_dir << ")" << std::endl;

        while (g_stop_requested == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        std::cout << "[morphekvg_server] shutting down..." << std::endl;
        server.stop();
        engine.flush();
        engine.disable_cdc();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[morphekvg_server] Fatal error: " << e.what() << std::endl;
        return 1;
    }
}

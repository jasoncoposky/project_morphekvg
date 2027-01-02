<p align="center">
  <img src="assets/project_morphekvg_banner.jpeg" alt="Project MorpheKVG Banner" width="100%" />
</p>

# Project MorpheKVG

**Z3-verified Telos 1.0.0 GA distributed graph database engine**, built on top of [`project_morphekv`](https://github.com/jasoncoposky/project_morphekv) and [`project_morphe`](https://github.com/jasoncoposky/project_morphe).

## Architecture & Completed Port Waves

All **4 waves** (14 Z3-verified Telos modules, ~1,978 LOC of formal Telos IR + C++20 runtime headers) are complete, verified, tested, and benchmarked head-to-head against legacy C++ `l3kvg`:

| Wave | Scope | Telos Modules | Status |
|---|---|---|---|
| **Wave 1** | Graph Primitives: FederationID, 64-shard SplitMix64 router, branchless zero-`snprintf` KeyBuilder, 24B PackedEdge & 32B BinaryEdgeWAL codec, persistent 1-indexed LabelRegistry, HLCProvider, SharedSpinLock | `morphekvg_federation`, `morphekvg_key`, `morphekvg_edge`, `morphekvg_labels` | **Complete & Verified** |
| **Wave 2** | Bifurcated Substrate: 64-shard `AdjacencyStore` (32B `VertexRecord`, 4KB `AdjacencyPage`, `SmallInBlock`, O(1) `SupernodeState`), AVX2 + Telos `SIMDFilter`, `PropertyIndex` (order-preserving IEEE-754 sortable double + overlay tombstones) | `morphekvg_prop_index`, `morphekvg_adjacency`, `morphekvg_simd_filter` | **Complete & Verified** |
| **Wave 3** | Graph Engine, `Node`/`Edge`, `MutationBatch` (atomic CAS + `IncNodeInt`), ZeroMQ PUB/XPUB Graph `CdcBus` (2-frame `[topic, morphe_envelope]` relay-compatible) | `morphekvg_cdc`, `morphekvg_batch`, `morphekvg_engine` | **Complete & Verified** |
| **Wave 4** | Fluent `Query` (branching joins, Kleene 3-valued filters, `GROUP BY`/aggregates, `ORDER BY`/pagination), zero-regex `CypherParser`, `ShardPushdown` (lossless distributed partial merge), `FederationResolver` & `CircuitBreaker` | `morphekvg_query`, `morphekvg_cypher`, `morphekvg_pushdown`, `morphekvg_federation_resolver` | **Complete & Verified** |

## Verification & Head-to-Head Parity vs Legacy C++ (`l3kvg`)

- **Formal Verification**: `telos ws verify --dir telos` — **297/297 VCs passed, 0 failed**.
- **Assurance scope**: all 97 Telos functions are memory/bounds-safe; 15 carry `strong` functional contracts, 20 `partial`, 62 safety-only. Trusted, not proven: ~11.6k LOC of C++ (engine, RPC server, `RemoteClient`). The `RemoteClient` fork-safety and `MutationBatch` protocols do not yet have their own TLA+ model. See [ASSURANCE.md](https://github.com/jasoncoposky/project_dendron/blob/main/docs/ASSURANCE.md).
- **Tests**: `ctest` — **4/4 suites passed in 1.40s** (`test_morphekvg_wave1` through `test_morphekvg_wave4`).
- **Parity Benchmarks** (`Release`, `-O3 -march=native`):

| Workload | Legacy C++ (`l3kvg`) | MorpheKVG (Telos 1.0.0) | Speedup |
|---|---:|---:|---:|
| `KeyBuilder::node_key` | 80.85 ns | **19.61 ns** | **4.12x** |
| `KeyBuilder::edge_prefix` | 101.35 ns | **26.48 ns** | **3.83x** |
| `KeyBuilder::edge_in_key` | 149.72 ns | **48.63 ns** | **3.08x** |
| `KeyBuilder::meta_key` | 49.33 ns | **4.21 ns** | **11.72x** |
| `PropertyIndex::encode_sortable_double` | 92.49 ns | **40.93 ns** | **2.26x** |
| `CdcBus::format_topic (EDGE_PUT)` | 172.90 ns | **65.87 ns** | **2.62x** |
| `Engine::put_node` (10k JSON nodes) | 334,558 nodes/s | **406,732 nodes/s** | **1.22x** |
| `Engine::get_node` (10k nodes) | 0.643 µs/op | **0.551 µs/op** | **1.17x** |
| `Engine::add_edge` (100k edges + WAL) | 170,380 edges/s | **190,047 edges/s** | **1.12x** |
| Raw hop span (alternating IDs) | 20.35 ns/hop | **16.30 ns/hop** | **1.25x** |
| `SIMDFilter` count (1,000 edges, AVX2) | 528.58 ns | **512.39 ns** | **1.03x** |
| `SIMDFilter` materialize (1,000 edges, AVX2) | 1,054.26 ns | **993.66 ns** | **1.06x** |
| iRODS `OBJ_STAT` branching join (10k joins) | 7.80 µs/join | **2.98 µs/join** (**2.42 µs** flat) | **2.62x** (**3.22x** flat) |

### Full Stack Composite Speedup (`bench_morphe_stack_telos` vs Legacy C++ `lite3-cpp + L3KV + l3kvg`)

Measured across 3 interleaved Release (`-O3 -march=native`) trials with bit-for-bit identical per-phase checksums (`1703424308`, `3752428316`, `3752428317`) across all 8 phases:

- **End-to-End Composite Workload Speedup**: **1.48x faster** (`226.30 ms` Legacy C++ → **`152.84 ms`** Pure-Telos, **32.5% less wall time**)
- **3-Layer Equal-Weighted Geometric Mean**: **1.58x** (`Morphe 1.07x` · `MorpheKV 1.69x` · `MorpheKVG 2.17x` — **every layer beats legacy C++**)
- **All 39 Parity Benchmarks Geometric Mean**: **1.64x** (with **4,781 / 4,781 Z3 VCs** formally proved across 40 Telos modules)

## Building & Testing

```bash
telos ws verify --dir telos
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

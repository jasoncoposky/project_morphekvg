# Project MorpheKVG

**Z3-verified Telos 1.0.0 GA distributed graph database engine**, built on top of [`project_morphekv`](https://github.com/jasoncoposky/project_morphekv) and [`project_morphe`](https://github.com/jasoncoposky/project_morphe).

## Architecture & Port Waves

| Wave | Scope | Telos Modules | Status |
|---|---|---|---|
| **Wave 1** | Graph Primitives: FederationID, 64-shard SplitMix64 router, branchless zero-`snprintf` KeyBuilder, 24B PackedEdge & 32B BinaryEdgeWAL codec, persistent 1-indexed LabelRegistry, HLCProvider, SharedSpinLock | `morphekvg_federation`, `morphekvg_key`, `morphekvg_edge`, `morphekvg_labels` | **Complete & Verified** |
| **Wave 2** | Bifurcated Substrate: 64-shard `AdjacencyStore` (32B `VertexRecord`, 4KB `AdjacencyPage`, `SmallInBlock`, O(1) `SupernodeState`), AVX2 + Telos `SIMDFilter`, `PropertyIndex` (order-preserving IEEE-754 sortable double + overlay tombstones) | `morphekvg_prop_index`, `morphekvg_adjacency`, `morphekvg_simd_filter` | **Complete & Verified** |
| **Wave 3** | Graph Engine, `Node`/`Edge`, `MutationBatch` (atomic CAS + `IncNodeInt`), ZeroMQ PUB/XPUB Graph `CdcBus` (2-frame `[topic, morphe_envelope]` relay-compatible) | `morphekvg_cdc`, `morphekvg_batch`, `morphekvg_engine` | **Complete & Verified** (10/10 modules, 196/196 VCs, 0 diagnostics) |
| **Wave 4** | Fluent `Query`, Embedded `CypherParser`, `ShardPushdown`, `FederationResolver` | `morphekvg_query`, `morphekvg_cypher`, `morphekvg_pushdown`, `morphekvg_federation_resolver` | Next |

## Verification & Head-to-Head Parity vs Legacy C++ (`l3kvg`)

- **Formal Verification**: `telos ws verify --dir telos` — **10/10 modules passed, 196/196 VCs, 5 loops proved, 38 slice bounds proved, 0 diagnostics**.
- **Tests**: `ctest` — **3/3 passed** (`test_morphekvg_wave1`, `test_morphekvg_wave2`, `test_morphekvg_wave3`, 1.02s).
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

## Building & Testing

```bash
telos ws verify --dir telos
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

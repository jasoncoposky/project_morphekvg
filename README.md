# Project MorpheKVG

**Z3-verified Telos 1.0.0 GA distributed graph database engine**, built on top of [`project_morphekv`](https://github.com/jasoncoposky/project_morphekv) and [`project_morphe`](https://github.com/jasoncoposky/project_morphe).

## Architecture & Port Waves

| Wave | Scope | Telos Modules | Status |
|---|---|---|---|
| **Wave 1** | Graph Primitives: FederationID, 64-shard SplitMix64 router, branchless zero-`snprintf` KeyBuilder, 24B PackedEdge & 32B BinaryEdgeWAL codec, persistent 1-indexed LabelRegistry, HLCProvider, SharedSpinLock | `morphekvg_federation`, `morphekvg_key`, `morphekvg_edge`, `morphekvg_labels` | **Complete & Verified** (45/45 VCs, 0 diagnostics) |
| **Wave 2** | Bifurcated Substrate: 64-shard `AdjacencyStore` (32B `VertexRecord`, 4KB `AdjacencyPage`, O(1) `SupernodeState`), AVX2 `SIMDFilter`, `PropertyIndex` (order-preserving IEEE-754 sortable double + overlay tombstones) | `morphekvg_prop_index`, `morphekvg_adjacency`, `morphekvg_simd_filter` | Next |
| **Wave 3** | Graph Engine, `Node`/`Edge`, `MutationBatch`, `EdgeCoordinator`, ZeroMQ PUB Graph `CdcBus` | `morphekvg_engine`, `morphekvg_batch`, `morphekvg_cdc` | Planned |
| **Wave 4** | Fluent `Query`, Embedded `CypherParser`, `ShardPushdown`, `FederationResolver`, `RemoteMorpheKVClient` | `morphekvg_query`, `morphekvg_cypher`, `morphekvg_pushdown`, `morphekvg_federation_resolver` | Planned |

## Wave 1 Verification & Parity Results

- **Formal Verification**: `telos ws verify --dir telos` — **4/4 modules passed, 45/45 VCs, 1 loop proved, 11 slice bounds proved, 0 diagnostics**.
- **Tests**: `ctest` — **1/1 passed** (`test_morphekvg_wave1`, 0.02s).
- **Head-to-Head Parity vs Legacy C++ `l3kvg`** (`Release`, `-O3 -march=native`):

| Workload | Legacy C++ (`l3kvg`) | MorpheKVG (Telos 1.0.0) | Speedup |
|---|---:|---:|---:|
| `KeyBuilder::node_key` | 80.85 ns | **19.61 ns** | **4.12x** |
| `KeyBuilder::edge_prefix` | 101.35 ns | **26.48 ns** | **3.83x** |
| `KeyBuilder::edge_in_key` | 149.72 ns | **48.63 ns** | **3.08x** |
| `KeyBuilder::meta_key` | 49.33 ns | **4.21 ns** | **11.72x** |

## Building & Testing

```bash
telos ws verify --dir telos
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

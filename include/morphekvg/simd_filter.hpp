#pragma once

#include "morphekvg/morphekvg.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace morphekvg {

static_assert(offsetof(PackedEdge, label_id) == 8, "PackedEdge::label_id offset mismatch for SIMD gather");
static_assert(offsetof(PackedEdge, flags) == 10, "PackedEdge::flags offset mismatch for SIMD gather");
static_assert(offsetof(PackedEdge, weight) == 12, "PackedEdge::weight offset mismatch for SIMD gather");
static_assert(std::endian::native == std::endian::little, "SIMDFilter requires little-endian architecture");

/**
 * @brief Vectorized (AVX2) + Z3-verified Telos edge predicate filter engine.
 *
 * Semantics proved in `morphekvg_simd_filter.telos`:
 * - Inactive edges (!edge.is_active()) are tombstones and skipped.
 * - target_label == 0 is a wildcard matching any label.
 * - Weight match is inclusive: edge.weight >= min_weight (NaN is false).
 */
class SIMDFilter {
public:
    static void filter_edges(std::span<const PackedEdge> edges,
                             uint16_t target_label,
                             float min_weight,
                             std::vector<uint64_t>& matched_targets) {
        if (edges.empty()) return;
        matched_targets.reserve(matched_targets.size() + edges.size());
        uint64_t batch[32];
        size_t batch_len = 0;
        filter_edges_cb(edges, target_label, min_weight, [&](const PackedEdge& edge) {
            batch[batch_len++] = edge.target_id;
            if (batch_len == 32) {
                matched_targets.insert(matched_targets.end(), batch, batch + 32);
                batch_len = 0;
            }
        });
        if (batch_len > 0) {
            matched_targets.insert(matched_targets.end(), batch, batch + batch_len);
        }
    }

    static size_t count_matching_edges(std::span<const PackedEdge> edges,
                                       uint16_t target_label,
                                       float min_weight) noexcept {
        const size_t n = edges.size();
        if (n == 0) return 0;

        const bool is_wildcard = (target_label == 0);
        size_t count = 0;
        size_t i = 0;

#if defined(__AVX2__)
        const __m256i vindex_lf = _mm256_setr_epi32(2, 8, 14, 20, 26, 32, 38, 44);
        const __m256i vindex_wt = _mm256_setr_epi32(3, 9, 15, 21, 27, 33, 39, 45);
        const __m256 min_wt_vec = _mm256_set1_ps(min_weight);
        const __m256i act_mask = _mm256_set1_epi32(static_cast<int>(PackedEdge::FLAG_ACTIVE << 16));
        const __m256i lbl_mask = _mm256_set1_epi32(0x0000FFFF);
        const __m256i target_vec = _mm256_set1_epi32(target_label);

        for (; i + 16 <= n; i += 16) {
            const int* b0 = reinterpret_cast<const int*>(&edges[i]);
            const int* b1 = reinterpret_cast<const int*>(&edges[i + 8]);

            __m256i lf0 = _mm256_i32gather_epi32(b0, vindex_lf, 4);
            __m256  wt0 = _mm256_i32gather_ps(reinterpret_cast<const float*>(b0), vindex_wt, 4);

            __m256i lf1 = _mm256_i32gather_epi32(b1, vindex_lf, 4);
            __m256  wt1 = _mm256_i32gather_ps(reinterpret_cast<const float*>(b1), vindex_wt, 4);

            __m256i is_act0 = _mm256_cmpeq_epi32(_mm256_and_si256(lf0, act_mask), act_mask);
            __m256i is_act1 = _mm256_cmpeq_epi32(_mm256_and_si256(lf1, act_mask), act_mask);

            __m256 wt_match0 = _mm256_cmp_ps(wt0, min_wt_vec, _CMP_GE_OQ);
            __m256 wt_match1 = _mm256_cmp_ps(wt1, min_wt_vec, _CMP_GE_OQ);

            __m256i res0 = _mm256_and_si256(is_act0, _mm256_castps_si256(wt_match0));
            __m256i res1 = _mm256_and_si256(is_act1, _mm256_castps_si256(wt_match1));

            if (!is_wildcard) {
                __m256i lbl0 = _mm256_cmpeq_epi32(_mm256_and_si256(lf0, lbl_mask), target_vec);
                __m256i lbl1 = _mm256_cmpeq_epi32(_mm256_and_si256(lf1, lbl_mask), target_vec);
                res0 = _mm256_and_si256(res0, lbl0);
                res1 = _mm256_and_si256(res1, lbl1);
            }

            int m0 = _mm256_movemask_ps(_mm256_castsi256_ps(res0));
            int m1 = _mm256_movemask_ps(_mm256_castsi256_ps(res1));
            count += std::popcount(static_cast<uint32_t>((m1 << 8) | m0));
        }

        for (; i + 8 <= n; i += 8) {
            const int* base = reinterpret_cast<const int*>(&edges[i]);
            __m256i lf = _mm256_i32gather_epi32(base, vindex_lf, 4);
            __m256  wt = _mm256_i32gather_ps(reinterpret_cast<const float*>(base), vindex_wt, 4);

            __m256i is_act = _mm256_cmpeq_epi32(_mm256_and_si256(lf, act_mask), act_mask);
            __m256 wt_match = _mm256_cmp_ps(wt, min_wt_vec, _CMP_GE_OQ);
            __m256i res = _mm256_and_si256(is_act, _mm256_castps_si256(wt_match));

            if (!is_wildcard) {
                __m256i lbl_match = _mm256_cmpeq_epi32(_mm256_and_si256(lf, lbl_mask), target_vec);
                res = _mm256_and_si256(res, lbl_match);
            }

            int mask = _mm256_movemask_ps(_mm256_castsi256_ps(res));
            count += std::popcount(static_cast<uint32_t>(mask));
        }
#endif

        for (; i < n; ++i) {
            const auto& edge = edges[i];
            const bool is_active = edge.is_active();
            const bool label_match = is_wildcard | (edge.label_id == target_label);
            const bool weight_match = (edge.weight >= min_weight);
            count += static_cast<size_t>(is_active & label_match & weight_match);
        }
        return count;
    }

    // Z3-verified Telos reference paths (used for scalar fallback & differential verification)
    static size_t count_matching_edges_telos(std::span<const PackedEdge> edges,
                                             uint16_t target_label,
                                             float min_weight) noexcept {
        if (edges.empty()) return 0;
        const auto s = as_slice(edges.data(), edges.size() * sizeof(PackedEdge));
        const int64_t n = telos_abi::morphekvg_filter_count_packed(
            s, static_cast<int64_t>(edges.size()), target_label, min_weight);
        return n > 0 ? static_cast<size_t>(n) : 0;
    }

    static void filter_edges_telos(std::span<const PackedEdge> edges,
                                   uint16_t target_label,
                                   float min_weight,
                                   std::vector<uint64_t>& matched_targets) {
        if (edges.empty()) return;
        const size_t base = matched_targets.size();
        matched_targets.resize(base + edges.size());
        const auto s = as_slice(edges.data(), edges.size() * sizeof(PackedEdge));
        telos_abi::telos_mut_slice_u64 dst{
            matched_targets.data() + base,
            static_cast<int64_t>(edges.size())};
        const int64_t written = telos_abi::morphekvg_filter_collect_packed(
            s, static_cast<int64_t>(edges.size()), target_label, min_weight, dst);
        matched_targets.resize(base + (written > 0 ? static_cast<size_t>(written) : 0));
    }

    template <typename F>
    static void filter_edges_cb(std::span<const PackedEdge> edges,
                                uint16_t target_label,
                                float min_weight,
                                F&& cb) {
        if (target_label == 0) {
            filter_edges_cb_impl<true>(edges, 0, min_weight, std::forward<F>(cb));
        } else {
            filter_edges_cb_impl<false>(edges, target_label, min_weight, std::forward<F>(cb));
        }
    }

private:
    template <bool IsWildcard, typename F>
    static void filter_edges_cb_impl(std::span<const PackedEdge> edges,
                                     uint16_t target_label,
                                     float min_weight,
                                     F&& cb) {
        const size_t n = edges.size();
        if (n == 0) return;

        size_t i = 0;

#if defined(__AVX2__)
        const __m256i vindex_lf = _mm256_setr_epi32(2, 8, 14, 20, 26, 32, 38, 44);
        const __m256i vindex_wt = _mm256_setr_epi32(3, 9, 15, 21, 27, 33, 39, 45);
        const __m256 min_wt_vec = _mm256_set1_ps(min_weight);
        const __m256i act_mask = _mm256_set1_epi32(static_cast<int>(PackedEdge::FLAG_ACTIVE << 16));
        const __m256i lbl_mask = _mm256_set1_epi32(0x0000FFFF);
        const __m256i target_vec = _mm256_set1_epi32(target_label);

        for (; i + 16 <= n; i += 16) {
            const int* b0 = reinterpret_cast<const int*>(&edges[i]);
            const int* b1 = reinterpret_cast<const int*>(&edges[i + 8]);

            __m256i lf0 = _mm256_i32gather_epi32(b0, vindex_lf, 4);
            __m256  wt0 = _mm256_i32gather_ps(reinterpret_cast<const float*>(b0), vindex_wt, 4);

            __m256i lf1 = _mm256_i32gather_epi32(b1, vindex_lf, 4);
            __m256  wt1 = _mm256_i32gather_ps(reinterpret_cast<const float*>(b1), vindex_wt, 4);

            __m256i is_act0 = _mm256_cmpeq_epi32(_mm256_and_si256(lf0, act_mask), act_mask);
            __m256i is_act1 = _mm256_cmpeq_epi32(_mm256_and_si256(lf1, act_mask), act_mask);

            __m256 wt_match0 = _mm256_cmp_ps(wt0, min_wt_vec, _CMP_GE_OQ);
            __m256 wt_match1 = _mm256_cmp_ps(wt1, min_wt_vec, _CMP_GE_OQ);

            __m256i res0 = _mm256_and_si256(is_act0, _mm256_castps_si256(wt_match0));
            __m256i res1 = _mm256_and_si256(is_act1, _mm256_castps_si256(wt_match1));

            if constexpr (!IsWildcard) {
                __m256i lbl0 = _mm256_cmpeq_epi32(_mm256_and_si256(lf0, lbl_mask), target_vec);
                __m256i lbl1 = _mm256_cmpeq_epi32(_mm256_and_si256(lf1, lbl_mask), target_vec);
                res0 = _mm256_and_si256(res0, lbl0);
                res1 = _mm256_and_si256(res1, lbl1);
            }

            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(res0))) |
                            (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(res1))) << 8);
            while (mask != 0) {
                int bit = std::countr_zero(mask);
                invoke_cb(cb, edges[i + bit]);
                mask &= (mask - 1);
            }
        }

        for (; i + 8 <= n; i += 8) {
            const int* base = reinterpret_cast<const int*>(&edges[i]);
            __m256i lf = _mm256_i32gather_epi32(base, vindex_lf, 4);
            __m256  wt = _mm256_i32gather_ps(reinterpret_cast<const float*>(base), vindex_wt, 4);

            __m256i is_act = _mm256_cmpeq_epi32(_mm256_and_si256(lf, act_mask), act_mask);
            __m256 wt_match = _mm256_cmp_ps(wt, min_wt_vec, _CMP_GE_OQ);
            __m256i res = _mm256_and_si256(is_act, _mm256_castps_si256(wt_match));

            if constexpr (!IsWildcard) {
                __m256i lbl_match = _mm256_cmpeq_epi32(_mm256_and_si256(lf, lbl_mask), target_vec);
                res = _mm256_and_si256(res, lbl_match);
            }

            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(res)));
            while (mask != 0) {
                int bit = std::countr_zero(mask);
                invoke_cb(cb, edges[i + bit]);
                mask &= (mask - 1);
            }
        }
#endif

        for (; i < n; ++i) {
            const auto& edge = edges[i];
            const bool is_active = edge.is_active();
            const bool weight_match = (edge.weight >= min_weight);
            if constexpr (IsWildcard) {
                if (is_active & weight_match) {
                    invoke_cb(cb, edge);
                }
            } else {
                const bool label_match = (edge.label_id == target_label);
                if (is_active & label_match & weight_match) {
                    invoke_cb(cb, edge);
                }
            }
        }
    }

    template <typename F>
    static inline void invoke_cb(F&& cb, const PackedEdge& edge) {
        if constexpr (std::is_invocable_v<F, const PackedEdge&>) {
            cb(edge);
        } else if constexpr (std::is_invocable_v<F, uint64_t>) {
            cb(edge.target_id);
        } else {
            static_assert(std::is_invocable_v<F, const PackedEdge&> || std::is_invocable_v<F, uint64_t>,
                          "SIMDFilter::filter_edges_cb callback must accept (const PackedEdge&) or (uint64_t)");
        }
    }
};

} // namespace morphekvg

// Copyright 2026 Google LLC. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Qubit swaps as matrix transposes
//
// A linear scan can touch distant memory pages for just one element at
// a time. Finishing a small matrix first lets us reuse those pages sooner.
//
//   [ H ][   O   ][ L ][        Element        ]
//    row   matrix  col   untouched bits + SIMD
//
// H and L select the row and col within matrix O. Each element moves as
// a unit. It includes all bits below the lowest swapped position, including
// the SIMD bits that select a lane within a group of amplitudes.
//
// For 13 qubits and swaps (4,11), (5,12), q3 also travels with the SIMD
// lanes because it lies below the lowest swapped bit, q4.
//
//   Qubit      12 11 │ 10  9  8  7  6 │  5  4 │  3  │  2  1  0
//              H row │    O matrix    │ L col │ q3  │   SIMD
//                                             └─ one element ─┘
//
// Think of the input state vector as one large matrix. In this 13-qubit
// example, we read the same memory as 4 rows of 128 elements. Each set
// of 4 consecutive cols forms a small 4 x 4 matrix across those rows.
//
//   State vector    [ element 0 ][ element 1 ] ... [ element 511 ]
//   Large matrix    [    M0     |    M1    | ... |    M31    ]   4 x 128
//   After swaps     [    M0ᵀ    |    M1ᵀ   | ... |    M31ᵀ   ]   4 x 128
//
// Why a transpose? The swaps (4,11) and (5,12) exchange the two bits
// selecting the row H with the two bits selecting the col L. The matrix
// number O stays fixed. Moving each element from (H, L) to (L, H) is
// exactly the transpose of that small matrix.
//
//   [H][O][L][q3][SIMD]  ↔  [L][O][H][q3][SIMD]
//
// Each element includes both values of q3, one SIMD group for each.
//
//                 q3 = 0      q3 = 1
//               ┌───────────┬───────────┐
//               │  8 lanes  │  8 lanes  │
//               └───────────┴───────────┘
//   One element = 2 SIMD groups x 8 amplitudes x 8 bytes = 128 B
//   One row     = 4 cols x 128 B                         = 512 B
//   One matrix  = 4 rows x 512 B                         = 2 KiB
//   Entire state = 32 matrices x 2 KiB                   = 64 KiB
//
// H selects one of 4 rows. O and L together select one of 128 cols
// (32 values of O x 4 values of L). Each full row spans 16 KiB.
// The numbers below identify SIMD groups, two per element.
//
//                  O = 0          O = 1                 O = 31
//             ┌─────────────┬─────────────┬─────┬─────────────┐
//       H = 0 │   0 ...   7 │   8 ...  15 │ ... │ 248 ... 255 │
//       H = 1 │ 256 ... 263 │ 264 ... 271 │ ... │ 504 ... 511 │
//       H = 2 │ 512 ... 519 │ 520 ... 527 │ ... │ 760 ... 767 │
//       H = 3 │ 768 ... 775 │ 776 ... 783 │ ... │1016 ...1023 │
//             └─────────────┴─────────────┴─────┴─────────────┘
//
// Brackets mark elements that move. Follow [x,y] from (row, col) to (col, row).
// The two SIMD groups keep their order. Unmarked diagonal cells stay put.
//
// Before the transpose, O = 0.
//
//               L = 0       L = 1       L = 2       L = 3
//           ┌───────────┬───────────┬───────────┬───────────┐
//     H = 0 │    0,1    │   [2,3]   │   [4,5]   │   [6,7]   │
//     H = 1 │ [256,257] │  258,259  │ [260,261] │ [262,263] │
//     H = 2 │ [512,513] │ [514,515] │  516,517  │ [518,519] │
//     H = 3 │ [768,769] │ [770,771] │ [772,773] │  774,775  │
//           └───────────┴───────────┴───────────┴───────────┘
//
// After the transpose, O = 0. Each row above becomes a col below.
//
//               L = 0       L = 1       L = 2       L = 3
//           ┌───────────┬───────────┬───────────┬───────────┐
//     H = 0 │    0,1    │ [256,257] │ [512,513] │ [768,769] │
//     H = 1 │   [2,3]   │  258,259  │ [514,515] │ [770,771] │
//     H = 2 │   [4,5]   │ [260,261] │  516,517  │ [772,773] │
//     H = 3 │   [6,7]   │ [262,263] │ [518,519] │  774,775  │
//           └───────────┴───────────┴───────────┴───────────┘
//
// For example, [260,261] moves from m0(1, 2) to m0(2, 1).
// It trades places with [514,515], preserving q3 in both elements.
//      q3 = 0       260 ↔ 514
//      q3 = 1       261 ↔ 515
//
// When do two matrices exchange elements?
//
// Add the swap (6,7) to the example. Both bits belong to O, so swapping
// them changes the matrix number. Hold the other bits of O at zero.
//
//    q7 q6       O → O'       Work
//     0  0       0 → 0        Transpose matrix 0
//     0  1       1 → 2        Exchange and transpose matrices 1 and 2
//     1  0       2 → 1        Skip the reverse pair
//     1  1       3 → 3        Transpose matrix 3
//
//    O == O'    m0(row, col) ↔ m0(col, row)    Only col > row
//    O != O'    m0(row, col) ↔ m1(col, row)    Every row and col
//
// How OpenMP shares the work
//
// Each thread handles many values of O. For the original two swaps,
// each matrix is its own partner. The diagonal stays fixed, and visiting
// both halves would swap each pair twice.
//
//                         Entire state
//                              │
//          OpenMP distributes matrices O across threads
//                 Each matrix is 2^L x 2^L
//                              │
//           ┌──────────────────┼──────────────────┐
//           ▼                  ▼                  ▼
//        Thread 0           Thread 1           Thread 2 ...
//           │                  │                  │
//           ▼                  ▼                  ▼
//       For each O         For each O         For each O
//           │                  │                  │
//           ▼                  ▼                  ▼
//       Loop H (row)       Loop H (row)       Loop H (row)
//           │                  │                  │
//           ▼                  ▼                  ▼
//       Loop L (col)       Loop L (col)       Loop L (col)
//           │                  │                  │
//           ▼                  ▼                  ▼
//     m0(row, col)       m0(row, col)       m0(row, col)
//           ↕                  ↕                  ↕
//     m0(col, row)       m0(col, row)       m0(col, row)
//
// Each OpenMP iteration visits a power-of-two number of consecutive O
// values. Their matrices can be far apart in memory when O bits are
// scattered. In this example, 4 threads visit 32 matrices in 16 iterations
// of 2 matrices each. The 2 L bits select 4 cols within each matrix.

#ifndef QSIM_QUBIT_SWAP_OPTIMIZED_H_
#define QSIM_QUBIT_SWAP_OPTIMIZED_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace qsim {

// A pair of bit positions to exchange. Either order is valid.
struct PositionSwap {
  unsigned pos_a;
  unsigned pos_b;
};

namespace matrix_swap {

using Index = std::uint64_t;
using Positions = std::vector<unsigned>;

inline Index Pow2(std::size_t exponent) { return Index{1} << exponent; }

// O counts matrices in order (0, 1, 2, ...), but its bits need not be
// contiguous in the amplitude index. Scatter them around the H and L bits.
//
//   Swaps (3,7), (5,9). O = 5 (binary 101), bit_positions = {4, 6, 8}.
//
//   Position    q9  q8  q7  q6  q5  q4  q3 │ q2  q1  q0
//   Field        H   O   H   O   L   O   L │    SIMD
//   Amplitude    0   1   0   0   0   1   0 │  0   0   0  = 272
//   GetOOffset(5) converts amplitude index 272 to float offset 544.
//
// Copy bit i of the index to bit_positions[i]. All other bits stay zero.
// H and L also have gaps. Scatter the row into {7, 9} and the col into
// {3, 5}, keeping each H bit paired with its corresponding L bit.
inline Index ScatterBits(Index index, const Positions& bit_positions) {
  Index offset = 0;
  for (unsigned bit : bit_positions) {
    if (index & 1) offset |= Pow2(bit);
    index >>= 1;
  }
  return offset;
}

// H, O and L bits may be interleaved. Preserve the correspondence
// between H and L bits even when swap pairs cross.
struct MatrixLayout {
  // One swap links a row bit H to a col bit L. For (4,11), store {11, 4}.
  struct HLPair {
    unsigned h;
    unsigned l;
  };

  // All offsets count floats, so they can be added directly to state.
  struct HLOffset {
    Index row = 0;
    Index col = 0;
  };

  // Float offsets of matrices O and O'. They may be identical.
  struct OOffset {
    Index offset;
    Index partner_offset;
  };

  Index floats_per_element;
  std::vector<HLPair> hl_pairs;  // {{11, 4}, {12, 5}} in the example.
  Positions o_bits;
  std::vector<PositionSwap> o_swaps;
  std::vector<HLOffset> hl_offsets;

  // Limit distant rows to 16 for elements up to 64 B and 8 for larger ones.
  unsigned MaxHLPairs() const { return floats_per_element <= 16 ? 4 : 3; }

  // Each H/L pair doubles both the number of rows and cols.
  Index Dim() const { return Pow2(hl_pairs.size()); }
  Index MatrixCount() const { return Pow2(o_bits.size()); }

  // All matrices share these row and col offsets. Each amplitude is two floats.
  void ComputeHLOffsets() {
    hl_offsets.assign(Dim(), HLOffset{});
    for (Index i = 0; i < Dim(); ++i) {
      Index bits = i;
      for (auto [h, l] : hl_pairs) {
        if (bits & 1) {
          hl_offsets[i].row += 2 * Pow2(h);
          hl_offsets[i].col += 2 * Pow2(l);
        }
        bits >>= 1;
      }
    }
  }

  // Place O in the amplitude index, leaving H and L zero. Apply the
  // remaining swaps to get O' before converting both indices to floats.
  OOffset GetOOffset(Index o) const {
    const Index amplitude_index = ScatterBits(o, o_bits);
    Index partner_index = amplitude_index;
    for (auto [lo, hi] : o_swaps) {
      const bool lo_value = (partner_index & Pow2(lo)) != 0;
      const bool hi_value = (partner_index & Pow2(hi)) != 0;
      // Exchanging unequal bits is equivalent to flipping both.
      if (lo_value != hi_value) partner_index ^= Pow2(lo) | Pow2(hi);
    }
    return {2 * amplitude_index, 2 * partner_index};
  }
};

// Each position must be outside SIMD and appear in at most one pair.
inline bool ValidSwapPairs(
    unsigned num_qubits, unsigned simd_bits,
    const std::vector<PositionSwap>& swaps) {
  std::vector<bool> used(num_qubits);
  for (const auto& [a, b] : swaps) {
    for (unsigned bit : {a, b}) {
      if (bit < simd_bits || bit >= num_qubits || used[bit]) return false;
      used[bit] = true;
    }
  }
  return true;
}

inline void NormalizeAndSortSwaps(std::vector<PositionSwap>& swaps) {
  for (auto& [lo, hi] : swaps) {
    if (lo > hi) std::swap(lo, hi);
  }
  std::sort(swaps.begin(), swaps.end(), [](PositionSwap a, PositionSwap b) {
    return a.pos_a < b.pos_a;
  });
}

inline MatrixLayout MakeLayout(
    unsigned num_qubits, std::vector<PositionSwap> swaps) {
  NormalizeAndSortSwaps(swaps);

  // 1. Every bit below the first swap stays inside the element.
  //    Each amplitude occupies two floats (real and imaginary).
  MatrixLayout layout;
  const unsigned element_bits = swaps.front().pos_a;
  layout.floats_per_element = 2 * Pow2(element_bits);

  // 2. Prefer L below bit 11 (16 KiB) and H at or above it. If no
  //    pair crosses that limit, use the pairs with the lowest L bits.
  constexpr unsigned kPreferredLBitLimit = 11;
  auto crosses_limit = [](PositionSwap pair) {
    return pair.pos_a < kPreferredLBitLimit &&
           pair.pos_b >= kPreferredLBitLimit;
  };
  const bool has_crossing =
      std::any_of(swaps.begin(), swaps.end(), crosses_limit);

  Index h_l_mask = 0;
  for (auto pair : swaps) {
    if (layout.hl_pairs.size() < layout.MaxHLPairs() &&
        (!has_crossing || crosses_limit(pair))) {
      layout.hl_pairs.push_back({pair.pos_b, pair.pos_a});
      h_l_mask |= Pow2(pair.pos_a) | Pow2(pair.pos_b);
    } else {
      layout.o_swaps.push_back(pair);
    }
  }

  // 3. All other positions above the element belong to O.
  for (unsigned bit = element_bits; bit < num_qubits; ++bit) {
    if ((h_l_mask & Pow2(bit)) == 0) {
      layout.o_bits.push_back(bit);
    }
  }
  layout.ComputeHLOffsets();
  return layout;
}

// A view of one matrix O. Its data and layout belong to the caller.
struct Matrix {
  float* data;
  const MatrixLayout& layout;

  Index Dim() const { return layout.Dim(); }

  // Return the first float of the element at (row, col).
  float* operator()(Index row, Index col) const {
    return data + layout.hl_offsets[row].row + layout.hl_offsets[col].col;
  }
};

// One OpenMP iteration visits this many consecutive O values. A thread
// can run several iterations. Keep at least four per thread when possible.
// A power of two lets us reuse the same local offsets in every iteration.
inline Index MatricesPerIteration(Index matrix_count, unsigned num_threads) {
  assert(num_threads > 0);
  constexpr Index kMaxMatricesPerIteration = 256;
  const Index min_iterations = Index{4} * num_threads;
  Index matrices = 1;
  while (matrices < kMaxMatricesPerIteration &&
         matrix_count / (2 * matrices) >= min_iterations) {
    matrices *= 2;
  }
  return matrices;
}

// Visit each pair (O, O') once, including pairs where O == O'.
// The visitor can run concurrently on independent matrices.
template <typename Visitor>
inline void ForEachMatrixPair(
    float* state, const MatrixLayout& layout, unsigned num_threads,
    const Visitor& visit) {
  const Index matrix_count = layout.MatrixCount();

  // Reuse offsets across consecutive matrix numbers. For example,
  // with 8 matrices per iteration and first_o = 16:
  //
  //   i      0   1   2   3   4   5   6   7
  //   O     16  17  18  19  20  21  22  23
  //
  //   O = first_o + i
  //   offset(O) = offset(first_o) + offset(i)
  //
  // The power-of-two step keeps the set bits of first_o and i disjoint.
  // Scattering and swapping bits keeps them disjoint, so adding offsets
  // produces no carries for either O or its partner O'.
  const auto matrices_per_iteration =
      MatricesPerIteration(matrix_count, num_threads);
  std::vector<MatrixLayout::OOffset> local_o_offsets;
  local_o_offsets.reserve(matrices_per_iteration);
  for (Index i = 0; i < matrices_per_iteration; ++i) {
    local_o_offsets.push_back(layout.GetOOffset(i));
  }

  // Use a signed loop counter for OpenMP on MSVC.
  const auto iterations =
      static_cast<std::int64_t>(matrix_count / matrices_per_iteration);
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (std::int64_t iteration = 0; iteration < iterations; ++iteration) {
    const Index first_o =
        static_cast<Index>(iteration) * matrices_per_iteration;
    const auto first = layout.GetOOffset(first_o);
    for (const auto& local : local_o_offsets) {
      const Index offset = first.offset + local.offset;
      const Index partner_offset = first.partner_offset + local.partner_offset;
      if (partner_offset < offset) continue;

      const Matrix m0{state + offset, layout};
      const Matrix m1{state + partner_offset, layout};
      visit(m0, m1);
    }
  }
}

// Each call exchanges distinct, non-overlapping elements. This guarantee
// applies to the elements even when both belong to the same matrix.
inline void SwapElements(
    float* __restrict__ a, float* __restrict__ b, Index floats_per_element) {
  for (Index i = 0; i < floats_per_element; ++i) {
    const float temp = a[i];
    a[i] = b[i];
    b[i] = temp;
  }
}

}  // namespace matrix_swap

// Swap disjoint pairs of bit positions outside SIMD in place.
inline void ApplyBitPairSwaps(
    float* state, unsigned num_qubits, [[maybe_unused]] unsigned simd_bits,
    const std::vector<PositionSwap>& swaps, unsigned num_threads) {
  if (swaps.empty()) return;
  assert(matrix_swap::ValidSwapPairs(num_qubits, simd_bits, swaps));

  using matrix_swap::Index;
  const auto layout = matrix_swap::MakeLayout(num_qubits, swaps);

  auto transpose = [](matrix_swap::Matrix m0, matrix_swap::Matrix m1) {
    const Index dim = m0.Dim();
    for (Index row = 0; row < dim; ++row) {
      const Index first_col = (m0.data == m1.data) ? row + 1 : 0;
      for (Index col = first_col; col < dim; ++col) {
        matrix_swap::SwapElements(
            m0(row, col), m1(col, row), m0.layout.floats_per_element);
      }
    }
  };
  matrix_swap::ForEachMatrixPair(state, layout, num_threads, transpose);
}

}  // namespace qsim

#endif  // QSIM_QUBIT_SWAP_OPTIMIZED_H_

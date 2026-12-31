// Copyright 2019 Google LLC. All Rights Reserved.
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

#ifndef SIMULATOR_H_
#define SIMULATOR_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "bits.h"
#include "matrix.h"

namespace qsim {

/**
 * Base class for simulator classes.
 */
class SimulatorBase {
 protected:
  static constexpr unsigned kMaxBlockQubits = 6;
  static constexpr unsigned kMaxBlockSize = 1u << kMaxBlockQubits;

  // Each group fixes the non-target bits. The lowest lane_bits positions
  // belong to one SIMD register and are handled together by the kernel.
  template <typename For, typename Function>
  static void ForEachGroup(
      const For& loop, unsigned num_qubits, const std::vector<unsigned>& qs,
      unsigned lane_bits, const Function& apply) {
    uint64_t free_mask =
        (uint64_t{1} << num_qubits) - (uint64_t{1} << lane_bits);
    for (auto q : qs) free_mask &= ~(uint64_t{1} << q);
    const uint64_t groups = uint64_t{1} << (num_qubits - qs.size() - lane_bits);
    const uint64_t span = std::min<uint64_t>(groups, 256);
    loop.Run(groups / span, [&](unsigned, unsigned, uint64_t chunk) {
      uint64_t base = bits::ExpandBits(chunk * span, num_qubits, free_mask);
      for (uint64_t i = 0; i < span; ++i) {
        apply(base);
        // Increment only the free bits, carrying across target positions.
        base = (base - free_mask) & free_mask;
      }
    });
  }

  // Matrix bit i addresses physical qubit qs[i]. At most six targets.
  static void BlockOffsets(const std::vector<unsigned>& qs, uint64_t* offsets) {
    offsets[0] = 0;
    unsigned size = 1;
    for (unsigned q : qs) {
      for (unsigned i = 0; i < size; ++i) {
        offsets[size + i] = offsets[i] | (uint64_t{1} << q);
      }
      size *= 2;
    }
  }

  // Avoid a library call per lane on machines without hardware FMA.
  template <typename FP>
  static FP MultiplyAdd(FP a, FP b, FP c) {
#if defined(FP_FAST_FMAF) && defined(FP_FAST_FMA)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
  }

  // Each offset addresses a vector of real parts followed by imaginary parts.
  // Fixed bounds let the compiler vectorize the lanes and unroll the columns.
  template <unsigned Dim, unsigned Lanes, typename FP>
  static void MultiplyBlock(
      const uint64_t* offsets, const FP* matrix, FP* data) {
    FP re[Dim][Lanes], im[Dim][Lanes];
    for (unsigned j = 0; j < Dim; ++j) {
      const auto* input = data + offsets[j];
      std::copy_n(input, Lanes, re[j]);
      std::copy_n(input + Lanes, Lanes, im[j]);
    }

    // Unrolling rows can stop Clang from vectorizing the lanes of a 2x2 block.
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
    for (unsigned r = 0; r < Dim; ++r) {
      const auto* row = matrix + 2 * Dim * r;
      FP x[Lanes], y[Lanes];
      for (unsigned l = 0; l < Lanes; ++l) {
        x[l] = row[0] * re[0][l];
        y[l] = row[1] * re[0][l];
        x[l] = MultiplyAdd(row[1], -im[0][l], x[l]);
        y[l] = MultiplyAdd(row[0], im[0][l], y[l]);
      }
      for (unsigned j = 1; j < Dim; ++j) {
        const FP a = row[2 * j], b = row[2 * j + 1];
        for (unsigned l = 0; l < Lanes; ++l) {
          x[l] = MultiplyAdd(a, re[j][l], x[l]);
          y[l] = MultiplyAdd(b, re[j][l], y[l]);
          x[l] = MultiplyAdd(b, -im[j][l], x[l]);
          y[l] = MultiplyAdd(a, im[j][l], y[l]);
        }
      }
      auto* output = data + offsets[r];
      std::copy_n(x, Lanes, output);
      std::copy_n(y, Lanes, output + Lanes);
    }
  }

  template <
      unsigned Dim, unsigned LaneBits, typename Kernel, typename For,
      typename FP, typename State>
  static void ApplyEqualBlocks(
      const For& loop, const std::vector<unsigned>& qs,
      const std::vector<MatrixBlock<FP>>& blocks, State& state) {
    uint64_t offsets[kMaxBlockSize], scalar_offsets[kMaxBlockSize];
    BlockOffsets(qs, offsets);
    unsigned index = 0;
    for (const auto& block : blocks) {
      for (unsigned i : block.inputs) scalar_offsets[index++] = 2 * offsets[i];
    }
    ForEachGroup(loop, state.num_qubits(), qs, LaneBits, [&](uint64_t base) {
      const auto* rows = scalar_offsets;
      for (const auto& block : blocks) {
        Kernel::template MultiplyBlock<Dim, 1u << LaneBits>(
            rows, block.matrix.data(), state.get() + 2 * base);
        rows += Dim;
      }
    });
  }

  // Equal-size blocks with matching inputs and outputs can be multiplied
  // independently. Other mappings must snapshot all inputs before writing.
  template <
      unsigned LaneBits, typename StateSpace, typename Kernel = SimulatorBase,
      typename For, typename FP>
  static void ApplyBlocks(
      const For& loop, const std::vector<unsigned>& qs,
      const std::vector<MatrixBlock<FP>>& blocks,
      typename StateSpace::State& state) {
    if (blocks.empty() || qs.size() > kMaxBlockQubits) return;
    if constexpr (LaneBits > 0) {
      if (qs.empty() || qs.front() < LaneBits) {
        return ApplyGeneralBlocks<0, StateSpace>(loop, qs, blocks, state);
      }
    }
    const auto dim = blocks.front().inputs.size();
    for (const auto& block : blocks) {
      if (block.inputs != block.outputs || block.inputs.size() != dim) {
        return ApplyGeneralBlocks<LaneBits, StateSpace>(
            loop, qs, blocks, state);
      }
    }
    switch (dim) {
      case 1:
        return ApplyEqualBlocks<1, LaneBits, Kernel>(loop, qs, blocks, state);
      case 2:
        return ApplyEqualBlocks<2, LaneBits, Kernel>(loop, qs, blocks, state);
      case 4:
        return ApplyEqualBlocks<4, LaneBits, Kernel>(loop, qs, blocks, state);
      case 8:
        return ApplyEqualBlocks<8, LaneBits, Kernel>(loop, qs, blocks, state);
      case 16:
        return ApplyEqualBlocks<16, LaneBits, Kernel>(loop, qs, blocks, state);
      case 32:
        return ApplyEqualBlocks<32, LaneBits, Kernel>(loop, qs, blocks, state);
      default:
        return ApplyGeneralBlocks<LaneBits, StateSpace>(
            loop, qs, blocks, state);
    }
  }

  // General path for mixed sizes and permutations. Each high-qubit index
  // selects a vector of real values followed by a vector of imaginary values.
  template <unsigned LaneBits, typename StateSpace, typename For, typename FP>
  static void ApplyGeneralBlocks(
      const For& loop, const std::vector<unsigned>& qs,
      const std::vector<MatrixBlock<FP>>& blocks,
      typename StateSpace::State& state) {
    constexpr unsigned lanes = 1u << LaneBits;
    struct Amplitudes {
      FP re[lanes], im[lanes];
    };
    uint64_t offsets[kMaxBlockSize];
    BlockOffsets(qs, offsets);
    ForEachGroup(loop, state.num_qubits(), qs, LaneBits, [&](uint64_t base) {
      // Read all inputs first. A permutation may overwrite another input.
      Amplitudes input[kMaxBlockSize];
      for (const auto& block : blocks) {
        for (unsigned i : block.inputs) {
          const auto index = base | offsets[i];
          if constexpr (lanes == 1) {
            const auto value = StateSpace::GetAmpl(state, index);
            input[i] = {{value.real()}, {value.imag()}};
          } else {
            const auto* data = state.get() + 2 * index;
            std::copy_n(data, lanes, input[i].re);
            std::copy_n(data + lanes, lanes, input[i].im);
          }
        }
      }
      for (const auto& block : blocks) {
        const FP* coeff = block.matrix.data();
        for (unsigned row : block.outputs) {
          Amplitudes out = {};
          for (unsigned col : block.inputs) {
            const FP a = *coeff++, b = *coeff++;
            for (unsigned l = 0; l < lanes; ++l) {
              out.re[l] += a * input[col].re[l] - b * input[col].im[l];
              out.im[l] += a * input[col].im[l] + b * input[col].re[l];
            }
          }
          const auto index = base | offsets[row];
          if constexpr (lanes == 1) {
            StateSpace::SetAmpl(state, index, out.re[0], out.im[0]);
          } else {
            auto* data = state.get() + 2 * index;
            std::copy_n(out.re, lanes, data);
            std::copy_n(out.im, lanes, data + lanes);
          }
        }
      }
    });
  }

  // The following template parameters are used for functions below.
  // H - the number of high (target) qubits.
  // L - the number of low (target) qubits.
  // R - SIMD register width in floats.

  // Fills the table of masks (ms) that is used to calculate base state indices
  // and the table of offset indices (xss) that is used to access the state
  // vector entries in matrix-vector multiplication functions. This function is
  // used in simulator_basic.h, simulator_sse.h and simulator_avx.h (no bmi2
  // version).
  template <unsigned H, unsigned L = 0>
  static void FillIndices(unsigned num_qubits, const std::vector<unsigned>& qs,
                          uint64_t* ms, uint64_t* xss) {
    constexpr unsigned hsize = 1 << H;

    if (H == 0) {
      ms[0] = uint64_t(-1);
      xss[0] = 0;
    } else {
      uint64_t xs[H + 1];

      xs[0] = uint64_t{1} << (qs[L] + 1);
      ms[0] = (uint64_t{1} << qs[L]) - 1;
      for (unsigned i = 1; i < H; ++i) {
        xs[i] = uint64_t{1} << (qs[L + i] + 1);
        ms[i] = ((uint64_t{1} << qs[L + i]) - 1) ^ (xs[i - 1] - 1);
      }
      ms[H] = ((uint64_t{1} << num_qubits) - 1) ^ (xs[H - 1] - 1);

      for (unsigned i = 0; i < hsize; ++i) {
        uint64_t a = 0;
        for (uint64_t k = 0; k < H; ++k) {
          a += xs[k] * ((i >> k) & 1);
        }
        xss[i] = a;
      }
    }
  }

  // Fills gate matrix entries for gates with low qubits.
  template <unsigned H, unsigned L, unsigned R, typename fp_type>
  static void FillMatrix(unsigned qmaskl, const fp_type* matrix, fp_type* w) {
    constexpr unsigned gsize = 1 << (H + L);
    constexpr unsigned hsize = 1 << H;
    constexpr unsigned lsize = 1 << L;
    constexpr unsigned rsize = 1 << R;

    unsigned s = 0;

    for (unsigned i = 0; i < hsize; ++i) {
      for (unsigned j = 0; j < gsize; ++j) {
        unsigned p0 = 2 * i * lsize * gsize + 2 * lsize * (j / lsize);

        for (unsigned k = 0; k < rsize; ++k) {
          unsigned l = bits::CompressBits(k, R, qmaskl);
          unsigned p = p0 + 2 * (gsize * l + (j + l) % lsize);

          w[s + 0] = matrix[p];
          w[s + rsize] = matrix[p + 1];

          ++s;
        }

        s += rsize;
      }
    }
  }

  // Fills gate matrix entries for controlled gates with high target qubits
  // and low control qubits.
  template <unsigned H, unsigned R, typename fp_type>
  static void FillControlledMatrixH(uint64_t cvalsl, uint64_t cmaskl,
                                    const fp_type* matrix, fp_type* w) {
    constexpr unsigned hsize = 1 << H;
    constexpr unsigned rsize = 1 << R;

    unsigned s = 0;

    for (unsigned i = 0; i < hsize; ++i) {
      for (unsigned j = 0; j < hsize; ++j) {
        unsigned p = hsize * i + j;
        fp_type v = i == j ? 1 : 0;

        for (unsigned k = 0; k < rsize; ++k) {
          w[s] = cvalsl == (k & cmaskl) ? matrix[2 * p] : v;
          w[s + rsize] = cvalsl == (k & cmaskl) ? matrix[2 * p + 1] : 0;

          ++s;
        }

        s += rsize;
      }
    }
  }

  // Fills gate matrix entries for controlled gates with low target qubits
  // and low control qubits.
  template <unsigned H, unsigned L, unsigned R, typename fp_type>
  static void FillControlledMatrixL(uint64_t cvalsl, uint64_t cmaskl,
                                    unsigned qmaskl, const fp_type* matrix,
                                    fp_type* w) {
    constexpr unsigned gsize = 1 << (H + L);
    constexpr unsigned hsize = 1 << H;
    constexpr unsigned lsize = 1 << L;
    constexpr unsigned rsize = 1 << R;

    unsigned s = 0;

    for (unsigned i = 0; i < hsize; ++i) {
      for (unsigned j = 0; j < gsize; ++j) {
        unsigned p0 = i * lsize * gsize + lsize * (j / lsize);

        for (unsigned k = 0; k < rsize; ++k) {
          unsigned l = bits::CompressBits(k, R, qmaskl);
          unsigned p = p0 + gsize * l + (j + l) % lsize;

          fp_type v = p / gsize == p % gsize ? 1 : 0;

          w[s] = cvalsl == (k & cmaskl) ? matrix[2 * p] : v;
          w[s + rsize] = cvalsl == (k & cmaskl) ? matrix[2 * p + 1] : 0;

          ++s;
        }

        s += rsize;
      }
    }
  }

/*
  The GetMasks* functions below provide various masks and related values.
  GetMasks1, GetMasks2, GetMasks3, GetMasks4, GetMasks5 and GetMasks6 are
  used in simulator_avx.h (BMI2 version) and in simulator_avx512.h. GetMasks7,
  GetMasks8, GetMasks9, GetMasks10 and GetMasks11 are used in simulator_avx.h
  (no BMI2 version) and in simulator_sse.h.

  imaskh - inverted mask of high qubits (high control and target qubits).
  qmaskh - mask of high qubits (high target qubits).
  cvalsh - control bit values of high control qubits placed in correct
           positions.
  cvalsl - control bit values of low control qubits placed in correct positions.
  cmaskh - mask of high control qubits.
  cmaskl - mask of low control qubits.
  qmaskl - mask of low qubits (low target qubits).
  cl - the number of low control qubits.

  Note that imaskh, qmaskh and cvalsh are multiplied by two in GetMasks1,
  GetMasks2, GetMasks3, GetMasks4, GetMasks5 and GetMasks6.
*/

  struct Masks1 {
    uint64_t imaskh;
    uint64_t qmaskh;
  };

  template <unsigned H, unsigned R>
  static Masks1 GetMasks1(const std::vector<unsigned>& qs) {
    uint64_t qmaskh = 0;

    for (unsigned i = 0; i < H; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    return {2 * (~qmaskh ^ ((1 << R) - 1)), 2 * qmaskh};
  }

  struct Masks2 {
    uint64_t imaskh;
    uint64_t qmaskh;
    unsigned qmaskl;
  };

  template <unsigned H, unsigned L, unsigned R>
  static Masks2 GetMasks2(const std::vector<unsigned>& qs) {
    uint64_t qmaskh = 0;
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    for (unsigned i = L; i < H + L; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    return {2 * (~qmaskh ^ ((1 << R) - 1)), 2 * qmaskh, qmaskl};
  }

  struct Masks3 {
    uint64_t imaskh;
    uint64_t qmaskh;
    uint64_t cvalsh;
  };

  template <unsigned H, unsigned R>
  static Masks3 GetMasks3(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    uint64_t qmaskh = 0;
    uint64_t cmaskh = 0;

    for (unsigned i = 0; i < H; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    for (auto q : cqs) {
      cmaskh |= uint64_t{1} << q;
    }

    uint64_t cvalsh = bits::ExpandBits(cvals, num_qubits, cmaskh);

    uint64_t maskh = ~(qmaskh | cmaskh) ^ ((1 << R) - 1);

    return {2 * maskh, 2 * qmaskh, 2 * cvalsh};
  }

  struct Masks4 {
    uint64_t imaskh;
    uint64_t qmaskh;
    uint64_t cvalsh;
    uint64_t cvalsl;
    uint64_t cmaskl;
    unsigned cl;
  };

  template <unsigned H, unsigned R>
  static Masks4 GetMasks4(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    unsigned cl = 0;
    uint64_t qmaskh = 0;
    uint64_t cmaskh = 0;
    uint64_t cmaskl = 0;

    for (unsigned i = 0; i < H; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    for (auto q : cqs) {
      if (q >= R) {
        cmaskh |= uint64_t{1} << q;
      } else {
        ++cl;
        cmaskl |= uint64_t{1} << q;
      }
    }

    uint64_t cvalsh = bits::ExpandBits(cvals >> cl, num_qubits, cmaskh);
    uint64_t cvalsl = bits::ExpandBits(cvals & ((1 << cl) - 1), R, cmaskl);

    uint64_t maskh = ~(qmaskh | cmaskh) ^ ((1 << R) - 1);

    return {2 * maskh, 2 * qmaskh, 2 * cvalsh, cvalsl, cmaskl, cl};
  }

  struct Masks5 {
    uint64_t imaskh;
    uint64_t qmaskh;
    uint64_t cvalsh;
    unsigned qmaskl;
  };

  template <unsigned H, unsigned L, unsigned R>
  static Masks5 GetMasks5(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    uint64_t qmaskh = 0;
    uint64_t cmaskh = 0;
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    for (unsigned i = L; i < H + L; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    for (auto q : cqs) {
      cmaskh |= uint64_t{1} << q;
    }

    uint64_t cvalsh = bits::ExpandBits(cvals, num_qubits, cmaskh);

    uint64_t maskh = ~(qmaskh | cmaskh) ^ ((1 << R) - 1);

    return {2 * maskh, 2 * qmaskh, 2 * cvalsh, qmaskl};
  }

  struct Masks6 {
    uint64_t imaskh;
    uint64_t qmaskh;
    uint64_t cvalsh;
    uint64_t cvalsl;
    uint64_t cmaskl;
    unsigned qmaskl;
    unsigned cl;
  };

  template <unsigned H, unsigned L, unsigned R>
  static Masks6 GetMasks6(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    unsigned cl = 0;
    uint64_t qmaskh = 0;
    uint64_t cmaskh = 0;
    uint64_t cmaskl = 0;
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    for (unsigned i = L; i < H + L; ++i) {
      qmaskh |= uint64_t{1} << qs[i];
    }

    for (auto q : cqs) {
      if (q >= R) {
        cmaskh |= uint64_t{1} << q;
      } else {
        ++cl;
        cmaskl |= uint64_t{1} << q;
      }
    }

    uint64_t cvalsh = bits::ExpandBits(cvals >> cl, num_qubits, cmaskh);
    uint64_t cvalsl = bits::ExpandBits(cvals & ((1 << cl) - 1), R, cmaskl);

    uint64_t maskh = ~(qmaskh | cmaskh) ^ ((1 << R) - 1);

    return {2 * maskh, 2 * qmaskh, 2 * cvalsh, cvalsl, cmaskl, qmaskl, cl};
  }

  struct Masks7 {
    uint64_t cvalsh;
    uint64_t cmaskh;
  };

  static Masks7 GetMasks7(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    uint64_t cmaskh = 0;

    for (auto q : cqs) {
      cmaskh |= uint64_t{1} << q;
    }

    uint64_t cvalsh = bits::ExpandBits(cvals, num_qubits, cmaskh);

    return {cvalsh, cmaskh};
  }

  struct Masks8 {
    uint64_t cvalsh;
    uint64_t cmaskh;
    uint64_t cvalsl;
    uint64_t cmaskl;
  };

  template <unsigned R>
  static Masks8 GetMasks8(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    unsigned cl = 0;
    uint64_t cmaskh = 0;
    uint64_t cmaskl = 0;

    for (auto q : cqs) {
      if (q >= R) {
        cmaskh |= uint64_t{1} << q;
      } else {
        ++cl;
        cmaskl |= uint64_t{1} << q;
      }
    }

    uint64_t cvalsh = bits::ExpandBits(cvals >> cl, num_qubits, cmaskh);
    uint64_t cvalsl = bits::ExpandBits(cvals & ((1 << cl) - 1), R, cmaskl);

    return {cvalsh, cmaskh, cvalsl, cmaskl};
  }

  struct Masks9 {
    uint64_t cvalsh;
    uint64_t cmaskh;
    unsigned qmaskl;
  };

  template <unsigned L>
  static Masks9 GetMasks9(unsigned num_qubits, const std::vector<unsigned>& qs,
                          const std::vector<unsigned>& cqs, uint64_t cvals) {
    uint64_t cmaskh = 0;
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    for (auto q : cqs) {
      cmaskh |= uint64_t{1} << q;
    }

    uint64_t cvalsh = bits::ExpandBits(cvals, num_qubits, cmaskh);

    return {cvalsh, cmaskh, qmaskl};
  }

  struct Masks10 {
    uint64_t cvalsh;
    uint64_t cmaskh;
    uint64_t cvalsl;
    uint64_t cmaskl;
    unsigned qmaskl;
  };

  template <unsigned L, unsigned R>
  static Masks10 GetMasks10(unsigned num_qubits,
                            const std::vector<unsigned>& qs,
                            const std::vector<unsigned>& cqs, uint64_t cvals) {
    unsigned cl = 0;
    uint64_t cmaskh = 0;
    uint64_t cmaskl = 0;
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    for (auto q : cqs) {
      if (q >= R) {
        cmaskh |= uint64_t{1} << q;
      } else {
        ++cl;
        cmaskl |= uint64_t{1} << q;
      }
    }

    uint64_t cvalsh = bits::ExpandBits(cvals >> cl, num_qubits, cmaskh);
    uint64_t cvalsl = bits::ExpandBits(cvals & ((1 << cl) - 1), R, cmaskl);

    return {cvalsh, cmaskh, cvalsl, cmaskl, qmaskl};
  }

  struct Masks11 {
    unsigned qmaskl;
  };

  template <unsigned L>
  static Masks11 GetMasks11(const std::vector<unsigned>& qs) {
    unsigned qmaskl = 0;

    for (unsigned i = 0; i < L; ++i) {
      qmaskl |= 1 << qs[i];
    }

    return {qmaskl};
  }

  template <unsigned R>
  static unsigned MaskedAdd(
      unsigned a, unsigned b, unsigned mask, unsigned lsize) {
    unsigned c = bits::CompressBits(a, R, mask);
    return bits::ExpandBits((c + b) % lsize, R, mask);
  }
};

template <>
inline void SimulatorBase::FillIndices<0, 1>(unsigned num_qubits,
                                             const std::vector<unsigned>& qs,
                                             uint64_t* ms, uint64_t* xss) {
  ms[0] = -1;
  xss[0] = 0;
}

template <>
inline void SimulatorBase::FillIndices<0, 2>(unsigned num_qubits,
                                             const std::vector<unsigned>& qs,
                                             uint64_t* ms, uint64_t* xss) {
  ms[0] = -1;
  xss[0] = 0;
}

template <>
inline void SimulatorBase::FillIndices<0, 3>(unsigned num_qubits,
                                             const std::vector<unsigned>& qs,
                                             uint64_t* ms, uint64_t* xss) {
  ms[0] = -1;
  xss[0] = 0;
}

}  // namespace qsim

#endif  // SIMULATOR_H_

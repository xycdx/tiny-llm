#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "cooperative_matrix.h"

using namespace metal;

// Starter interface map. Implement the named kernels at these checkpoints;
// their argument lists are defined by the matching C++ encoder you complete.
//
// Week 2, Day 2:
//   quantized_matmul_vanilla_w4a16_g128
// Week 2, Day 3:
//   quantized_matvec_x4_fast_w4a16_g128
// Week 2, Day 4:
//   quantized_matmul_simdgroup_w4a16_g128
// Week 3, Day 4:
//   quantized_embedding_w4a16_g128
//
// The x2/x8 tuning variants in the reference extension are deliberately not
// starter interfaces. Add an experimental variant only while running the
// optional scheduling comparison, then keep the selected course path.

// Week 2, Day 2: one thread per output element.
//
// C = A * B^T  with  A: (M, N) activations, B: (K, N) W4 codes, C: (M, K).
// B is stored packed as (K, N/8) uint32 words, eight 4-bit codes per word,
// lowest nibble first. scales/biases are (K, N/128), one pair per group.
//
// Each thread walks all N inputs for its own (i, k), unpacks every code in
// registers, reconstructs w = q * scale + bias, and accumulates in float32.
// Deliberately simple: no shared loads, no cooperation. This is the kernel
// every later variant gets compared against.
template <typename T>
[[kernel]] void quantized_matmul_vanilla_w4a16_g128(
    device const T* scales [[buffer(0)]],
    device const T* biases [[buffer(1)]],
    device const T* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant const int& M [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& K [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  constexpr int bits = 4;
  constexpr int group_size = 128;
  constexpr int codes_per_word = 32 / bits;        // 8
  constexpr uint32_t code_mask = (1u << bits) - 1; // 0xF
  constexpr int words_per_group = group_size / codes_per_word; // 16

  const int i = int(gid.x); // activation row,  0 .. M-1
  const int k = int(gid.y); // output column,   0 .. K-1
  if (i >= M || k >= K) {
    return;
  }

  const int groups_per_row = N / group_size;

  // Row bases. Every input is row-contiguous (checked on the C++ side).
  const device T* a_row = a + size_t(i) * size_t(N);
  const device uint32_t* b_row = b + size_t(k) * size_t(N / codes_per_word);
  const device T* scales_row = scales + size_t(k) * size_t(groups_per_row);
  const device T* biases_row = biases + size_t(k) * size_t(groups_per_row);

  float sum = 0.0f;
  for (int g = 0; g < groups_per_row; g++) {
    const float scale = static_cast<float>(scales_row[g]);
    const float bias = static_cast<float>(biases_row[g]);

    const device T* a_group = a_row + g * group_size;
    const device uint32_t* b_group = b_row + g * words_per_group;

    for (int p = 0; p < words_per_group; p++) {
      const uint32_t word = b_group[p];
      const device T* a_word = a_group + p * codes_per_word;
      for (int c = 0; c < codes_per_word; c++) {
        const float q = static_cast<float>((word >> (bits * c)) & code_mask);
        sum += static_cast<float>(a_word[c]) * (q * scale + bias);
      }
    }
  }

  out[size_t(i) * size_t(K) + size_t(k)] = static_cast<T>(sum);
}

template <typename T>
[[kernel]] void quantized_matvec_x4_fast_w4a16_g128(
    device const T*        scales [[buffer(0)]],
    device const T*        biases [[buffer(1)]],
    device const T*        a      [[buffer(2)]],
    device const uint32_t* b      [[buffer(3)]],
    device T*              out    [[buffer(4)]],
    constant const int&    M      [[buffer(5)]],
    constant const int&    N      [[buffer(6)]],
    constant const int&    K      [[buffer(7)]],
    uint2  tid  [[thread_position_in_threadgroup]],  // 0..63
    uint2 tgid [[threadgroup_position_in_grid]]) {  // (m, k_block) 
      const int m = tgid.x;
      const int k_base = tgid.y * 8;
      const int group_size = 128;
      const int groups_per_row = N / group_size;
      const int lane = tid.x % 32;
      const int simdgroup_id = tid.x / 32;
      const int k = k_base + simdgroup_id * 4;
      const int packed_cols = N / 8;
      const int activaion_per_packed = 8;
      float sums[4] = {0.f, 0.f, 0.f, 0.f};

      const device T* a_row = a + size_t(m)* size_t(N);
      // todo 每个lane每轮读16个激活和2个uint32 调整16为1，2，4，8
      // 每轮 2 个字 = 16 个激活；32 个 lane 一轮走 64 个字 = 512 个激活

      // round 0：lane L 取 word[2L], word[2L+1]

      //         word 索引  0   1 │ 2   3 │ ... │10  11│ ... │14  15│16  17│ ... │62  63 │
      //         lane      0   0 │ 1   1 │     │ 5   5│     │ 7   7│ 8   8│     │31  31 │
      //         量化组     0     │   0   │     │  0   │     │  0   │   1   │     │   3  │
      //         └──────── group 0 (word 0..15) ────────┘└─ group 1 ─┘     └─ group 3 ─┘
      //                                                         ↑ lanes 0-7 各组都落在同一个 128 组里

      // round 1：lane L 取 word[64+2L], word[64+2L+1]     （word 64..127）

      for(int packed_col = lane * 2; packed_col < packed_cols; packed_col += 64) {
        // 16 个激活只读一次，下面 4 行共用
        float activations[16];
        float activation_sum = 0.0f;  // Σa，4 行共用

        #pragma clang loop unroll(full)
        for(int idx = 0; idx < 16; idx++) {
          activations[idx] = static_cast<float>(a_row[packed_col * activaion_per_packed + idx]);
          activation_sum += activations[idx];
        }
        for(int k_row = k; k_row < min(K, k + 4); k_row++) {
          const device T* scales_row = scales + size_t(k_row) * size_t(groups_per_row);
          const device T* biases_row = biases + size_t(k_row) * size_t(groups_per_row);
          const float scale = static_cast<float>(scales_row[packed_col/16]);
          const float bias = static_cast<float>(biases_row[packed_col/16]);
          const device uint32_t* b_row = b + size_t(k_row) * size_t(packed_cols);

          // Σ a·(q·scale + bias) = scale·Σ a·q + bias·Σ a
          float quantized_dot = 0.0f;  // Σa·q
          #pragma clang loop unroll(full)
          for(int idx = 0; idx < 16; idx++) {
            auto unpacked = (static_cast<uint32_t>(b_row[packed_col + idx/8]) >> ((idx%8) * 4)) & 15;
            quantized_dot += activations[idx] * static_cast<float>(unpacked);
          }
          sums[k_row - k] += scale * quantized_dot + bias * activation_sum;
        }
      }
      #pragma clang loop unroll(full)
      for(int k_row = k; k_row < min(K, k + 4); k_row++) {
        const float total = simd_sum(sums[k_row - k]) ;
        if(lane == 0)
          out[m * K + k_row] = static_cast<T>(total);
      }
    }

// clang-format off
#define instantiate_quantized_matmul_vanilla(type_name, type)        \
  instantiate_kernel(                                                \
      "quantized_matmul_vanilla_w4a16_g128_" #type_name,             \
      quantized_matmul_vanilla_w4a16_g128, type)

instantiate_quantized_matmul_vanilla(bfloat16, bfloat16_t);
// clang-format on
instantiate_kernel("quantized_matvec_x4_fast_w4a16_g128_bfloat16",
                   quantized_matvec_x4_fast_w4a16_g128, bfloat16_t);

template <typename T, typename OutT>
[[kernel]] void quantized_matmul_simdgroup_w4a16_g128(
    device const T *scales [[buffer(0)]],
    device const T *biases [[buffer(1)]],
    device const T *a [[buffer(2)]],
    device const uint32_t *b [[buffer(3)]],
    device OutT *out [[buffer(4)]],
    constant const int &M [[buffer(5)]],
    constant const int &N [[buffer(6)]],
    constant const int &K [[buffer(7)]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int output_block_size = 32;
    constexpr int reduction_block_size = 32;
    constexpr int tile_stride = 40;
    constexpr int group_size = 128;
    constexpr int codes_per_word = 8;

    threadgroup T left_tile[output_block_size * tile_stride];
    threadgroup T right_tile[output_block_size * tile_stride];
    tiny_llm::CooperativeBlockMMA<T, OutT, tile_stride> mma(simdgroup, lane);

    const int row_base = int(group_id.y) * output_block_size;
    const int column_base = int(group_id.x) * output_block_size;
    const int groups_per_row = N / group_size;
    const int valid_rows = min(output_block_size, M - row_base);
    const int valid_columns = min(output_block_size, K - column_base);

    for (int reduction_base = 0; reduction_base < N; reduction_base += reduction_block_size) {
        const int valid_reduction = min(reduction_block_size, N - reduction_base);
        using ActivationLoader = tiny_llm::CooperativeTileLoader<
            T, output_block_size, reduction_block_size, tile_stride, 128, false, true>;
        ActivationLoader::load(
            a + row_base * N + reduction_base, N, left_tile, thread_id,
            valid_rows, valid_reduction);

        const int weight_output = thread_id / 4;
        const int weight_pack = thread_id % 4;
        const int output_column = column_base + weight_output;
        const int packed_column = reduction_base / codes_per_word + weight_pack;
        const bool valid_weight = output_column < K && packed_column < N / codes_per_word;
        const uint32_t packed = valid_weight
            ? b[output_column * (N / codes_per_word) + packed_column]
            : 0u;
        const int parameter_group = reduction_base / group_size;
        const T scale = output_column < K
            ? scales[output_column * groups_per_row + parameter_group]
            : T(0);
        const T bias = output_column < K
            ? biases[output_column * groups_per_row + parameter_group]
            : T(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup T *weight_row =
            right_tile + weight_output * tile_stride + weight_pack * codes_per_word;
        #pragma unroll
        for (int value = 0; value < codes_per_word; ++value) {
            const uint32_t code = (packed >> (value * 4)) & 0xFu;
            weight_row[value] = static_cast<T>(static_cast<float>(code) * static_cast<float>(scale) + static_cast<float>(bias));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma.multiply_accumulate(left_tile, right_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    mma.store_result_safe(out + row_base * K + column_base, K,
                          short2(valid_columns, valid_rows));
}

instantiate_kernel("quantized_matmul_simdgroup_w4a16_g128_bfloat16",
                   quantized_matmul_simdgroup_w4a16_g128, bfloat16_t, bfloat16_t);

#include <sstream>
#include <stdexcept>
#include <string>

#include "tiny_llm_ext.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace tiny_llm_ext {

namespace {

[[noreturn]] void checkpoint_todo(const char *function, const char *checkpoint) {
    throw std::runtime_error(std::string(function) + " is a starter stub; implement it in " + checkpoint);
}

}  // namespace

// Week 2, Day 2. Later days extend the dispatch policy behind this API.
//
// C = A * B^T with A: (M, N) BF16 activations and B: (K, N) W4 weights stored
// packed as (K, N/8) uint32 words. Returns a lazy (M, K) BF16 array produced by
// the QuantizedMatmul primitive.
mx::array quantized_matmul(const mx::array &scales, const mx::array &biases, const int group_size, const int bits,
                           const mx::array &a, const mx::array &b, const bool transpose_b, const bool use_simdgroup,
                           const bool use_split_k, mx::StreamOrDevice s) {
    if (group_size != 128) {
        throw std::invalid_argument("quantized_matmul: group_size must be 128");
    }
    if (bits != 4) {
        throw std::invalid_argument("quantized_matmul: bits must be 4");
    }
    if (!transpose_b) {
        throw std::invalid_argument("quantized_matmul: b must be (K, N) packed, so transpose_b must be true");
    }

    if (a.ndim() != 2) {
        throw std::invalid_argument("quantized_matmul: a must be 2D (M, N); flatten leading dims in Python");
    }
    if (b.ndim() != 2) {
        throw std::invalid_argument("quantized_matmul: b must be 2D (K, N / 8)");
    }
    if (scales.ndim() != 2 || biases.ndim() != 2) {
        throw std::invalid_argument("quantized_matmul: scales and biases must be 2D (K, N / group_size)");
    }

    if (a.dtype() != mx::bfloat16) {
        throw std::invalid_argument("quantized_matmul: a must be bfloat16");
    }
    if (scales.dtype() != a.dtype() || biases.dtype() != a.dtype()) {
        throw std::invalid_argument("quantized_matmul: scales and biases must share a's dtype (bfloat16)");
    }
    if (b.dtype() != mx::uint32) {
        throw std::invalid_argument("quantized_matmul: b must hold uint32 packed codes");
    }

    const int M = a.shape(0);
    const int N = a.shape(1);
    const int K = b.shape(0);
    const int codes_per_word = 32 / bits;

    if (N % group_size != 0) {
        throw std::invalid_argument("quantized_matmul: N must be a multiple of group_size");
    }
    if (b.shape(1) != N / codes_per_word) {
        throw std::invalid_argument("quantized_matmul: b must have N / 8 packed words per row");
    }
    if (scales.shape(0) != K || biases.shape(0) != K) {
        throw std::invalid_argument("quantized_matmul: scales and biases must have K rows");
    }
    if (scales.shape(1) != N / group_size || biases.shape(1) != N / group_size) {
        throw std::invalid_argument("quantized_matmul: scales and biases must have N / group_size groups per row");
    }

    return mx::array(
        /* const mx::Shape& shape = */ mx::Shape{M, K},
        /* mx::Dtype dtype = */ a.dtype(),
        /* std::shared_ptr<mx::Primitive> primitive = */
        std::make_shared<QuantizedMatmul>(to_stream(s), use_simdgroup, use_split_k),
        /* const std::vector<mx::array>& inputs = */ {scales, biases, a, b});
}

// This operator is GPU-only on purpose: there is no second implementation to
// keep in sync with the Metal kernels.
void QuantizedMatmul::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("QuantizedMatmul has no CPU implementation; run it on the GPU stream.");
}

#ifdef _METAL_

void QuantizedMatmul::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    auto &scales = inputs[0];
    auto &biases = inputs[1];
    auto &a = inputs[2];
    auto &b = inputs[3];
    auto &out = outputs[0];


    // Metal receives raw buffers, not strides, so re-check the contract that
    // Python established with mx.contiguous before indexing row by row.
    auto require_contiguous = [](const mx::array &arr, const char *name) {
        if (!arr.flags().row_contiguous) {
            throw std::runtime_error(std::string("QuantizedMatmul: ") + name +
                                     " must be row contiguous; call mx.contiguous on it");
        }
    };
    require_contiguous(scales, "scales");
    require_contiguous(biases, "biases");
    require_contiguous(a, "a");
    require_contiguous(b, "b");

    out.set_data(mx::allocator::malloc(out.nbytes()));

    const int M = a.shape(0);
    const int N = a.shape(1);
    const int K = b.shape(0);

    auto &s = stream();
    auto &d = mx::metal::device(s.device);

    // Day 3 and Day 4 add faster kernels behind use_simdgroup_/use_split_k_.
    // Today every row count goes to the simple one-thread-per-output kernel.
    std::ostringstream kname;
    auto &compute_encoder = mx::metal::get_command_encoder(s);
    compute_encoder.set_input_array(scales, 0);
    compute_encoder.set_input_array(biases, 1);
    compute_encoder.set_input_array(a, 2);
    compute_encoder.set_input_array(b, 3);
    compute_encoder.set_output_array(out, 4);
    compute_encoder.set_bytes(M, 5);
    compute_encoder.set_bytes(N, 6);
    compute_encoder.set_bytes(K, 7);

    if (this->use_simdgroup_ && M <= 8) {
        kname << "quantized_matvec_x4_fast_w4a16_g128_" << type_to_name(out);
        auto library = d.get_library("tiny_llm_ext");
        auto kernel = d.get_kernel(kname.str(), library);
        compute_encoder.set_compute_pipeline_state(kernel);

        MTL::Size group_dims = MTL::Size(64, 1, 1);
        MTL::Size grid_dims = MTL::Size(M, (K + 7) / 8, 1);
        compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    } else if (this->use_simdgroup_) {
        kname << "quantized_matmul_simdgroup_w4a16_g128_" << type_to_name(out);
        auto library = d.get_library("tiny_llm_ext");
        auto kernel = d.get_kernel(kname.str(), library);
        compute_encoder.set_compute_pipeline_state(kernel);

        constexpr int block_size = 32;
        const int row_blocks = (M + block_size - 1) / block_size;
        const int column_blocks = (K + block_size - 1) / block_size;
        compute_encoder.dispatch_threadgroups(
            MTL::Size(column_blocks, row_blocks, 1), MTL::Size(128, 1, 1));
    } else {
        kname << "quantized_matmul_vanilla_w4a16_g128_" << type_to_name(out);
        auto library = d.get_library("tiny_llm_ext");
        auto kernel = d.get_kernel(kname.str(), library);
        compute_encoder.set_compute_pipeline_state(kernel);

        // One thread per output (i, k): x walks the M activation rows, y walks the
        // K output columns. The kernel bounds-checks the tail of each dimension.
        constexpr int tgp_m = 8;
        constexpr int tgp_k = 32;
        MTL::Size group_dims = MTL::Size(tgp_m, tgp_k, 1);
        MTL::Size grid_dims = MTL::Size((M + tgp_m - 1) / tgp_m, (K + tgp_k - 1) / tgp_k, 1);
        compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    }
}

#else  // Metal is not available

void QuantizedMatmul::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("QuantizedMatmul has no GPU implementation.");
}

#endif

// Week 3, Day 4. The earlier Week 2 checkpoints keep the readable row lookup.
mx::array quantized_embedding(const mx::array &, const mx::array &, const mx::array &, const mx::array &, int, int,
                              mx::StreamOrDevice) {
    checkpoint_todo("quantized_embedding", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_cpu", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_gpu", "Week 3, Day 4");
}

}  // namespace tiny_llm_ext

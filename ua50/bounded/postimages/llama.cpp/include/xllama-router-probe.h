// SPDX-License-Identifier: MIT
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>
#include <cstdint>
#include <stdexcept>

namespace xllama::diagnostics {

struct RouterAddress {
    int32_t layer;
    int32_t position;
    int32_t token;
    uint32_t occurrence;
};

inline bool operator==(RouterAddress a, RouterAddress b) {
    return a.layer == b.layer && a.position == b.position &&
           a.token == b.token && a.occurrence == b.occurrence;
}

// This record is assembled only after verification of the exact input bytes.
// Its data has to remain alive until it has been copied into the graph input.
struct RouterOperand {
    RouterAddress address;
    const float * elements;
    size_t count;
};

// No decimal round-trip. Verify before keeping even one replacement word.
template<class Hash>
std::vector<float> admit_router_bytes(const void * data, size_t bytes, size_t columns,
                                     const std::array<unsigned char, 32> & sha, const Hash & hash) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "router requires IEEE-754 binary32");
    const uint16_t little = 1;
    if (!data || columns < 1 || columns > 16384 || bytes != columns * sizeof(float) ||
        *reinterpret_cast<const unsigned char *>(&little) != 1 || hash(data, bytes) != sha) {
        throw std::invalid_argument("router operand byte length or SHA-256 mismatch");
    }
    std::vector<float> result(columns);
    std::memcpy(result.data(), data, bytes);
    for (float value : result) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("router operand nonfinite");
        }
    }
    return result;
}

inline bool router_geometry(const ggml_tensor * weights, const ggml_tensor * original,
                            const RouterOperand & operand) {
    return weights && original && operand.elements &&
           weights->type == GGML_TYPE_F32 && original->type == GGML_TYPE_F32 &&
           operand.count >= 1 && operand.count <= 16384 &&
           weights->ne[0] == static_cast<int64_t>(operand.count) &&
           original->ne[0] == weights->ne[0] && weights->ne[1] > 0 &&
           weights->ne[2] == 1 && weights->ne[3] == 1 &&
           original->ne[1] == 1 && original->ne[2] == 1 && original->ne[3] == 1 &&
           ggml_is_contiguous(weights) && ggml_is_contiguous(original);
}

inline ggml_tensor * router_operand_input(ggml_context * context, ggml_tensor * weights,
                                          ggml_tensor * original, const RouterOperand & operand) {
    if (!router_geometry(weights, original, operand)) {
        throw std::invalid_argument("unsupported router right-operand geometry");
    }
    auto * input = ggml_new_tensor_1d(context, GGML_TYPE_F32, original->ne[0]);
    ggml_set_input(input);
    ggml_set_name(input, "xllama_router_private_operand");
    return input;
}

inline void set_router_operand(ggml_tensor * input, const RouterOperand & operand) {
    if (!input || !input->buffer || input->type != GGML_TYPE_F32 ||
        ggml_nelements(input) != static_cast<int64_t>(operand.count) || input->view_src ||
        !operand.elements) {
        throw std::invalid_argument("router right operand was not independently allocated");
    }
    ggml_backend_tensor_set(input, operand.elements, 0, operand.count * sizeof(float));
}

} // namespace xllama::diagnostics

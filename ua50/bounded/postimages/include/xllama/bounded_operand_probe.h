// SPDX-License-Identifier: MIT
#pragma once

#include "bounded_capture.h"
#include "ggml-backend.h"
#include "ggml-capture.h"

#include <algorithm>
#include <array>
#include <vector>

namespace xllama::capture {

inline Type projection_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return Type::f32;
        case GGML_TYPE_Q4_K: return Type::q4;
        case GGML_TYPE_Q6_K: return Type::q6;
        default: return Type::none;
    }
}

// In the selected order, never a contiguous bounding range. The last-byte
// check applies to each actual stride and the whole list is checked first.
inline std::vector<size_t> selected_row_offsets(const std::vector<uint32_t>& rows,
        size_t row_count, size_t stride, size_t row_bytes, size_t extent) {
    need(!rows.empty() && rows.size() <= 8 && row_bytes && row_bytes <= stride,
         "selected row geometry");
    std::vector<size_t> result;
    result.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        need(rows[i] < row_count && std::find(rows.begin(), rows.begin() + i, rows[i]) == rows.begin() + i,
             "selected row bounds or repetition");
        const auto offset = mul(rows[i], stride);
        need(offset <= extent && row_bytes <= extent - offset, "selected row physical extent");
        result.push_back(offset);
    }
    return result;
}

// The pinned Q8_K packer leaves bsums untouched for all-zero blocks.
inline std::vector<uint16_t> q8_defined_segments(const void* f32, size_t columns) {
    need(f32 && columns && columns % 256 == 0 && columns <= 16384, "Q8 segment geometry");
    std::vector<uint16_t> sizes;
    for (size_t i = 0; i < columns; i += 256) {
        bool zero = true;
        for (size_t j = 0; j < 256; ++j) {
            float value;
            std::memcpy(&value, static_cast<const unsigned char*>(f32) + (i+j)*4, 4);
            need(std::isfinite(value), "Q8 pack input must be finite");
            zero &= value == 0.0f;
        }
        sizes.push_back(zero ? 260 : 292);
    }
    return sizes;
}

inline uint32_t copy_q8_segments(Owner& owner, const void* packed, const std::vector<uint16_t>& sizes) {
    size_t bytes = 0;
    for (auto size : sizes) bytes += size;
    const bool full = bytes == sizes.size() * width(Type::q8);
    const auto id = owner.next_id();
    owner.copy(id, full ? Type::q8 : Type::u8, full ? sizes.size() : bytes, [&](void* out, size_t) {
        if (!packed) return false;
        auto* dest = static_cast<unsigned char*>(out);
        const auto* src = static_cast<const unsigned char*>(packed);
        for (auto size : sizes) {
            std::memcpy(dest, src, size);
            dest += size;
            src += width(Type::q8);
        }
        return true;
    });
    return id;
}

struct OperandReceipt {
    enum class Path { missing, direct_f32, q8_k };
    uint32_t input = 0, weight = 0, packed = 0, output = 0;
    Path path = Path::missing;
    std::vector<uint16_t> defined_pack_bytes;
};

class ProjectionProbe {
    Owner& owner_;
    ggml_tensor* consumer_;
    const ggml_tensor *weight_, *input_;
    std::vector<uint32_t> rows_;
    std::vector<size_t> offsets_;
    size_t columns_, row_bytes_;
    Type type_;
    OperandReceipt result_;
    bool failed_ = false;

    template<class Read> uint32_t capture(Type type, size_t count, Read&& read) {
        const auto id = owner_.next_id();
        if (!owner_.copy(id, type, count, std::forward<Read>(read))) {
            failed_ = true;
        }
        if (owner_.records().back().status != Status::captured) failed_ = true;
        return id;
    }

    void before_dot(const ggml_capture_projection_event& event) {
        need(result_.path == OperandReceipt::Path::missing, "duplicate projection dot entry");
        need(consumer_->src[0] == weight_ && consumer_->src[1] == input_ &&
             weight_->data && input_->data, "projection operand identity changed");
        if (type_ == Type::f32) {
            need(event.input_type == GGML_TYPE_F32 && !event.input_data && !event.input_bytes,
                 "F32 projection unexpectedly packed");
        } else {
            need(event.input_type == GGML_TYPE_Q8_K && event.input_data &&
                 event.input_bytes == columns_ / 256 * width(Type::q8), "actual projection pack binding");
        }

        result_.input = capture(Type::f32, columns_, [&](void* out, size_t bytes) {
            std::memcpy(out, input_->data, bytes);
            return true;
        });
        const size_t elements = mul(offsets_.size(), row_bytes_) / width(type_);
        result_.weight = capture(type_, elements, [&](void* out, size_t) {
            auto* dest = static_cast<unsigned char*>(out);
            const auto* src = static_cast<const unsigned char*>(weight_->data);
            for (auto offset : offsets_) {
                std::memcpy(dest, src + offset, row_bytes_);
                dest += row_bytes_;
            }
            return true;
        });
        if (type_ == Type::f32) {
            result_.path = OperandReceipt::Path::direct_f32;
        } else {
            result_.defined_pack_bytes = q8_defined_segments(input_->data, columns_);
            result_.packed = copy_q8_segments(owner_, event.input_data, result_.defined_pack_bytes);
            if (owner_.records().back().status != Status::captured) failed_ = true;
            result_.path = OperandReceipt::Path::q8_k;
        }
    }

public:
    ProjectionProbe(Owner& owner, ggml_tensor* consumer, std::vector<uint32_t> rows)
        : owner_(owner), consumer_(consumer), weight_(consumer ? consumer->src[0] : nullptr),
          input_(consumer ? consumer->src[1] : nullptr), rows_(std::move(rows)) {
        need(consumer && consumer->op == GGML_OP_MUL_MAT && weight_ && input_ &&
             input_->type == GGML_TYPE_F32 && consumer->type == GGML_TYPE_F32 &&
             weight_->ne[0] > 0 && weight_->ne[0] <= 16384 && weight_->ne[1] > 0 &&
             weight_->ne[2] == 1 && weight_->ne[3] == 1 &&
             input_->ne[0] == weight_->ne[0] && ggml_nelements(input_) == input_->ne[0] &&
             consumer->ne[0] == weight_->ne[1] && ggml_nelements(consumer) == consumer->ne[0] &&
             ggml_is_contiguous(input_) && ggml_is_contiguous(consumer), "projection tensor geometry");
        type_ = projection_type(weight_->type);
        need(type_ != Type::none && weight_->nb[0] == width(type_), "projection weight layout");
        columns_ = size_t(weight_->ne[0]);
        const auto block = size_t(ggml_blck_size(weight_->type));
        need(block && columns_ % block == 0, "projection whole blocks");
        row_bytes_ = mul(columns_ / block, width(type_));
        offsets_ = selected_row_offsets(rows_, size_t(weight_->ne[1]), weight_->nb[1],
                                        row_bytes_, ggml_nbytes(weight_));
        need(mul(row_bytes_, rows_.size()) <= 65536, "projection raw record cap");
    }

    bool event(const ggml_capture_projection_event& event) noexcept {
        if (event.tensor != consumer_ || failed_) {
            return false;
        }
        if (event.query) {
            return true;
        }
        try {
            auto measured = owner_.instrument();
            before_dot(event);
        } catch (...) {
            failed_ = true;
        }
        return false;
    }

    void completed(const ggml_tensor* tensor) {
        need(tensor == consumer_ && !result_.output, "projection actual completion identity");
        if (result_.path == OperandReceipt::Path::missing || failed_) {
            return;
        }
        result_.output = capture(Type::f32, rows_.size(), [&](void* out, size_t) {
            auto* dest = static_cast<unsigned char*>(out);
            for (auto row : rows_) {
                ggml_backend_tensor_get(consumer_, dest, row * sizeof(float), sizeof(float));
                dest += sizeof(float);
            }
            return true;
        });
    }

    const auto& result() const { return result_; }
    bool complete() const { return !failed_ && !owner_.failed() && result_.output; }
    const auto& rows() const { return rows_; }
};

} // namespace xllama::capture

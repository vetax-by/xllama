// SPDX-License-Identifier: MIT
#pragma once

#include "bounded_capture.h"
#include "ggml-backend.h"

#include <algorithm>
#include <vector>

namespace xllama::capture {

struct KVReadSpec {
    std::vector<uint32_t> cells, channels, query_heads;
    uint32_t kv_head = 0;
    uint64_t epoch = 0;
};

struct KVReadReceipt {
    uint32_t key = 0, value = 0, probability = 0, weighted = 0;
    uint32_t cells_in_probability = 0;
    bool support_complete = false;
};

class KVReadProbe {
    Owner& owner_;
    const ggml_tensor *key_consumer_, *value_consumer_;
    const ggml_tensor *key_, *value_, *probability_;
    KVReadSpec spec_;
    KVReadReceipt result_;
    bool failed_ = false;

    static size_t offset(const ggml_tensor* t, const std::array<uint32_t, 4>& ix, size_t size) {
        size_t result = 0;
        for (unsigned axis = 0; axis < 4; ++axis) {
            need(t->ne[axis] > 0 && ix[axis] < size_t(t->ne[axis]), "KV actual coordinate bound");
            result = add(result, mul(ix[axis], t->nb[axis]));
        }
        const auto bytes = ggml_nbytes(t);
        need(result <= bytes && size <= bytes - result, "KV physical byte bound");
        return result;
    }

    static void validate_layout(const ggml_tensor* t, size_t width) {
        need(t->ne[3] == 1 && t->nb[0] == width, "KV single stream layout");
        std::vector<std::pair<size_t, size_t>> axes;
        for (unsigned axis = 0; axis < 3; ++axis) {
            need(t->ne[axis] > 0, "KV positive axes");
            if (t->ne[axis] > 1) {
                axes.emplace_back(t->nb[axis], t->ne[axis]);
            }
        }
        std::sort(axes.begin(), axes.end());
        for (auto [stride, count] : axes) {
            need(stride >= width, "KV overlapping read view");
            width = add(width, mul(stride, count - 1));
        }
    }

    uint32_t capture(const ggml_tensor* tensor, Type type, const std::vector<size_t>& offsets) {
        const auto id = owner_.next_id();
        if (!owner_.copy(id, type, offsets.size(), [&](void* out, size_t) {
            if (!tensor->data || !tensor->buffer) {
                return false;
            }
            auto* bytes = static_cast<unsigned char*>(out);
            for (auto at : offsets) {
                ggml_backend_tensor_get(tensor, bytes, at, width(type));
                bytes += width(type);
            }
            return true;
        })) {
            failed_ = true;
        }
        if (owner_.records().back().status != Status::captured) failed_ = true;
        return id;
    }

    static void unique_indices(const std::vector<uint32_t>& indices, size_t n) {
        need(!indices.empty() && indices.size() <= n, "KV selection cardinality");
        for (auto it = indices.begin(); it != indices.end(); ++it) {
            need(std::find(indices.begin(), it, *it) == it, "KV repeated index");
        }
    }

public:
    KVReadProbe(Owner& owner, const ggml_tensor* kq, const ggml_tensor* pv, KVReadSpec spec)
        : owner_(owner), key_consumer_(kq), value_consumer_(pv),
          key_(kq ? kq->src[0] : nullptr), value_(pv ? pv->src[0] : nullptr),
          probability_(pv ? pv->src[1] : nullptr), spec_(std::move(spec)) {
        need(kq && pv && key_ && value_ && probability_ && spec_.epoch &&
             kq->op == GGML_OP_MUL_MAT && pv->op == GGML_OP_MUL_MAT &&
             key_->type == GGML_TYPE_F16 && value_->type == GGML_TYPE_F16 &&
             probability_->type == GGML_TYPE_F32 && pv->type == GGML_TYPE_F32 &&
             probability_->ne[0] == value_->ne[0] && key_->ne[1] == value_->ne[0] &&
             key_->ne[0] == value_->ne[1] && key_->ne[2] == value_->ne[2] &&
             probability_->ne[1] == 1 && pv->ne[1] == 1 && pv->ne[0] == value_->ne[1] &&
             pv->ne[2] == probability_->ne[2] && value_->ne[0] <= 512 && value_->ne[2] > 0 &&
             pv->ne[2] % value_->ne[2] == 0, "KV nonflash single-token GQA geometry");
        validate_layout(key_, 2);
        validate_layout(value_, 2);
        validate_layout(probability_, 4);
        validate_layout(pv, 4);
        unique_indices(spec_.cells, 32);
        unique_indices(spec_.channels, 32);
        unique_indices(spec_.query_heads, 16);
        for (auto head : spec_.query_heads) {
            need(head < uint64_t(pv->ne[2]) && head / (pv->ne[2] / value_->ne[2]) == spec_.kv_head,
                 "KV query-to-storage head mapping");
        }
        for (auto cell : spec_.cells) {
            for (auto channel : spec_.channels) {
                offset(key_, {channel, cell, spec_.kv_head, 0}, 2);
                offset(value_, {cell, channel, spec_.kv_head, 0}, 2);
            }
        }
    }

    void before_read(const ggml_tensor* consumer, uint64_t epoch) {
        need(epoch == spec_.epoch, "KV storage epoch changed");
        need(key_consumer_->src[0] == key_ && value_consumer_->src[0] == value_ &&
             value_consumer_->src[1] == probability_, "KV consumer operand binding changed");
        std::vector<size_t> offsets;
        if (consumer == key_consumer_) {
            need(!result_.key, "KV duplicate K read");
            for (auto cell : spec_.cells) {
                for (auto channel : spec_.channels) {
                    offsets.push_back(offset(key_, {channel, cell, spec_.kv_head, 0}, 2));
                }
            }
            result_.key = capture(key_, Type::f16, offsets);
        } else {
            need(consumer == value_consumer_ && !result_.value && result_.key, "KV actual V read order");
            for (auto cell : spec_.cells) {
                for (auto channel : spec_.channels) {
                    offsets.push_back(offset(value_, {cell, channel, spec_.kv_head, 0}, 2));
                }
            }
            result_.value = capture(value_, Type::f16, offsets);
            offsets.clear();
            result_.cells_in_probability = uint32_t(probability_->ne[0]);
            for (auto head : spec_.query_heads) {
                for (uint32_t cell = 0; cell < result_.cells_in_probability; ++cell) {
                    offsets.push_back(offset(probability_, {cell, 0, head, 0}, 4));
                }
            }
            result_.probability = capture(probability_, Type::f32, offsets);
            if (!failed_) {
                result_.support_complete = true;
                const auto& record = owner_.records().back();
                const auto* bytes = owner_.raw().data() + record.offset;
                for (size_t i = 0; i < offsets.size(); ++i) {
                    float p;
                    std::memcpy(&p, bytes + i * sizeof(float), sizeof(float));
                    const auto cell = i % result_.cells_in_probability;
                    if (!std::isfinite(p) || p < 0.0f || p > 1.0f ||
                        (p != 0.0f && std::find(spec_.cells.begin(), spec_.cells.end(), cell) == spec_.cells.end())) {
                        result_.support_complete = false;
                    }
                }
            }
        }
    }

    void completed(const ggml_tensor* consumer, uint64_t epoch) {
        need(consumer == value_consumer_ && epoch == spec_.epoch && result_.probability &&
             !result_.weighted, "KV weighted output binding");
        std::vector<size_t> offsets;
        for (auto head : spec_.query_heads) {
            for (auto channel : spec_.channels) {
                offsets.push_back(offset(consumer, {channel, 0, head, 0}, 4));
            }
        }
        result_.weighted = capture(consumer, Type::f32, offsets);
    }

    bool complete() const { return !failed_ && !owner_.failed() && result_.weighted && result_.support_complete; }
    const auto& result() const { return result_; }
};

} // namespace xllama::capture

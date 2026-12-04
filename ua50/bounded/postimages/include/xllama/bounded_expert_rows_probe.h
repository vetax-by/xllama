// SPDX-License-Identifier: MIT
#pragma once

#include "bounded_operand_probe.h"
#include "ua50/dispatch_observer.h"

namespace xllama::capture {

struct ExpertRowsSpec {
    uint32_t position, token, role, expert, slot;
    std::vector<uint32_t> rows;
};

struct ExpertRowsReceipt {
    uint32_t phase = 0, input = 0, q8 = 0, weight = 0, output = 0, pre = 0;
    uint64_t acquire = 0, input_ready = 0, release = 0;
    std::vector<uint16_t> defined_pack_bytes;
};

class ExpertRowsProbe final : public ua50::DispatchObserver {
    Owner& owner_;
    ExpertRowsSpec selected_;
    ExpertRowsReceipt current_;
    std::vector<ExpertRowsReceipt> receipts_;
    const unsigned char* held_ = nullptr;
    const ggml_tensor* consumer_ = nullptr;
    using Note=std::function<void(uint32_t,const ggml_tensor*,const ggml_tensor*,const char*,const char*)>;
    Note note_;
    void note(uint32_t id,const ggml_tensor* source,const char* kind,const char* semantic) {
        if (note_) note_(id,source,consumer_,kind,semantic);
    }
    size_t row_bytes_ = 0, columns_ = 0, outputs_ = 0;
    std::vector<size_t> offsets_;
    Type quant_ = Type::none;
    uint32_t phase_ = 0;
    bool frame_ = false;
    bool failed_ = false;

    template<class Copy> uint32_t capture(Type type, size_t count, Copy&& copy) {
        auto id = owner_.next_id();
        if (!owner_.copy(id, type, count, std::forward<Copy>(copy))) {
            failed_ = true;
        }
        if (owner_.records().back().status != Status::captured) failed_ = true;
        return id;
    }

    uint32_t result(const float* values, size_t count) {
        need(held_ && current_.input && values && count == outputs_, "expert rows actual output");
        return capture(Type::f32, selected_.rows.size(), [&](void* dst, size_t) {
            auto* out = static_cast<unsigned char*>(dst);
            for (auto row : selected_.rows) {
                std::memcpy(out, values + row, sizeof(float));
                out += sizeof(float);
            }
            return true;
        });
    }

public:
    ExpertRowsProbe(Owner& owner, ExpertRowsSpec selected, Note note={})
        : owner_(owner), selected_(std::move(selected)), note_(std::move(note)) {
        need(selected_.slot < 4 && selected_.expert < 64 && selected_.role < 114, "expert row selection");
        selected_row_offsets(selected_.rows, selected_.role % 3 == 1 ? 2048 : 1536,
                             1, 1, 2048);
        receipts_.reserve(2);
    }

    void frame(uint32_t phase, uint32_t position, int32_t token) noexcept override {
        if (held_ || (phase != 1 && phase != 2)) {
            failed_ = true;
        }
        phase_ = phase;
        frame_ = selected_.position == position && token >= 0 && selected_.token == uint32_t(token);
    }

    void acquired(const ua50::Tensor& d, uint32_t expert, const unsigned char* data,
                  size_t bytes) noexcept override {
        if (!frame_ || d.id != selected_.role || expert != selected_.expert || failed_) {
            return;
        }
        try {
            auto measured = owner_.instrument();
            need(!held_ && (receipts_.empty() || receipts_.back().phase < phase_) &&
                 receipts_.size() < 2 && data && d.nb02 == bytes, "expert row lease bounds");
            quant_ = d.quant == ua50::Quant::q4_k ? Type::q4 : Type::q6;
            need((d.quant == ua50::Quant::q4_k || d.quant == ua50::Quant::q6_k) &&
                 (quant_ != Type::q6 || d.id % 3 == 1) && d.columns % 256 == 0 &&
                 d.columns == (d.id % 3 == 1 ? 1536u : 2048u) &&
                 d.rows == (d.id % 3 == 1 ? 2048u : 1536u), "expert row registered dimensions");
            columns_ = d.columns;
            outputs_ = d.rows;
            row_bytes_ = mul(d.columns / 256, width(quant_));
            offsets_ = selected_row_offsets(selected_.rows, d.rows, d.nb01, row_bytes_, bytes);
            held_ = data;
            current_ = {};
            current_.phase = phase_;
            current_.acquire = owner_.next_sequence();
        } catch (...) {
            failed_ = true;
        }
    }

    void binding(const ggml_tensor* w, const ggml_tensor* x, const ggml_tensor* dst) noexcept override {
        if (!held_) {
            return;
        }
        if (!w || !x || !dst || dst->op != GGML_OP_MUL_MAT_ID || dst->src[0] != w ||
            dst->src[1] != x || projection_type(w->type) != quant_ ||
            w->ne[0] != int64_t(columns_) || w->ne[1] != int64_t(outputs_) ||
            x->type != GGML_TYPE_F32) {
            failed_ = true;
            return;
        }
        consumer_ = dst;
    }

    void input(uint32_t slot, uint32_t row, const float* f32, size_t columns,
               const unsigned char* q8, size_t bytes) noexcept override {
        if (!held_ || slot != selected_.slot || row != 0 || failed_) {
            return;
        }
        try {
            auto measured = owner_.instrument();
            need(consumer_ && !current_.input && f32 && columns == columns_ &&
                 q8 && bytes == columns / 256 * width(Type::q8), "expert rows actual pack binding");
            current_.input = capture(Type::f32, columns, [&](void* dst, size_t n) {
                std::memcpy(dst, f32, n);
                return true;
            });
            note(current_.input,consumer_->src[1],"COMPLETED_PRODUCER","operand.expert.input");
            current_.defined_pack_bytes = q8_defined_segments(f32, columns);
            current_.q8 = copy_q8_segments(owner_, q8, current_.defined_pack_bytes);
            if (owner_.records().back().status != Status::captured) failed_ = true;
            note(current_.q8,consumer_->src[1],"COMPLETED_PRODUCER","operand.expert.q8");
            current_.weight = capture(quant_, mul(row_bytes_, offsets_.size()) / width(quant_),
                    [&](void* dst, size_t) {
                auto* out = static_cast<unsigned char*>(dst);
                for (auto offset : offsets_) {
                    std::memcpy(out, held_ + offset, row_bytes_);
                    out += row_bytes_;
                }
                return true;
            });
            note(current_.weight,consumer_->src[0],"COMPLETED_PRODUCER","operand.expert.weight");
            current_.input_ready = owner_.next_sequence();
        } catch (...) {
            failed_ = true;
        }
    }

    void cpu_output(uint32_t slot, uint32_t row, const float* values, size_t count) noexcept override {
        if (!held_ || !current_.input || slot != selected_.slot || row != 0 || failed_) {
            return;
        }
        try {
            need(phase_ == 1 && !current_.output, "expert rows duplicate CPU output");
            current_.output = result(values, count);
            note(current_.output,consumer_,phase_==1?"AFTER_COMPUTE":"POST_PUBLICATION","operand.expert.output");
        } catch (...) {
            failed_ = true;
        }
    }

    void pre_publish(const float* values, size_t count, bool terminal) noexcept override {
        if (!held_ || !current_.input || failed_) {
            return;
        }
        try {
            need(phase_ == 2 && terminal && !current_.pre, "expert rows pending/duplicate publication");
            current_.pre = result(values, count);
            note(current_.pre,consumer_,"AFTER_COMPUTE","operand.expert.pre");
        } catch (...) {
            failed_ = true;
        }
    }

    void post_publish(const float* values, size_t count) noexcept override {
        if (!held_ || !current_.input || failed_) {
            return;
        }
        try {
            need(phase_ == 2 && current_.pre && !current_.output, "expert rows publication chronology");
            current_.output = result(values, count);
            note(current_.output,consumer_,phase_==1?"AFTER_COMPUTE":"POST_PUBLICATION","operand.expert.output");
        } catch (...) {
            failed_ = true;
        }
    }

    void released() noexcept override {
        if (!held_) {
            return;
        }
        if (!failed_) {
            try {
                need(current_.output && current_.input_ready, "expert rows missing result");
                current_.release = owner_.next_sequence();
                receipts_.push_back(current_);
            } catch (...) {
                failed_ = true;
            }
        }
        held_ = nullptr;
        consumer_ = nullptr;
    }

    void owner_drained() noexcept override {
        if (held_) failed_ = true;
        held_=nullptr;
        consumer_=nullptr;
    }
    void unavailable(const char*) noexcept override { failed_ = true; }
    bool failed() const { return failed_; }
    bool complete() const { return !held_ && !failed_ && !owner_.failed() && receipts_.size() == 2; }
    const auto& receipts() const { return receipts_; }
};

} // namespace xllama::capture

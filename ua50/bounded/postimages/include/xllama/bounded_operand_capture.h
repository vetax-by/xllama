// SPDX-License-Identifier: MIT
#pragma once
#include "bounded_operand_mailbox.h"
#include "bounded_expert_rows_probe.h"
#include "bounded_kv_read_probe.h"

namespace xllama::capture {

struct OperandGroup {
    uint32_t id=0, position=0, token=0, layer=0, occurrence=0;
    std::string arm, point;
    bool complete=false;
    uint64_t epoch=0;
    std::vector<uint32_t> rows, cells, channels, heads, records;
    std::vector<uint16_t> pack;
    Source key_consumer;
    std::vector<uint32_t> key_dependencies;
    uint32_t kv_head=0, extent=0, expert=0, role=0;

    std::string json() const {
        return "{\"id\":"+std::to_string(id)+",\"kind\":\"OPERAND_CAPTURE\",\"arm\":"+quote(arm)
            +",\"point\":"+quote(point)+",\"position\":"+std::to_string(position)
            +",\"token\":"+std::to_string(token)+",\"layer\":"+std::to_string(layer)
            +",\"occurrence\":"+std::to_string(occurrence)+",\"complete\":"+(complete?"true":"false")
            +",\"epoch\":"+std::to_string(epoch)+",\"rows\":"+numbers(rows)+",\"cells\":"+numbers(cells)
            +",\"channels\":"+numbers(channels)+",\"query_heads\":"+numbers(heads)
            +",\"kv_head\":"+std::to_string(kv_head)+",\"extent\":"+std::to_string(extent)
            +",\"expert\":"+std::to_string(expert)+",\"role\":"+std::to_string(role)
            +",\"records\":"+numbers(records)+",\"defined_pack_bytes\":"+numbers(pack)
            +",\"key_consumer\":"+(point=="KV"?"{\"source\":"+source_json(key_consumer)
                +",\"dependency_ids\":"+numbers(key_dependencies)+"}":"null")+"}";
    }
};

class OperandCapture {
    std::shared_ptr<const OperandConfig> config_;
    const LocalOperandPlan& plan_;
    Owner& owner_;
    std::vector<float> replacement_;
    std::shared_ptr<ExpertRowsProbe> expert_;
    uint32_t arm_=0, position_=0, token_=0;
    uint64_t epoch_=0, graph_=0;
    bool failed_=false, used_=false, frame_active_=false;

    struct Projection {
        ggml_tensor* tensor=nullptr;
        std::unique_ptr<ProjectionProbe> probe;
    };
    std::array<Projection,3> projections_;
    ggml_tensor *kq_=nullptr,*pv_=nullptr;
    Source key_consumer_;
    std::vector<uint32_t> key_dependencies_;
    std::unique_ptr<KVReadProbe> kv_;
    std::array<ggml_tensor*,4> router_{};
    std::array<uint32_t,5> router_records_{};
    std::vector<Metadata> metadata_;
    std::vector<OperandGroup> groups_;

    uint32_t node(const ggml_tensor* t) { return owner_.register_node(t,epoch_,graph_); }

    Source source(const ggml_tensor* tensor) {
        Source desc;
        desc.node=node(tensor);desc.op=tensor->op;desc.type=tensor->type;
        desc.view=tensor->view_offs;desc.context=epoch_;desc.graph=graph_;
        for (int i=0;i<4;++i) {desc.ne[i]=tensor->ne[i];desc.nb[i]=tensor->nb[i];}
        return desc;
    }

    void note(uint32_t id,const ggml_tensor* tensor,const ggml_tensor* consumer,uint32_t layer,
              const char* kind,const char* semantic) {
        if (!id) return;
        const auto& record=owner_.records().at(id-1);
        need(record.id==id && tensor,"operand metadata source");
        Metadata m;
        m.record_id=id; m.semantic=semantic; m.arm=arm_==1?"CPU":"HYBRID";
        m.position=position_; m.token=token_; m.layer=layer;
        m.source=source(tensor);
        if (record.type!=Type::none) m.shape={record.elements};
        m.event.kind=kind; m.event.sequence=owner_.next_sequence(); m.event.producer=m.source.node;
        m.event.consumer=consumer?node(consumer):0;
        const auto* deps=consumer?consumer:tensor;
        for(const auto* src:deps->src) if(src) m.event.deps.push_back(node(src));
        metadata_.push_back(std::move(m));
    }

    uint32_t router_copy(ggml_tensor* t, ggml_tensor* consumer, size_t count, Type type,
                         const char* kind,const char* name) {
        need(t && t->type==(type==Type::i32?GGML_TYPE_I32:GGML_TYPE_F32) &&
             ggml_nelements(t)==int64_t(count) && ggml_is_contiguous(t), "router observed geometry");
        auto id=owner_.next_id();
        owner_.copy(id,type,count,[&](void* out,size_t n){
            if(!t->data || (!t->buffer && !t->view_src)) return false;
            ggml_backend_tensor_get(t,out,0,n);
            return true;
        });
        note(id,t,consumer,plan_.router.layer,kind,name);
        return id;
    }

    OperandGroup group(const char* point,uint32_t layer) const {
        OperandGroup row;
        row.point=point; row.layer=layer; row.arm=arm_==1?"CPU":"HYBRID";
        row.position=position_; row.token=token_; row.epoch=epoch_;
        return row;
    }

    void projection_note(size_t i) {
        auto& binding=projections_[i];
        auto* t=binding.tensor;
        const auto& p=plan_.projections[i];
        const auto& r=binding.probe->result();
        note(r.input,t->src[1],t,p.layer,"READY_BEFORE_READ","operand.projection.input");
        note(r.weight,t->src[0],t,p.layer,"READY_BEFORE_READ","operand.projection.weight");
        note(r.packed,t->src[1],t,p.layer,"COMPLETED_PRODUCER","operand.projection.pack");
    }

    void projection_complete(size_t i) {
        auto& binding=projections_[i];
        const auto& p=plan_.projections[i];
        binding.probe->completed(binding.tensor);
        const auto& r=binding.probe->result();
        note(r.output,binding.tensor,nullptr,p.layer,"AFTER_COMPUTE","operand.projection.output");
        auto row=group(p.point.c_str(),p.layer);
        row.rows=p.rows; row.pack=r.defined_pack_bytes;
        row.records={r.input,r.weight,r.packed,r.output};
        row.complete=binding.probe->complete() && (p.packed==(r.packed!=0));
        groups_.push_back(std::move(row));
    }

    void register_tensor(const ggml_capture_event& e) {
        std::string_view label=e.semantic;
        for(size_t i=0;i<plan_.projections.size();++i) {
            const auto& p=plan_.projections[i];
            if (e.layer!=int32_t(p.layer) || position_!=p.position || token_!=p.token) continue;
            const char* point=p.point=="V"?"@capture.lfm2.V_projection":
                p.point=="router"?"ffn_moe_logits":"model.layers.{}.self_attn.out_proj";
            if (label!=point) continue;
            auto& binding=projections_[i];
            if (binding.tensor==e.tensor) continue;
            need(!binding.tensor && e.tensor->op==GGML_OP_MUL_MAT && e.tensor->src[0] &&
                 e.tensor->src[0]->ne[0]==p.columns && e.tensor->ne[0]==p.outputs,
                 "projection selected consumer");
            binding.tensor=e.tensor;
            binding.probe=std::make_unique<ProjectionProbe>(owner_,e.tensor,p.rows);
        }
        if (!plan_.router_only && e.layer==int32_t(plan_.kv_layer) && position_==plan_.kv_position && token_==plan_.kv_token) {
            if(label=="@capture.kv.K.read") {
                need(!kq_ || kq_==e.tensor,"duplicate selected KQ");
                kq_=e.tensor;
            }
            if(label=="@capture.kv.V.read") {
                need(!pv_ || pv_==e.tensor,"duplicate selected weighted V");
                pv_=e.tensor;
            }
            if(kq_ && pv_ && !kv_) {
                need(pv_->src[1] && pv_->src[1]->ne[0]==plan_.kv_extent,"KV approved extent");
                kv_=std::make_unique<KVReadProbe>(owner_,kq_,pv_,KVReadSpec{
                    plan_.cells,plan_.channels,plan_.query_heads,plan_.kv_head,epoch_});
            }
        }
        if (!(diagnostics::RouterAddress{e.layer,int32_t(position_),int32_t(token_),0}==plan_.router)) return;
        const std::array<const char*,4> names{"ffn_moe_logits","ffn_moe_probs_biased","ffn_moe_argsort","ffn_moe_topk"};
        for(size_t i=0;i<names.size();++i) if (label==names[i]) {
            need(!router_[i] || router_[i]==e.tensor,"router duplicate semantic endpoint");
            router_[i]=e.tensor;
        }
    }

public:
    OperandCapture(std::shared_ptr<const OperandConfig> c, Owner& owner, std::vector<float> vector)
        : config_(std::move(c)),plan_(config_->plan),owner_(owner),replacement_(std::move(vector)) {
        need(replacement_.size()==(config_->substituted?plan_.router_columns:0),"admitted vector extent");
        metadata_.reserve(plan_.limits.records);
        groups_.reserve(12);
        if (!plan_.router_only) expert_=std::make_shared<ExpertRowsProbe>(owner_,ExpertRowsSpec{plan_.expert_position,
            plan_.expert_token,3*(plan_.expert_layer-2)+1,plan_.expert_id,0,plan_.expert_rows},
            [this](uint32_t id,const ggml_tensor* t,const ggml_tensor* consumer,const char* kind,const char* semantic){
                note(id,t,consumer,plan_.expert_layer,kind,semantic);
            });
    }

    void context(uint32_t arm) {
        arm_=arm; ++epoch_; used_=false;
        // Context creation reserves graphs before the first admitted decode.
        // The previous context's final address cannot select those callbacks.
        frame_active_=false;
    }
    void frame(uint32_t position,uint32_t token) {
        position_=position; token_=token; ++graph_; frame_active_=true;
        for (auto& b:projections_) b={};
        kv_.reset(); kq_=pv_=nullptr; router_={}; router_records_={};
        key_consumer_={};key_dependencies_.clear();
    }

    const float* replacement(int32_t layer,int32_t position,int32_t token,uint32_t occurrence,size_t* count) {
        if (!frame_active_ || config_->arm!=arm_ || !(diagnostics::RouterAddress{layer,position,token,occurrence}==plan_.router)) return nullptr;
        need(!used_ && count && !replacement_.empty(),"private operand duplicated");
        used_=true; *count=replacement_.size();
        return replacement_.data();
    }

    bool projection(const ggml_capture_projection_event& e) noexcept {
        if (!frame_active_) return false;
        try {
            for(size_t i=0;i<projections_.size();++i) {
                auto& b=projections_[i];
                if(b.probe && b.tensor==e.tensor) {
                    const bool want=b.probe->event(e);
                    if(!e.query) projection_note(i);
                    return want;
                }
            }
        } catch(...) { failed_=true; }
        return false;
    }

    bool event(const ggml_capture_event& e) noexcept {
        if (!frame_active_) return false;
        try {
            auto measured=owner_.instrument();
            if(e.semantic && e.tensor && (e.kind==GGML_CAPTURE_REGISTER||e.kind==GGML_CAPTURE_STATE_READ)) register_tensor(e);
            if(!e.tensor) return false;
            bool want=false;
            for(size_t i=0;i<projections_.size();++i) if(projections_[i].tensor==e.tensor) {
                if(e.kind==GGML_CAPTURE_COMPLETE) projection_complete(i);
                want|=e.kind==GGML_CAPTURE_WANT_AFTER;
            }
            if(kv_ && (e.tensor==kq_||e.tensor==pv_)) {
                want|=e.kind==GGML_CAPTURE_WANT_READ;
                if(e.kind==GGML_CAPTURE_READY_BEFORE_READ) {
                    kv_->before_read(e.tensor,epoch_);
                    const auto& r=kv_->result();
                    if(e.tensor==kq_) {
                        need(kq_->src[1] && kq_!=pv_,"KV selected key consumer");
                        key_consumer_=source(kq_);
                        key_dependencies_={node(kq_->src[0]),node(kq_->src[1])};
                        note(r.key,kq_->src[0],kq_,plan_.kv_layer,"READY_BEFORE_READ","operand.kv.key");
                    }
                    else {
                        note(r.value,pv_->src[0],pv_,plan_.kv_layer,"READY_BEFORE_READ","operand.kv.value");
                        note(r.probability,pv_->src[1],pv_,plan_.kv_layer,"READY_BEFORE_READ","operand.kv.probability");
                    }
                }
                if(e.kind==GGML_CAPTURE_COMPLETE && e.tensor==pv_) {
                    kv_->completed(pv_,epoch_);const auto& r=kv_->result();
                    note(r.weighted,pv_,nullptr,plan_.kv_layer,"AFTER_COMPUTE","operand.kv.weighted");
                    auto row=group("KV",plan_.kv_layer); row.cells=plan_.cells; row.channels=plan_.channels;
                    row.heads=plan_.query_heads; row.kv_head=plan_.kv_head; row.extent=r.cells_in_probability;
                    row.key_consumer=key_consumer_;row.key_dependencies=key_dependencies_;
                    row.records={r.key,r.value,r.probability,r.weighted}; row.complete=kv_->complete();
                    groups_.push_back(std::move(row));
                }
            }
            if(e.tensor==router_[0]) {
                want|=e.kind==GGML_CAPTURE_WANT_READ;
                if(e.kind==GGML_CAPTURE_READY_BEFORE_READ) {
                    need(!router_records_[0] && e.tensor->op==GGML_OP_MUL_MAT && e.tensor->src[1],"router actual right operand");
                    router_records_[0]=router_copy(e.tensor->src[1],e.tensor,plan_.router_columns,Type::f32,
                                                   "READY_BEFORE_READ","operand.router.right");
                    const bool mixed=config_->arm==arm_;
                    const auto& r=owner_.records().at(router_records_[0]-1);
                    need(used_==mixed && r.status==Status::captured &&
                         hex(r.hash)==plan_.input_hashes.at((arm_-1)*2+size_t(mixed)),
                         "actual router operand SHA");
                }
            }
            for(size_t i=0;i<router_.size();++i) if(e.tensor==router_[i]) {
                want|=e.kind==GGML_CAPTURE_WANT_AFTER;
                if(e.kind!=GGML_CAPTURE_COMPLETE) continue;
                const std::array<const char*,4> names{"operand.router.logits","operand.router.bias_scores","operand.router.rank","operand.router.top"};
                need(!router_records_[i+1],"duplicate router read");
                if(i==1) {
                    const auto* sigmoid=e.tensor->src[0];
                    need(e.tensor->op==GGML_OP_ADD && sigmoid && sigmoid->op==GGML_OP_UNARY &&
                         ggml_get_unary_op(sigmoid)==GGML_UNARY_OP_SIGMOID && sigmoid->src[0]==router_[0],
                         "router sigmoid and bias chain");
                }
                if(i==2) need(e.tensor->op==GGML_OP_ARGSORT && e.tensor->src[0]==router_[1],"router actual rank chain");
                if(i==3) need(e.tensor->view_src==router_[2],"router actual top view");
                router_records_[i+1]=router_copy(e.tensor,nullptr,i==3?plan_.top:plan_.experts,i<2?Type::f32:Type::i32,
                                                 "AFTER_COMPUTE",names[i]);
                if(i==3) {
                    auto row=group("ROUTER",plan_.router.layer);
                    row.records.assign(router_records_.begin(),router_records_.end());
                    row.complete=std::all_of(row.records.begin(),row.records.end(),[&](auto id){
                        return id && owner_.records().at(id-1).status==Status::captured;
                    });
                    groups_.push_back(std::move(row));
                }
            }
            return want;
        } catch(...) { failed_=true; return false; }
    }

    std::vector<OperandGroup> groups() const {
        auto all=groups_;
        if (!expert_) return all;
        for(const auto& e:expert_->receipts()) {
            OperandGroup row;
            row.point="EXPERT";row.arm=e.phase==1?"CPU":"HYBRID";row.epoch=e.phase;
            row.layer=plan_.expert_layer;row.position=plan_.expert_position;row.token=plan_.expert_token;
            row.expert=plan_.expert_id;row.role=3*(plan_.expert_layer-2)+1;row.rows=plan_.expert_rows;
            row.records={e.input,e.q8,e.weight,e.pre,e.output};row.pack=e.defined_pack_bytes;row.complete=true;
            all.push_back(std::move(row));
        }
        return all;
    }
    const auto& metadata() const { return metadata_; }
    std::shared_ptr<ua50::DispatchObserver> expert() const { return expert_; }
    bool failed() const { return failed_ || (expert_ && expert_->failed()); }
    bool routers_complete() const {
        unsigned arms=0;
        for (const auto& group:groups_) if (group.point=="ROUTER") {
            const unsigned bit=group.arm=="CPU"?1:2;
            if (!group.complete || (arms&bit)) return false;
            arms|=bit;
        }
        return arms==3;
    }
};

} // namespace xllama::capture

// SPDX-License-Identifier: MIT
#pragma once
#include "local_operand_plan.h"
#include "bounded_index.h"

namespace xllama::capture {

struct OperandConfig {
    LocalOperandPlan plan;
    bool substituted = false;
    uint32_t arm = 0;
    std::string encoded;
};

inline OperandConfig operand_config(const dev_run::Json& json) {
    json.keys({"plan","variant","f32le_base64"});
    OperandConfig o;
    o.plan = parse_local_operand_plan(json.at("plan"));
    const auto& variant = json.at("variant");
    const auto& data = json.at("f32le_base64");
    need(variant.type == dev_run::Json::Type::string, "operand variant type");
    if (variant.text == "OBSERVE") {
        need(data.type == dev_run::Json::Type::null, "observation must not carry an override");
    } else {
        need(variant.text == "CPU_MIXED" || variant.text == "HYBRID_MIXED", "operand variant");
        o.substituted = true;
        o.arm = variant.text == "CPU_MIXED" ? 1 : 2;
        const size_t count = o.plan.router_columns * sizeof(float);
        need(data.type == dev_run::Json::Type::string && count <= 8192 &&
             data.text.size() == 4*((count+2)/3), "operand encoded extent");
        o.encoded = data.text;
    }
    return o;
}

inline std::vector<float> admit_operand_vector(const OperandConfig& o, const Hash& hash) {
    if (!o.substituted) return {};
    const size_t count = o.plan.router_columns * sizeof(float);
    std::vector<unsigned char> raw;
    raw.reserve(count);
    auto digit = [](char v) -> unsigned {
        if (v >= 'A' && v <= 'Z') return v-'A';
        if (v >= 'a' && v <= 'z') return v-'a'+26;
        if (v >= '0' && v <= '9') return v-'0'+52;
        if (v == '+' || v == '/') return v == '+' ? 62 : 63;
        throw std::invalid_argument("operand base64 digit");
    };
    for (size_t i=0; i<o.encoded.size(); i+=4) {
        const auto* s=o.encoded.data()+i;
        const size_t left=count-raw.size();
        const unsigned a=digit(s[0]),b=digit(s[1]);
        need(left &&
             (left>2 || s[3]=='=') && (left!=1 || s[2]=='='), "operand base64 padding");
        const unsigned c=left>1?digit(s[2]):0,d=left>2?digit(s[3]):0;
        need((left!=1 || !(b&15)) && (left!=2 || !(c&3)), "operand base64 unused bits");
        raw.push_back(static_cast<unsigned char>((a<<2)|(b>>4)));
        if(left>1)raw.push_back(static_cast<unsigned char>((b<<4)|(c>>2)));
        if(left>2)raw.push_back(static_cast<unsigned char>((c<<6)|d));
    }
    const auto& pin=o.plan.input_hashes.at((o.arm-1)*2+1);
    const auto actual=hash(raw.data(),raw.size());
    need(raw.size()==count && hex(actual)==pin, "operand vector SHA mismatch");
    return diagnostics::admit_router_bytes(raw.data(),raw.size(),o.plan.router_columns,actual,hash);
}

} // namespace xllama::capture

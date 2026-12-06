// SPDX-License-Identifier: MIT
#pragma once

#include "bounded_operand_cost.h"
#include "dev_run_config.h"
#include "xllama-router-probe.h"

#include <fstream>
#include <iterator>

namespace xllama::capture {

struct LocalProjection {
    std::string point;
    uint32_t layer, position, token, columns, outputs;
    bool packed, first_zero_block;
    std::vector<uint32_t> rows;
};

struct LocalOperandPlan {
    diagnostics::RouterAddress router{};
    uint32_t router_columns = 0, experts = 0, top = 0;
    std::vector<std::string> input_hashes;
    std::vector<LocalProjection> projections;
    uint32_t kv_layer = 0, kv_position = 0, kv_token = 0, kv_extent = 0, kv_head = 0;
    std::vector<uint32_t> cells, channels, query_heads;
    uint32_t expert_layer = 0, expert_position = 0, expert_token = 0, expert_id = 0;
    std::vector<uint32_t> expert_rows;
    bool router_only = false;
    OperandCost cost;
    Limits limits;
};

inline std::vector<uint32_t> plan_indices(const dev_run::Json& value, size_t cap, uint32_t upper) {
    need(value.type == dev_run::Json::Type::array && !value.array.empty() && value.array.size() <= cap,
         "local diagnostic index list");
    std::vector<uint32_t> result;
    for (const auto& item : value.array) {
        const auto index = uint32_t(item.range(0, upper));
        need(std::find(result.begin(), result.end(), index) == result.end(), "duplicate selected index");
        result.push_back(index);
    }
    return result;
}

inline LocalOperandPlan parse_local_operand_plan(const dev_run::Json& j) {
    using Json = dev_run::Json;
    j.keys({"schema","router","projections","kv","expert","limits"});
    j.at("schema").eq("xllama-local-operand-plan-v1");
    LocalOperandPlan out;
    auto u32 = [](const Json& obj, const char* key, uint32_t lo, uint32_t hi) {
        return uint32_t(obj.at(key).range(lo, hi));
    };
    auto flag = [](const Json& obj, const char* key) {
        const auto& v = obj.at(key);
        need(v.type == Json::Type::boolean, "local plan boolean");
        return v.flag;
    };
    const auto& router = j.at("router");
    router.keys({"mode","layer","position","token","occurrence","columns","experts","top","input_sha256"});
    router.at("mode").eq("PRIVATE_ROUTER_OPERAND");
    out.router = {int32_t(u32(router,"layer",2,39)), int32_t(u32(router,"position",0,128)),
                  int32_t(u32(router,"token",0,127999)), u32(router,"occurrence",0,0)};
    out.router_columns = u32(router,"columns",1,16384);
    out.experts = u32(router,"experts",1,64);
    out.top = u32(router,"top",1,out.experts);
    const auto& hashes = router.at("input_sha256");
    need(hashes.type == Json::Type::array && hashes.array.size() == 4, "four local router variant hashes");
    for (const auto& hash : hashes.array) {
        need(hash.type == Json::Type::string && dev_run::hex(hash.text,64), "local router variant SHA");
        out.input_hashes.push_back(hash.text);
    }
    out.cost.router(out.router_columns, out.experts, out.top, hashes.array.size());

    const auto& projections = j.at("projections");
    need(projections.type == Json::Type::array, "local projection list");
    out.router_only = projections.array.empty();
    need(out.router_only
            ? j.at("kv").type == Json::Type::null && j.at("expert").type == Json::Type::null
            : projections.array.size() == 3,
         "router-only or full operand selection");
    for (const auto& value : projections.array) {
        value.keys({"point","layer","position","token","columns","outputs","packed","first_zero_block","rows"});
        LocalProjection p{};
        p.point = value.at("point").text;
        need(p.point == "V" || p.point == "attention-output" || p.point == "router", "local projection endpoint");
        for (const auto& prev : out.projections) {
            need(prev.point != p.point, "duplicate local projection endpoint");
        }
        p.layer = u32(value,"layer",0,39);
        p.position = u32(value,"position",0,128);
        p.token = u32(value,"token",0,127999);
        p.columns = u32(value,"columns",1,16384);
        p.outputs = u32(value,"outputs",1,128000);
        p.rows = plan_indices(value.at("rows"), 8, p.outputs-1);
        p.packed = flag(value,"packed");
        p.first_zero_block = flag(value,"first_zero_block");
        need(!p.first_zero_block || p.packed, "zero pack block requires packing");
        need(p.packed == (p.point != "router"), "local projection path mismatch");
        out.cost.projection(p.columns,p.rows.size(),p.packed);
        out.projections.push_back(std::move(p));
    }
    if (!out.router_only) {
        const auto& kv = j.at("kv");
        kv.keys({"layer","position","token","extent","kv_head","cells","channels","query_heads"});
        out.kv_layer = u32(kv,"layer",0,39);
        out.kv_position = u32(kv,"position",0,128);
        out.kv_token = u32(kv,"token",0,127999);
        out.kv_extent = u32(kv,"extent",1,512);
        out.kv_head = u32(kv,"kv_head",0,7);
        out.cells = plan_indices(kv.at("cells"),32,out.kv_extent-1);
        out.channels = plan_indices(kv.at("channels"),32,63);
        out.query_heads = plan_indices(kv.at("query_heads"),16,31);
        for (auto head : out.query_heads) {
            need(head/4 == out.kv_head, "local KV GQA head");
        }
        out.cost.kv(out.cells.size(),out.channels.size(),out.query_heads.size(),out.kv_extent);
        const auto& expert = j.at("expert");
        expert.keys({"layer","position","token","expert","role","rows"});
        expert.at("role").eq("down");
        out.expert_layer = u32(expert,"layer",2,39);
        out.expert_position = u32(expert,"position",0,128);
        out.expert_token = u32(expert,"token",0,127999);
        out.expert_id = u32(expert,"expert",0,63);
        out.expert_rows = plan_indices(expert.at("rows"),8,2047);
        out.cost.expert(1536,out.expert_rows.size());
    }

    const auto& l = j.at("limits");
    l.keys({"records","raw","bundle","index","owner","work","time_ms"});
    out.limits = {u32(l,"records",1,64), u32(l,"raw",1,1048576), u32(l,"bundle",248,1081344),
                  u32(l,"index",4096,262144),u32(l,"owner",1048576,16777216),
                  u32(l,"work",1,120000000), u32(l,"time_ms",1,120000)};
    out.cost.admit(out.limits);
    return out;
}

inline LocalOperandPlan parse_local_operand_plan(const std::string& raw) {
    return parse_local_operand_plan(dev_run::Parser(raw).parse(4096));
}

inline LocalOperandPlan load_local_operand_plan(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    need(bool(stream), "local profile open");
    char data[4097];
    stream.read(data, sizeof(data));
    need(stream.eof() && stream.gcount() > 0 && stream.gcount() <= 4096, "local profile extent");
    return parse_local_operand_plan(std::string(data, size_t(stream.gcount())));
}

} // namespace xllama::capture

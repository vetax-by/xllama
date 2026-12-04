// SPDX-License-Identifier: MIT
#pragma once

#include "bounded_capture.h"

namespace xllama::capture {

// Declaration used before allocating inputs or borrowing any backend buffer.
// Existing capture limits still apply to the actual execution's single Owner.
struct OperandCost {
    size_t records = 0, raw = 0, private_inputs = 0, index = 0, work = 0;
    size_t weight_bytes = 0, weight_rows = 0, weight_spans = 0;
    void weights(size_t rows, size_t bytes) {
        weight_rows = add(weight_rows, rows);
        weight_bytes = add(weight_bytes, bytes);
        weight_spans = add(weight_spans, 2);
    }
    void add_records(size_t count, size_t bytes) {
        records = add(records, count);
        raw = add(raw, bytes);
        // A bounded descriptor and a raw copy/finite scan/hash plus index copies.
        index = add(index, mul(count, 3072));
        work = add(work, add(mul(bytes, 3), mul(count, 6144)));
    }
    void router(size_t columns, size_t experts, size_t top, size_t variants) {
        need(columns && columns <= 16384 && experts && experts <= 64 && top && top <= experts &&
             variants && variants <= 4, "router declared geometry");
        private_inputs = add(private_inputs, mul(mul(columns, variants), 12));
        add_records(mul(variants, 6), mul(variants, add(mul(columns, 8), add(mul(experts, 12), mul(top, 4)))));
        work = add(work, mul(variants, mul(2, mul(columns, experts))));
    }
    void projection(size_t columns, size_t rows, bool packed) {
        need(columns && columns <= 16384 && rows && rows <= 8 &&
             (!packed || columns % 256 == 0), "projection declared geometry");
        // Q6_K is the larger quantized layout. A projection has one input
        // record, one row payload, and one output (and optionally the pack).
        const size_t weight = packed ? mul(columns/256, 210) : mul(columns, 4);
        need(mul(rows, weight) <= 65536, "projection selected record too large");
        weights(2 * rows, 2 * mul(rows, weight));
        const size_t pack = packed ? mul(columns/256, 292) : 0;
        add_records(2 * (packed ? 4 : 3),
                    mul(2, add(add(mul(columns, 4), mul(rows, add(weight, 4))), pack)));
    }
    void kv(size_t cells, size_t channels, size_t query_heads, size_t read_extent) {
        need(cells && cells <= 32 && channels && channels <= 32 && query_heads &&
             query_heads <= 16 && cells <= read_extent && read_extent <= 512, "KV declared geometry");
        add_records(8, mul(8, add(add(mul(cells, channels), mul(query_heads, read_extent)),
                                  mul(query_heads, channels))));
    }
    void expert(size_t columns, size_t rows) {
        need(columns && columns <= 2048 && columns % 256 == 0 && rows && rows <= 8, "expert declared geometry");
        const size_t block = columns / 256;
        weights(2 * rows, 2 * mul(mul(block, rows), 210));
        add_records(9, add(mul(2, add(add(mul(columns, 4), mul(block, 292)),
                                         mul(mul(block, rows), 210))), mul(rows, 12)));
    }
    size_t bundle() const { return add(add(96 + 56, mul(records, 96)), raw); }
    size_t memory() const {
        return add(add(owner_static_reserve_bytes + metadata_reserve_bytes, private_inputs),
                   add(add(raw, bundle()), add(index, mul(records, record_reserve_bytes))));
    }
    void admit(const Limits& limits) const {
        need(weight_bytes <= 262144 && weight_rows <= 16 && weight_spans <= 8, "joint selected weight budget");
        need(records <= limits.records && raw <= limits.raw && bundle() <= limits.bundle &&
             index <= limits.index && memory() <= limits.owner && work <= limits.work &&
             limits.time_ms > 0 && limits.time_ms <= 120000, "joint operand diagnosis budget");
    }
};

} // namespace xllama::capture

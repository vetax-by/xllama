// SPDX-License-Identifier: MIT
#pragma once
#include <memory>
#include <thread>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xllama::uwp {
using Clock = std::chrono::steady_clock;
struct StoppedRead : std::runtime_error {
    StoppedRead() : std::runtime_error("staged read cancelled") {}
};
enum class Cause { none, stopped, deadline, io, short_read, identity, protocol };
// Pending + error means completion is UNKNOWN: cancel and keep polling, never free.
struct IoResult { bool terminal; size_t bytes; uint32_t error; bool aborted=false; };
struct Ledger {
    uint64_t submissions=0, terminal_operations=0, terminal_bytes=0;
    uint64_t polls=0, cancellations=0, commits=0;
    uint64_t committed_bytes=0, terminal_wait_ns=0, stage_capacity=0, stage_high_water=0;
    uint32_t first_native_error=0;
};

// Backend start/poll/cancel/identity must be noexcept. A pending operation must
// keep its own stage and backend until the kernel confirms completion.
// A caller receiving unresolved I/O must quarantine the owner and call
// drain_to_terminal() in bounded slices. No caller storage is lent to the OS.
// This is the algorithm used by the Windows adapter, also exercised with fake I/O.
template<class Backend, class Timer=Clock> class StagedReaderCore {
    static size_t checked_stage(size_t bytes) {
        if(!bytes || bytes>4u*1024u*1024u) throw std::invalid_argument("bounded stage");
        return bytes;
    }
    struct Operation {
        Backend backend;
        std::vector<unsigned char> stage;
        // Last line of defence if a caller destroys a quarantined reader:
        // never run the OVERLAPPED/event/stage destructors while still live.
        std::shared_ptr<Operation> pin;
        Operation(Backend b,size_t n):backend(std::move(b)),stage(n){}
    };
    std::shared_ptr<Operation> op_;
    Clock::time_point submitted_{};
    static constexpr auto grace=std::chrono::milliseconds(250);
    IoResult poll_once() noexcept {
        ++ledger_.polls;
        auto start=Clock::now();
        auto r=op_->backend.poll(25);
        if (!r.terminal) std::this_thread::sleep_until(start+std::chrono::milliseconds(10));
        return r;
    }
    void complete(IoResult r) noexcept {
        op_->pin.reset();
        ++ledger_.terminal_operations;
        ledger_.terminal_bytes+=r.bytes;
        ledger_.terminal_wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
            Timer::now()-submitted_).count();
        if(r.error && !ledger_.first_native_error) ledger_.first_native_error=r.error;
    }
    const uint64_t file_bytes_;
    Clock::time_point deadline_;
    std::atomic<uint64_t> stops_{0};
    uint64_t acknowledged_=0;
    std::mutex read_mutex_;
    Cause cause_=Cause::none;
    Ledger ledger_{};
    void latch(Cause cause) noexcept { if (cause_==Cause::none || cause_==Cause::stopped) cause_=cause; }
    void check_stop() noexcept {
        if (stops_.load(std::memory_order_acquire)!=acknowledged_) latch(Cause::stopped);
        if (Timer::now()>=deadline_) latch(Cause::deadline);
    }
    [[noreturn]] void fail() const {
        if(cause_==Cause::stopped) throw StoppedRead();
        throw std::runtime_error("UWP staged Reader failed; session invalid");
    }
public:
    StagedReaderCore(Backend backend, uint64_t file_bytes, size_t stage_bytes,
                     Clock::time_point deadline)
        :op_(std::make_shared<Operation>(std::move(backend),checked_stage(stage_bytes))),file_bytes_(file_bytes),deadline_(deadline) {
        if (!file_bytes || !stage_bytes || stage_bytes>4u*1024u*1024u || deadline<=Timer::now())
            throw std::invalid_argument("bounded Reader size/deadline");
        ledger_.stage_capacity=stage_bytes;
    }
    StagedReaderCore(const StagedReaderCore&)=delete;
    StagedReaderCore& operator=(const StagedReaderCore&)=delete;
    void request_stop() noexcept { stops_.fetch_add(1,std::memory_order_release); }
    bool drain_to_terminal() noexcept {
        request_stop();
        std::unique_lock<std::mutex> lock(read_mutex_,std::try_to_lock);
        if(!lock) return false;
        if(!op_->pin) return true;
        auto r=poll_once();
        if(r.terminal) complete(r);
        return r.terminal;
    }
    bool renew(Clock::time_point deadline) noexcept {
        std::unique_lock<std::mutex> lock(read_mutex_,std::try_to_lock);
        if(!lock || op_->pin || (cause_!=Cause::none && cause_!=Cause::stopped) ||
           deadline<=Timer::now()) return false;
        // Linearize reset before identity I/O. A concurrent Stop must win.
        const auto prior=stops_.load(std::memory_order_acquire);
        if(!op_->backend.identity()) {latch(Cause::identity);return false;}
        deadline_=deadline;
        cause_=Cause::none;
        acknowledged_=prior;
        return stops_.load(std::memory_order_acquire)==prior;
    }
    // Caller may inspect only after read has returned / graph workers drained.
    const Ledger& ledger_after_drain() const noexcept { return ledger_; }
    Cause cause_after_drain() const noexcept { return cause_; }
    size_t stage_bytes() const noexcept { return op_->stage.size(); }

    size_t read(uint64_t offset, unsigned char* destination, size_t bytes) {
        std::unique_lock<std::mutex> lock(read_mutex_,std::try_to_lock);
        if (!lock.owns_lock()) throw std::logic_error("Reader coordinator must be serialized");
        check_stop();
        if (cause_!=Cause::none) fail();
        if (!destination || bytes>op_->stage.size() || offset>file_bytes_ || bytes>file_bytes_-offset)
            { latch(Cause::protocol); fail(); }
        if (!op_->backend.identity()) { latch(Cause::identity); fail(); }
        if (!bytes) return 0;
        ++ledger_.submissions;
        if(bytes>ledger_.stage_high_water) ledger_.stage_high_water=bytes;
        submitted_=Timer::now();
        op_->pin=op_;
        auto until=(Clock::time_point::max)();
        IoResult result=op_->backend.start(offset,op_->stage.data(),bytes);
        bool cancelled=false;
        while (!result.terminal) {
            if (result.error) {
                if(!ledger_.first_native_error) ledger_.first_native_error=result.error;
                latch(Cause::protocol);
            }
            check_stop();
            if (cause_!=Cause::none && !cancelled) {
                ++ledger_.cancellations;
                op_->backend.cancel(); // request only; return code is NOT completion
                cancelled=true;
                until=Timer::now()+grace;
            }
            if (Timer::now()>=until) {
                // The worker can be descheduled between a timeout and this check.
                // Query actual completion once without another wait or backoff.
                ++ledger_.polls;
                result=op_->backend.poll(0);
                if(result.terminal) break;
                if(result.error && !ledger_.first_native_error) ledger_.first_native_error=result.error;
                latch(Cause::protocol);
                fail();
            }
            result=poll_once();
        }
        complete(result);
        // ERROR_OPERATION_ABORTED is identified by the adapter. An arbitrary
        // error or short transfer racing Stop must still poison this reader.
        if (result.aborted && cancelled && cause_==Cause::stopped) fail();
        if (result.error) {
            if(!ledger_.first_native_error) ledger_.first_native_error=result.error;
            latch(Cause::io);
        }
        if (result.bytes!=bytes) latch(Cause::short_read);
        check_stop();
        if (!op_->backend.identity()) latch(Cause::identity);
        check_stop();
        if (cause_!=Cause::none) fail();
        // No partial, failed, cancelled, expired or identity-changed bytes reach caller.
        std::memcpy(destination,op_->stage.data(),bytes);
        ++ledger_.commits;
        ledger_.committed_bytes+=bytes;
        return bytes;
    }
};
} // namespace xllama::uwp

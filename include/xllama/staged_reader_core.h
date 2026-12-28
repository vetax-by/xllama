// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace xllama::staged {
using Clock = std::chrono::steady_clock;
inline constexpr size_t stage_limit = 4u * 1024u * 1024u;

// One gate is shared by the control, the reader and both held-file validators.
// Only the coordinator publishes increasing, nonzero IDs. Stop may arrive
// before renew, during identity I/O, or after a later turn was admitted.
// Never hold this lock while polling the OS or querying file identity.
class TurnGate {
    mutable std::mutex mutex_;
    uint64_t turn_;
    Clock::time_point deadline_;
    uint64_t stopped_through_ = 0;

  public:
    struct Snapshot {
        uint64_t turn;
        Clock::time_point deadline;
        bool stopped;
    };
    TurnGate(uint64_t turn, Clock::time_point deadline) : turn_(turn), deadline_(deadline) {
        if (!turn)
            throw std::invalid_argument("zero turn");
    }
    Snapshot snapshot() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return {turn_, deadline_, stopped_through_ >= turn_};
    }
    void request_stop(uint64_t id) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id > stopped_through_)
            stopped_through_ = id;
    }
    // Serialize only the bounded memory commit with Stop, never a driver call.
    template <class Timer>
    bool commit(unsigned char* dst, const unsigned char* src, size_t size) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_through_ >= turn_ || Timer::now() >= deadline_)
            return false;
        std::memcpy(dst, src, size);
        return true;
    }
    bool advance(uint64_t id, Clock::time_point deadline) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id <= turn_ || id <= stopped_through_)
            return false;
        turn_ = id;
        deadline_ = deadline;
        return true;
    }
};
struct StoppedRead : std::runtime_error {
    StoppedRead() : std::runtime_error("staged read cancelled") {}
};
enum class Cause { none, stopped, deadline, io, short_read, identity, protocol };
// Pending + error means completion is UNKNOWN: cancel and keep polling, never free.
struct IoResult {
    bool terminal;
    size_t bytes;
    uint32_t error;
    bool aborted = false;
};
struct Ledger {
    uint64_t submissions = 0, terminal_operations = 0, terminal_bytes = 0;
    uint64_t polls = 0, cancellations = 0, commits = 0;
    uint64_t committed_bytes = 0, terminal_wait_ns = 0, stage_capacity = 0, stage_high_water = 0;
    uint64_t identity_checks = 0, identity_ns = 0, cancel_terminal_ns = 0;
    uint32_t first_native_error = 0;
};

// Backend start/poll/cancel/identity must be noexcept. A pending operation must
// keep its own stage and backend until the kernel confirms completion.
// A caller receiving unresolved I/O must quarantine the owner and call
// drain_to_terminal() in bounded slices. No caller storage is lent to the OS.
// This is the algorithm used by the Windows adapter, also exercised with fake I/O.
template <class Backend, class Timer = Clock> class StagedReaderCore {
    static size_t checked_stage(size_t bytes) {
        if (!bytes || bytes > stage_limit)
            throw std::invalid_argument("bounded stage");
        return bytes;
    }
    struct Operation {
        Backend backend;
        std::vector<unsigned char> stage;
        // Last line of defence if a caller destroys a quarantined reader:
        // never run the OVERLAPPED/event/stage destructors while still live.
        // Drop BOTH control and reader before terminal and this cycle is
        // intentionally unrecoverable. The share-read file remains open and
        // blocks replacement/deletion until process exit. Keep a drain owner.
        std::shared_ptr<Operation> pin;
        Operation(Backend b, size_t n) : backend(std::move(b)), stage(n) {}
    };
    std::shared_ptr<Operation> op_;
    Clock::time_point submitted_{}, cancelled_at_{};
    bool cancelling_ = false;
    bool identity() noexcept {
        ++ledger_.identity_checks;
        auto start = Timer::now();
        const bool ok = op_->backend.identity();
        ledger_.identity_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now() - start).count();
        return ok;
    }
    static constexpr auto grace = std::chrono::milliseconds(250);
    IoResult poll_once() noexcept {
        ++ledger_.polls;
        auto start = Clock::now();
        auto r = op_->backend.poll(25);
        if (!r.terminal)
            std::this_thread::sleep_until(start + std::chrono::milliseconds(10));
        return r;
    }
    void complete(IoResult r) noexcept {
        op_->pin.reset();
        if (cancelling_) {
            ledger_.cancel_terminal_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now() - cancelled_at_)
                    .count();
            cancelling_ = false;
        }
        ++ledger_.terminal_operations;
        ledger_.terminal_bytes += r.bytes;
        ledger_.terminal_wait_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now() - submitted_).count();
        if (r.error && !ledger_.first_native_error)
            ledger_.first_native_error = r.error;
    }
    const uint64_t file_bytes_;
    const std::shared_ptr<TurnGate> gate_;
    std::mutex read_mutex_;
    Cause cause_ = Cause::none;
    Ledger ledger_{};
    void latch(Cause cause) noexcept {
        if (cause_ == Cause::none || cause_ == Cause::stopped)
            cause_ = cause;
    }
    void check_stop() noexcept {
        const auto state = gate_->snapshot();
        if (state.stopped)
            latch(Cause::stopped);
        if (Timer::now() >= state.deadline)
            latch(Cause::deadline);
    }
    [[noreturn]] void fail() const {
        if (cause_ == Cause::stopped)
            throw StoppedRead();
        throw std::runtime_error("staged Reader failed; session invalid");
    }

  public:
    StagedReaderCore(Backend backend, uint64_t file_bytes, size_t stage_bytes,
                     std::shared_ptr<TurnGate> gate)
        : op_(std::make_shared<Operation>(std::move(backend), checked_stage(stage_bytes))),
          file_bytes_(file_bytes), gate_(std::move(gate)) {
        if (!file_bytes || !gate_ || gate_->snapshot().deadline <= Timer::now())
            throw std::invalid_argument("bounded Reader size/deadline");
        ledger_.stage_capacity = stage_bytes;
    }
    StagedReaderCore(const StagedReaderCore&) = delete;
    StagedReaderCore& operator=(const StagedReaderCore&) = delete;
    void request_stop(uint64_t id) noexcept {
        gate_->request_stop(id);
    }
    // One bounded poll. A terminal operation can still have a fatal outcome.
    bool drain_to_terminal() noexcept {
        request_stop(gate_->snapshot().turn);
        std::unique_lock<std::mutex> lock(read_mutex_, std::try_to_lock);
        if (!lock)
            return false;
        if (!op_->pin)
            return true;
        auto r = poll_once();
        if (!r.terminal) {
            if (r.error) {
                if (!ledger_.first_native_error)
                    ledger_.first_native_error = r.error;
                latch(Cause::protocol);
            }
            return false;
        }
        const bool cancelled = cancelling_;
        complete(r);
        check_stop();
        // Past the grace window require an explicit zero-byte abort. A
        // successful transfer, partial failure, wait error or expiry is fatal.
        if (!cancelled || !r.aborted || !r.error || r.bytes || cause_ != Cause::stopped)
            latch(Cause::io);
        if (!identity())
            latch(Cause::identity);
        check_stop();
        return true;
    }
    bool renew(uint64_t id, Clock::time_point deadline) noexcept {
        std::unique_lock<std::mutex> lock(read_mutex_, std::try_to_lock);
        if (!lock || op_->pin || (cause_ != Cause::none && cause_ != Cause::stopped) ||
            deadline <= Timer::now() || id <= gate_->snapshot().turn)
            return false;
        if (!identity()) {
            latch(Cause::identity);
            return false;
        }
        if (deadline <= Timer::now() || !gate_->advance(id, deadline))
            return false;
        cause_ = Cause::none;
        return true;
    }
    // Caller may inspect only after read has returned / graph workers drained.
    const Ledger& ledger_after_drain() const noexcept {
        return ledger_;
    }
    Cause cause_after_drain() const noexcept {
        return cause_;
    }
    size_t stage_bytes() const noexcept {
        return op_->stage.size();
    }

    size_t read(uint64_t offset, unsigned char* destination, size_t bytes) {
        std::unique_lock<std::mutex> lock(read_mutex_, std::try_to_lock);
        if (!lock.owns_lock())
            throw std::logic_error("Reader coordinator must be serialized");
        if (op_->pin)
            throw std::logic_error("prior operation still pinned");
        check_stop();
        if (cause_ != Cause::none)
            fail();
        if (!destination || bytes > op_->stage.size() || offset > file_bytes_ ||
            bytes > file_bytes_ - offset) {
            latch(Cause::protocol);
            fail();
        }
        if (!identity()) {
            latch(Cause::identity);
            fail();
        }
        check_stop();
        if (cause_ != Cause::none)
            fail();
        if (!bytes)
            return 0;
        ++ledger_.submissions;
        if (bytes > ledger_.stage_high_water)
            ledger_.stage_high_water = bytes;
        submitted_ = Timer::now();
        op_->pin = op_;
        auto until = (Clock::time_point::max)();
        IoResult result = op_->backend.start(offset, op_->stage.data(), bytes);
        bool cancelled = false;
        while (!result.terminal) {
            if (result.error) {
                if (!ledger_.first_native_error)
                    ledger_.first_native_error = result.error;
                latch(Cause::protocol);
            }
            check_stop();
            if (cause_ != Cause::none && !cancelled) {
                ++ledger_.cancellations;
                cancelling_ = true;
                cancelled_at_ = Timer::now();
                op_->backend.cancel(); // request only; return code is NOT completion
                cancelled = true;
                until = Timer::now() + grace;
            }
            if (Timer::now() >= until) {
                // The worker can be descheduled between a timeout and this check.
                // Query actual completion once without another wait or backoff.
                ++ledger_.polls;
                result = op_->backend.poll(0);
                if (result.terminal)
                    break;
                if (result.error) {
                    if (!ledger_.first_native_error)
                        ledger_.first_native_error = result.error;
                    latch(Cause::protocol);
                }
                // Still pinned. A typed stop only describes why read returned.
                // It says nothing about completion until drain succeeds.
                fail();
            }
            result = poll_once();
        }
        complete(result);
        // ERROR_OPERATION_ABORTED is identified by the adapter. An arbitrary
        // error or short transfer racing Stop must still poison this reader.
        if (result.aborted && cancelled && cause_ == Cause::stopped && !result.bytes &&
            result.error) {
            if (!identity())
                latch(Cause::identity);
            check_stop();
            fail();
        }
        if (result.aborted)
            latch(Cause::io);
        if (result.error) {
            if (!ledger_.first_native_error)
                ledger_.first_native_error = result.error;
            latch(Cause::io);
        }
        if (result.bytes != bytes)
            latch(Cause::short_read);
        check_stop();
        if (!identity())
            latch(Cause::identity);
        check_stop();
        if (cause_ != Cause::none)
            fail();
        // No partial, failed, cancelled, expired or identity-changed bytes reach caller.
        if (!gate_->commit<Timer>(destination, op_->stage.data(), bytes)) {
            check_stop();
            fail();
        }
        ++ledger_.commits;
        ledger_.committed_bytes += bytes;
        return bytes;
    }
};
} // namespace xllama::staged

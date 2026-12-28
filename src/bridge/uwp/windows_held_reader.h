// SPDX-License-Identifier: MIT
#pragma once
#include "xllama/moe_expert_cache.h"
#include "xllama/staged_reader_core.h"
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <system_error>

namespace xllama::uwp {
using staged::Cause;
using staged::Clock;
using staged::IoResult;
using staged::Ledger;
using staged::StagedReaderCore;
using staged::StoppedRead;
using staged::TurnGate;
struct ExpectedFile {
    uint64_t bytes;
    std::string sha256;
};
// Only the initial path lookup may raise this exception. A failed second
// handle, identity check or validator must never trigger path resolution.
class MissingInput final : public std::system_error {
  public:
    using std::system_error::system_error;
};
struct ValidationResult {
    uint64_t bytes_checked;
    std::string sha256;
};
ValidationResult digest_file(FILE*, uint64_t, const std::atomic_bool&, Clock::time_point);
// Mandatory whole-held-FILE validator supplied by trusted app composition.
// A callback's claim is not cryptographic implementation/acceptance by this adapter.
using ValidateHeldFile = std::function<ValidationResult(FILE*, uint64_t)>;
struct WindowsHeldVerifiedAdmission {
    uint64_t bytes;
    std::string sha256;
    uint64_t hash_ns = 0;
    std::string identity; // file ID + volume, not pathname identity
};
class WindowsReader : public MoeExpertReader, public std::enable_shared_from_this<WindowsReader> {
  public:
    virtual void request_stop(uint64_t id) noexcept = 0;
    virtual bool drain_to_terminal() noexcept = 0;
    virtual bool renew(uint64_t id, Clock::time_point) = 0;
    virtual Ledger ledger_after_drain() const = 0;
    virtual Cause cause_after_drain() const = 0;
};
struct WindowsInputControl {
    virtual ~WindowsInputControl() = default;
    virtual void request_stop(uint64_t id) noexcept = 0;
    virtual bool drain_to_terminal() noexcept = 0;
    virtual bool renew(uint64_t id, Clock::time_point) = 0;
};
// Reader and control own the same core independently. The core pins the
// physical file, which has no back edge to the core or either client.
template <class FileOwner, class FileCore> struct HeldControl final : WindowsInputControl {
    std::shared_ptr<FileOwner> file;
    std::shared_ptr<FileCore> core;
    explicit HeldControl(std::shared_ptr<FileOwner> f) : file(std::move(f)) {}
    void request_stop(uint64_t id) noexcept override {
        file->gate->request_stop(id);
    }
    bool drain_to_terminal() noexcept override {
        std::unique_lock<std::mutex> lock(file->factory_mutex, std::try_to_lock);
        if (!lock)
            return false;
        auto c = std::atomic_load(&core);
        return c ? c->drain_to_terminal() : !file->reader_created;
    }
    bool renew(uint64_t id, Clock::time_point next) override {
        auto c = std::atomic_load(&core);
        return c && c->renew(id, next);
    }
};
template <class FileCore> class StagedFileReader final : public WindowsReader {
    std::shared_ptr<FileCore> core_;

  public:
    explicit StagedFileReader(std::shared_ptr<FileCore> c) : core_(std::move(c)) {}
    size_t read(uint64_t offset, unsigned char* destination, size_t bytes) override {
        auto keep_alive = shared_from_this();
        return core_->read(offset, destination, bytes);
    }
    void request_stop(uint64_t id) noexcept override {
        core_->request_stop(id);
    }
    bool drain_to_terminal() noexcept override {
        return core_->drain_to_terminal();
    }
    bool renew(uint64_t id, Clock::time_point next) override {
        return core_->renew(id, next);
    }
    Ledger ledger_after_drain() const override {
        return core_->ledger_after_drain();
    }
    Cause cause_after_drain() const override {
        return core_->cause_after_drain();
    }
};
// Explicit platform result, NOT an OwnedExpertInput with a forged Linux contract.
struct WindowsInputCandidate {
    FILE* file = nullptr; // borrowed; anchor owns FILE and both native handles
    std::shared_ptr<void> file_anchor;
    std::shared_ptr<void> admission_anchor;
    // Completion checks identity and expiry even after a cooperative stop.
    // It cannot admit new work. Only validate_binding may do that.
    std::function<void(FILE*, uint64_t)> validate_terminal;
    std::function<void(FILE*, uint64_t)> validate_binding;
    std::shared_ptr<WindowsInputControl> control;
    WindowsHeldVerifiedAdmission admission;
    std::function<std::shared_ptr<WindowsReader>(size_t required_stage)> make_reader;
};
// trusted_local_path must come from authenticated app-owned LocalFolder selection,
// not a LAN string. CreateFile2 applies the AppContainer namespace boundary.
// Windows sharing != kernel immutability: pre-existing mappings/host/admin writers
// remain outside this proof. Caller must additionally exclude its own writers.
WindowsInputCandidate open_windows_input_candidate(const std::wstring& trusted_local_path,
                                                   const ExpectedFile& expected,
                                                   const ValidateHeldFile& validate_held,
                                                   Clock::time_point absolute_deadline,
                                                   uint64_t turn,
                                                   size_t stage_ceiling = staged::stage_limit);
} // namespace xllama::uwp

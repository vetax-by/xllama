// SPDX-License-Identifier: MIT
#include "../src/bridge/uwp/windows_held_reader.h"
#include "xllama/staged_reader_core.h"
#include <doctest/doctest.h>
#include <functional>
#include <future>
#ifdef __linux__
    #include <sys/wait.h>
    #include <unistd.h>
#endif

using namespace xllama::staged;
using xllama::uwp::HeldControl;
using xllama::uwp::StagedFileReader;
using xllama::uwp::WindowsReader;
using namespace std::chrono_literals;

namespace {
struct Timer {
    static inline Clock::time_point time = Clock::now() - std::chrono::hours(12);
    static Clock::time_point now() {
        return time;
    }
};

constexpr auto offset = uint64_t{1} << 33;
enum class Mode {
    Success,
    Stop,
    Short,
    Error,
    WaitError,
    Aborted,
    Changed,
    Pending,
    Deadline,
    StartError,
    Partial,
    AfterPause,
    RenewStop
};
struct Flags {
    Mode mode;
    bool stable = true, pending = false, complete = false;
    int starts = 0, polls = 0, cancels = 0, final_polls = 0;
    unsigned char* stage = nullptr;
    std::function<void()> stop;
    explicit Flags(Mode m) : mode(m) {}
};
struct Fake {
    Flags& f;
    std::shared_ptr<void> file{};
    bool identity() const noexcept {
        if (f.mode == Mode::RenewStop)
            f.stop();
        return f.stable;
    }
    IoResult start(uint64_t at, unsigned char* stage, size_t n) noexcept {
        if (at != offset || n != 2 || f.mode == Mode::StartError)
            return {true, 0, 5};
        ++f.starts;
        f.pending = true;
        f.stage = stage;
        if (f.mode == Mode::Deadline)
            Timer::time += 11s;
        else if (f.mode != Mode::Success && f.mode != Mode::WaitError)
            f.stop();
        return {false, 0, 0};
    }
    void cancel() noexcept {
        ++f.cancels;
    }
    IoResult poll(uint32_t ms) noexcept {
        ++f.polls;
        if (!ms)
            ++f.final_polls;
        if (!f.complete && (f.mode == Mode::Pending || f.mode == Mode::WaitError ||
                            (f.mode == Mode::AfterPause && ms))) {
            if (f.polls == 1 && f.mode == Mode::WaitError)
                return {false, 0, 123};
            Timer::time += 300ms;
            return {false, 0, 0};
        }
        if (f.mode == Mode::Changed)
            f.stable = false;
        f.pending = false;
        f.stage[0] = 99;
        f.stage[1] = 97;
        if (f.mode == Mode::Aborted)
            return {true, 0, 995, true};
        if (f.mode == Mode::RenewStop)
            return {true, 1, 995, true};
        if (f.mode == Mode::Short)
            return {true, 0, 0};
        if (f.mode == Mode::Partial)
            return {true, 1, 0};
        return {true, 2, f.mode == Mode::Error ? 5u : 0u};
    }
};
using Core = StagedReaderCore<Fake, Timer>;

struct File {
    std::shared_ptr<TurnGate> gate = std::make_shared<TurnGate>(1, Timer::now() + 10s);
    bool reader_created = true;
    std::mutex factory_mutex;
};
struct Pair {
    Flags flags{Mode::Pending};
    std::shared_ptr<HeldControl<File, Core>> control =
        std::make_shared<HeldControl<File, Core>>(std::make_shared<File>());
    std::shared_ptr<StagedFileReader<Core>> reader;
    unsigned char dst[2] = {77, 77};
    Pair() {
        control->core =
            std::make_shared<Core>(Fake{flags, control->file}, offset + 2, 2, control->file->gate);
        reader = std::make_shared<StagedFileReader<Core>>(control->core);
        flags.stop = [this] { control->request_stop(1); };
    }
};
} // namespace

TEST_CASE("staged reader: bounded reads, terminal errors and no partial publication") {
    for (auto mode :
         {Mode::Stop, Mode::Short, Mode::Error, Mode::WaitError, Mode::Aborted, Mode::Changed,
          Mode::Pending, Mode::Deadline, Mode::StartError, Mode::Partial, Mode::AfterPause}) {
        CAPTURE(static_cast<int>(mode));
        Flags f(mode);
        Core reader(Fake{f}, offset + 2, 2, std::make_shared<TurnGate>(1, Timer::now() + 10s));
        f.stop = [&] { reader.request_stop(1); };
        unsigned char dst[] = {77, 77};
        CHECK_THROWS_AS(reader.read(offset, dst, 2), std::runtime_error);
        REQUIRE((dst[0] == 77 && dst[1] == 77 && reader.ledger_after_drain().commits == 0));
        if (mode == Mode::WaitError || mode == Mode::Pending) {
            REQUIRE(
                (f.pending && !reader.drain_to_terminal() && !reader.renew(2, Timer::now() + 10s)));
            f.complete = true;
        }
        if (mode == Mode::AfterPause)
            REQUIRE((f.final_polls == 1 && !f.pending));
        if (mode == Mode::StartError)
            REQUIRE((!f.polls && reader.cause_after_drain() == Cause::io));
        if (mode == Mode::Partial)
            REQUIRE((reader.ledger_after_drain().terminal_bytes == 1 &&
                     reader.cause_after_drain() == Cause::short_read));
        if (mode == Mode::Deadline)
            REQUIRE(reader.cause_after_drain() == Cause::deadline);
        REQUIRE((reader.drain_to_terminal() && !f.pending &&
                 reader.ledger_after_drain().terminal_operations == 1));
        bool clean = mode == Mode::Stop || mode == Mode::Aborted || mode == Mode::AfterPause;
        REQUIRE(reader.renew(2, Timer::now() + 10s) == clean);
        if (clean) {
            f.mode = Mode::Success;
            REQUIRE((reader.read(offset, dst, 2) == 2 && dst[0] == 99 && dst[1] == 97));
        } else {
            CHECK_THROWS_AS(reader.read(offset, dst, 2), std::runtime_error);
            REQUIRE(reader.ledger_after_drain().submissions == 1);
        }
    }
}

TEST_CASE("staged reader: concurrent Stop during identity cannot be acknowledged by renew") {
    Flags f(Mode::RenewStop);
    Core reader(Fake{f}, offset + 2, 2, std::make_shared<TurnGate>(1, Timer::now() + 10s));
    f.stop = [&] { reader.request_stop(2); };
    REQUIRE(!reader.renew(2, Timer::now() + 10s));
    unsigned char dst[] = {77, 77};
    CHECK_THROWS_AS(reader.read(offset, dst, 2), std::runtime_error);
    REQUIRE(!reader.ledger_after_drain().submissions);
    f.mode = Mode::Success;
    REQUIRE(reader.renew(3, Timer::now() + 10s));
    CHECK_THROWS_AS(reader.read(UINT64_MAX, dst, 2), std::runtime_error);
    REQUIRE(!reader.ledger_after_drain().submissions);
}

TEST_CASE("staged reader: a Stop queued for the next turn survives both controls") {
    Pair p;
    p.control->request_stop(2);
    REQUIRE_FALSE(p.control->renew(2, Timer::now() + 1s));
    CHECK_THROWS_AS(p.reader->read(offset, p.dst, 2), StoppedRead);
    REQUIRE(p.control->renew(3, Timer::now() + 1s));
    p.reader->request_stop(2);
    p.flags.mode = Mode::Success;
    CHECK(p.reader->read(offset, p.dst, 2) == 2);
    CHECK_FALSE(p.reader->renew(3, Timer::now() + 2s));
    CHECK_FALSE(p.reader->renew(4, Timer::now()));
    CHECK(p.control->file->gate->snapshot().turn == 3);
}

TEST_CASE("staged reader: deadline and turn are one publication") {
    const auto first = Clock::now();
    TurnGate gate(1, first + 1s);
    auto reader = std::async(std::launch::async, [&] {
        for (int i = 0; i < 10000; ++i) {
            auto v = gate.snapshot();
            if (v.deadline != first + std::chrono::seconds(v.turn))
                return false;
        }
        return true;
    });
    for (int i = 2; i < 5000; ++i)
        if (!gate.advance(i, first + std::chrono::seconds(i)))
            FAIL("publish");
    CHECK(reader.get());
}

TEST_CASE("staged reader: pinned retry rejected, delayed abort permits reuse only after drain") {
    for (auto final : {Mode::Aborted, Mode::Short, Mode::Error, Mode::Success, Mode::RenewStop,
                       Mode::Changed, Mode::Deadline, Mode::WaitError}) {
        CAPTURE(static_cast<int>(final));
        Pair p;
        CHECK_THROWS_AS(p.reader->read(offset, p.dst, 2), StoppedRead);
        REQUIRE(p.flags.pending);
        CHECK_THROWS_AS(p.reader->read(offset, p.dst, 2), std::logic_error);
        CHECK(p.flags.starts == 1);
        CHECK_FALSE(p.control->drain_to_terminal());
        CHECK_FALSE(p.control->renew(2, Timer::now() + 10s));
        if (final == Mode::Deadline)
            Timer::time += 12s;
        if (final == Mode::Changed)
            p.flags.stable = false;
        if (final == Mode::WaitError) {
            p.flags.mode = Mode::WaitError;
            p.flags.polls = 0;
            CHECK_FALSE(p.control->drain_to_terminal());
        }
        p.flags.complete = true;
        p.flags.mode =
            (final == Mode::Changed || final == Mode::Deadline || final == Mode::WaitError)
                ? Mode::Aborted
                : final;
        REQUIRE(p.control->drain_to_terminal());
        REQUIRE(p.control->drain_to_terminal());
        const auto log = p.reader->ledger_after_drain();
        CHECK(log.terminal_operations == 1);
        CHECK(log.committed_bytes == 0);
        CHECK(log.cancel_terminal_ns >= 250000000);
        CHECK(p.dst[0] == 77);
        CHECK(p.dst[1] == 77);
        const bool allowed = final == Mode::Aborted;
        REQUIRE(p.control->renew(2, Timer::now() + 10s) == allowed);
        if (allowed) {
            p.flags.mode = Mode::Success;
            CHECK(p.reader->read(offset, p.dst, 2) == 2);
        }
    }
}

TEST_CASE("staged reader: control outlives reader through one terminal") {
    Pair p;
    std::weak_ptr<File> file = p.control->file;
    std::weak_ptr<WindowsReader> reader = p.reader;
    CHECK_THROWS_AS(p.reader->read(offset, p.dst, 2), StoppedRead);
    p.reader.reset();
    CHECK(reader.expired());
    CHECK_FALSE(p.control->drain_to_terminal());
    CHECK_FALSE(file.expired());
    p.flags.mode = Mode::Aborted;
    REQUIRE(p.control->drain_to_terminal());
    CHECK(p.control->core->ledger_after_drain().terminal_operations == 1);
    p.control.reset();
    CHECK(file.expired());
}

#ifdef __linux__
TEST_CASE(
    "staged reader: dropping both references deliberately retains live OS storage until exit") {
    // Isolate the intentional orphan from every subsequent test.
    const auto child = fork();
    REQUIRE(child >= 0);
    if (!child) {
        Pair p;
        std::weak_ptr<File> file = p.control->file;
        std::weak_ptr<Core> core = p.control->core;
        try {
            p.reader->read(offset, p.dst, 2);
            _exit(2);
        } catch (const StoppedRead&) {
        }
        p.reader.reset();
        p.control.reset();
        if (!core.expired() || file.expired() || !p.flags.pending)
            _exit(3);
        p.flags.stage[0] = 19; // simulated late device write still targets private storage
        _exit(p.dst[0] == 77 ? 0 : 4);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
}
#endif

TEST_CASE("staged reader: one shared cap checked before allocation") {
    Flags f(Mode::Success);
    auto gate = std::make_shared<TurnGate>(1, Timer::now() + 10s);
    CHECK(Core(Fake{f}, offset + 2, stage_limit, gate).stage_bytes() == stage_limit);
    CHECK_THROWS_AS(Core(Fake{f}, offset + 2, stage_limit + 1, gate), std::invalid_argument);
    CHECK_THROWS_AS(Core(Fake{f}, offset + 2, 0, gate), std::invalid_argument);
}

TEST_CASE("staged reader: worker holds cache lease through the final read") {
    // Link against the ordinary upstream cache, one slot and two experts.
    // The coordinator may not evict the first expert while a worker reads it.
    struct CacheInput : xllama::MoeExpertReader {
        size_t calls = 0;
        size_t read(uint64_t at, unsigned char* dst, size_t n) override {
            ++calls;
            std::memset(dst, at == 0 ? 7 : 9, n);
            return n;
        }
    } input;
    using Cache = xllama::MoeExpertCache;
    xllama::MoeExpertTensor t{xllama::MoeRole::gate_exps, GGML_TYPE_F32, 16, 1, 2, 0};
    Cache cache(input, 128, &t, 1, 1, 64, Cache::required_bytes(1, 1, 64));
    auto lease = cache.acquire(0, 0);
    std::promise<void> done;
    auto consumer = std::async(std::launch::async, [&] {
        done.get_future().wait();
        return lease.data()[0] == 7;
    });
    CHECK_THROWS_AS(cache.acquire(0, 1), std::runtime_error);
    REQUIRE(input.calls == 1);
    done.set_value();
    CHECK(consumer.get());
    lease.reset();
    REQUIRE((cache.acquire(0, 1).data()[0] == 9 && input.calls == 2));
}

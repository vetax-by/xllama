// SPDX-License-Identifier: MIT
// Standalone: c++ -std=c++17 -pthread tests/test_staged_reader.cpp -o reader-test
#include "../src/bridge/uwp/staged_reader_core.h"

#ifdef STAGED_READER_CACHE_TEST
#include "../src/bridge/uwp/windows_held_reader.h"
#endif
#include <functional>
#include <future>
#include <iostream>

using namespace xllama::uwp;
using namespace std::chrono_literals;

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("staged reader test failed");
}

template<class Fn> void refused(Fn fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("expected refusal");
}

struct Timer {
    static inline Clock::time_point time=Clock::now()-std::chrono::hours(12);
    static Clock::time_point now() {return time;}
};

constexpr auto offset=uint64_t{1}<<33;
enum class Mode { Success, Stop, Short, Error, WaitError, Aborted, Changed, Pending,
                  Deadline, StartError, Partial, AfterPause, RenewStop };
struct Flags {
    Mode mode;
    bool stable=true, pending=false, complete=false;
    int polls=0, cancels=0, final_polls=0;
    unsigned char* stage=nullptr;
    std::function<void()> stop;
    explicit Flags(Mode m):mode(m){}
};
struct Fake {
    Flags& f;
    bool identity() const noexcept {
        if(f.mode==Mode::RenewStop) f.stop();
        return f.stable;
    }
    IoResult start(uint64_t at,unsigned char* stage,size_t n) noexcept {
        if(at!=offset || n!=2 || f.mode==Mode::StartError) return {true,0,5};
        f.pending=true;
        f.stage=stage;
        if(f.mode==Mode::Deadline) Timer::time+=11s;
        else if(f.mode!=Mode::Success && f.mode!=Mode::WaitError) f.stop();
        return {false,0,0};
    }
    void cancel() noexcept {++f.cancels;}
    IoResult poll(uint32_t ms) noexcept {
        ++f.polls;
        if(!ms) ++f.final_polls;
        if(!f.complete && (f.mode==Mode::Pending || f.mode==Mode::WaitError ||
                           (f.mode==Mode::AfterPause && ms))) {
            if(f.polls==1 && f.mode==Mode::WaitError) return {false,0,123};
            Timer::time+=300ms;
            return {false,0,0};
        }
        if(f.mode==Mode::Changed) f.stable=false;
        f.pending=false;
        f.stage[0]=99;
        f.stage[1]=97;
        if(f.mode==Mode::Aborted) return {true,0,995,true};
        if(f.mode==Mode::Short) return {true,0,0};
        if(f.mode==Mode::Partial) return {true,1,0};
        return {true,2,f.mode==Mode::Error?5u:0u};
    }
};
using Core=StagedReaderCore<Fake,Timer>;

#ifdef STAGED_READER_CACHE_TEST
void dropped_reader() {
    struct File {
        std::atomic_bool stopping{false};
        bool reader_created=true;
        std::mutex factory_mutex;
        Clock::time_point deadline{};
    };
    Flags f(Mode::Pending);
    auto control=std::make_shared<HeldControl<File,Core>>(std::make_shared<File>());
    control->core=std::make_shared<Core>(Fake{f},offset+2,2,Timer::now()+10s);
    std::weak_ptr<Core> weak=control->core;
    auto reader=std::make_shared<StagedFileReader<Core>>(control->core);
    std::weak_ptr<WindowsReader> wrapper=reader;
    f.stop=[&]{control->request_stop();};
    unsigned char dst[]={77,77};
    refused([&]{reader->read(offset,dst,2);});
    reader.reset();
    check(wrapper.expired() && !weak.expired() && !control->drain_to_terminal());
    check(!control->renew(Timer::now()+10s));
    f.complete=true;
    check(control->drain_to_terminal() && !f.pending && dst[0]==77 && dst[1]==77);
    check(control->core->ledger_after_drain().terminal_operations==1);
    control.reset();
    check(weak.expired());
    std::cout<<"PASS dropped reader, late terminal and core release\n";
}
#endif
} // namespace

int main() {
    for(auto mode:{Mode::Stop,Mode::Short,Mode::Error,Mode::WaitError,Mode::Aborted,
                   Mode::Changed,Mode::Pending,Mode::Deadline,Mode::StartError,
                   Mode::Partial,Mode::AfterPause}) {
        Flags f(mode);
        Core reader(Fake{f},offset+2,2,Timer::now()+10s);
        f.stop=[&]{reader.request_stop();};
        unsigned char dst[]={77,77};
        refused([&]{reader.read(offset,dst,2);});
        check(dst[0]==77 && dst[1]==77 && reader.ledger_after_drain().commits==0);
        if(mode==Mode::WaitError || mode==Mode::Pending) {
            check(f.pending && !reader.drain_to_terminal() && !reader.renew(Timer::now()+10s));
            f.complete=true;
        }
        if(mode==Mode::AfterPause) check(f.final_polls==1 && !f.pending);
        if(mode==Mode::StartError) check(!f.polls && reader.cause_after_drain()==Cause::io);
        if(mode==Mode::Partial) check(reader.ledger_after_drain().terminal_bytes==1 &&
                                      reader.cause_after_drain()==Cause::short_read);
        if(mode==Mode::Deadline) check(reader.cause_after_drain()==Cause::deadline);
        check(reader.drain_to_terminal() && !f.pending && reader.ledger_after_drain().terminal_operations==1);
        bool clean=mode==Mode::Stop || mode==Mode::Aborted || mode==Mode::AfterPause;
        check(reader.renew(Timer::now()+10s)==clean);
        if(clean) {
            f.mode=Mode::Success;
            check(reader.read(offset,dst,2)==2 && dst[0]==99 && dst[1]==97);
        } else {
            refused([&]{reader.read(offset,dst,2);});
            check(reader.ledger_after_drain().submissions==1);
        }
    }
    Flags f(Mode::RenewStop);
    Core reader(Fake{f},offset+2,2,Timer::now()+10s);
    f.stop=[&]{reader.request_stop();};
    check(!reader.renew(Timer::now()+10s));
    unsigned char dst[]={77,77};
    refused([&]{reader.read(offset,dst,2);});
    check(!reader.ledger_after_drain().submissions);
    f.mode=Mode::Success;
    check(reader.renew(Timer::now()+10s));
    refused([&]{reader.read(UINT64_MAX,dst,2);});
    check(!reader.ledger_after_drain().submissions);
#ifdef STAGED_READER_CACHE_TEST
    dropped_reader();
    const std::wstring name=L"\\LFM2.5-24B-A2B-Q4_K_M.gguf";
    const auto primary=L"models\\lfm25-24b-a2b"+name;
    const auto other=L"models\\lfm25-24b-a2b-q4-k-m"+name;
    ExpectedFile expected{legacy_bytes,legacy_digest};
    check(valid_alternate(primary,other,expected));
    check(!valid_alternate(primary,L"other"+other,expected));
    check(!valid_alternate(primary,other+L"x",expected));
    check(!valid_alternate(primary,other,{expected.bytes-1,expected.sha256}));
    check(!valid_alternate(primary,other,{expected.bytes,std::string(64,'0')}));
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
        check(lease.data()[0] == 7);
    });
    refused([&] { cache.acquire(0, 1); });
    check(input.calls == 1);
    done.set_value();
    consumer.get();
    lease.reset();
    check(cache.acquire(0, 1).data()[0] == 9 && input.calls == 2);
    std::cout << "PASS upstream slot pinned until last consumer\n";
#endif
    std::cout << "PASS staged reader: short/error, Stop, aborted, deadline, late I/O, "
                 "identity, bounds and delayed consumer\n";
}

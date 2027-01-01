$ErrorActionPreference = 'Stop'
if ($env:GITHUB_REPOSITORY -cne 'vetax-by/xllama' -or $env:GITHUB_REF -cne 'refs/heads/build/streaming-chat-1.16.0.8' -or
    $env:GITHUB_RUN_ATTEMPT -cne '1' -or $env:GITHUB_JOB -cne 'compile' -or $env:GITHUB_EVENT_NAME -cne 'workflow_dispatch' -or
    $env:SELECTED_SOURCE_LOCK -cne 'd5e07fa3fb4ba4b512ba038941ff07d87539445fa5ee3e04681900c11461b6a4') { throw 'wrong job' }
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path 'product').Path
$out = Join-Path $env:GITHUB_WORKSPACE 'result'
if (Test-Path $out) { throw 'exclusive output exists' }
New-Item -ItemType Directory $out | Out-Null
Set-Location $root
function Run-Native([string]$Exe, [string[]]$Argv) {
    & $Exe @Argv
    if ($LASTEXITCODE -ne 0) { throw "native command failed: $Exe ($LASTEXITCODE)" }
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$msbuild = & $vswhere -latest -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
if (-not $msbuild) { throw 'MSBuild unavailable' }
$sdk = "${env:ProgramFiles(x86)}\Windows Kits\10\Include\10.0.22621.0"
if (-not (Test-Path $sdk)) { throw 'exact SDK22621 absent: no retarget/install' }
# Desktop tests use the selected sources. No model, provisioning or app activation.
$native = Join-Path $env:RUNNER_TEMP 'reader-native'
if (Test-Path $native) { throw 'exclusive test directory exists' }
New-Item -ItemType Directory $native | Out-Null
New-Item -ItemType Directory (Join-Path $native 'doctest') | Out-Null
$doctest = Join-Path $native 'doctest/doctest.h'
$testPin = '44faa038e9c3f9728efbda143748d01124ea0a27f4bf78f35a15d8fab2e039fb'
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/doctest/doctest/v2.4.11/doctest/doctest.h' -OutFile $doctest
if ((Get-FileHash $doctest -Algorithm SHA256).Hash.ToLowerInvariant() -cne $testPin) { throw 'doctest mismatch' }
@'
cmake_minimum_required(VERSION 3.22)
project(readerchecks LANGUAGES C CXX)
enable_testing()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${PRODUCT}/llama.cpp/ggml" ggml EXCLUDE_FROM_ALL)
add_subdirectory("${PRODUCT}/tests/windows/held-reader" smoke)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/main.cpp" [=[
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
]=])
add_executable(staged-reader "${PRODUCT}/tests/test_staged_reader.cpp" "${CMAKE_CURRENT_BINARY_DIR}/main.cpp")
target_include_directories(staged-reader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
# As in the portable owner test the factory is synthetic. These two functions
# have no callers in the test and are not linked into the product. Fail hard if
# the synthetic session ever tries to estimate or load a model.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/no-model.cpp" [=[
#include "session_backend.h"
#include "llama.h"
#include <cstdlib>
namespace xllama::detail {
std::optional<SessionMemory> estimate_llama(const SessionParams&, std::string*) { std::abort(); }
}
extern "C" llama_model* llama_model_load_from_file_ptr(FILE*, llama_model_params) { std::abort(); }
]=])
set(bridge "${PRODUCT}/src/bridge")
add_executable(stream-owner "${PRODUCT}/tests/test_stream_owner.cpp"
  "${bridge}/session.cpp" "${bridge}/uwp/stream_owner.cpp" "${bridge}/moe_streaming.cpp"
  "${bridge}/moe_expert_stream.cpp" "${CMAKE_CURRENT_BINARY_DIR}/no-model.cpp")
target_compile_definitions(stream-owner PRIVATE XLLAMA_USE_LLAMA=1 XLLAMA_MOE_STREAMING=1 XLLAMA_UWP_READER=1)
target_include_directories(stream-owner PRIVATE "${bridge}" "${PRODUCT}/llama.cpp/include" "${PRODUCT}/llama.cpp/vendor")
if(WIN32)
    target_link_libraries(stream-owner PRIVATE windowsapp)
endif()
if(WIN32)
    # The owner fixture uses three POSIX calls only to create sparse test files
    # and perturb the raw cursor. Never expose this include directory to the app.
    set(shim "${CMAKE_CURRENT_BINARY_DIR}/owner-only")
    file(MAKE_DIRECTORY "${shim}")
    file(WRITE "${shim}/unistd.h" [=[
#pragma once
#include <io.h>
#include <windows.h>
#include <winioctl.h>
#define fileno _fileno
#define lseek _lseeki64
inline int ftruncate(int fd, unsigned long long bytes) {
    const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (handle == INVALID_HANDLE_VALUE || bytes > 14526258464ULL) return -1;
    DWORD returned = 0;
    if (!DeviceIoControl(handle, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr)) return -1;
    FILE_END_OF_FILE_INFO target{};
    target.EndOfFile.QuadPart = static_cast<LONGLONG>(bytes);
    if (!SetFileInformationByHandle(handle, FileEndOfFileInfo, &target, sizeof(target))) return -1;
    LARGE_INTEGER actual{};
    return GetFileSizeEx(handle, &actual) && actual.QuadPart == target.EndOfFile.QuadPart ? 0 : -1;
}
]=])
    set_property(SOURCE "${PRODUCT}/tests/test_stream_owner.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES "${shim}")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/chat-boundary.cpp" [=[
// SPDX-License-Identifier: MIT
#include "uwp/chat_policy.h"
#include "uwp/prefix_link.h"
#include "uwp/final_slots.h"
#include "cpu-answer.h"
#include "ggml-cpu.h"
#include "xllama/moe_layer_cache.h"
#include <cstring>
#include <cstdio>
#include <stdexcept>

using namespace xllama;
using namespace xllama::uwp;

static void need(bool ok) {
    if (!ok) throw std::runtime_error("chat boundary invariant");
}

struct TestSlices final : MoeExpertReader {
    size_t read(uint64_t offset, unsigned char* dst, size_t n) override {
        std::memset(dst, 0, n);
        std::memcpy(dst, &offset, sizeof(offset));
        return n;
    }
};

static void check_proof() {
    const std::string base="M24 8192 256 256 KV256+R64-T2-D2";
    const char* names[]={"","-K6","-K6-PIN2"};
    for(int i=0;i<3;++i) for(bool trace:{false,true}) {
        const auto wire=base+names[i]+"-PROOF"+(trace?"-TRACE":"");
        auto p=chat::parse(wire);
        need(p.model==&chat::models[2] && p.mode.proof && p.trace==trace &&
             p.mode.layer_policy==i && p.mode.full_rows(p.model) &&
             chat::bound_profile(*p.model,p.mode,p.trace)==wire);
        need(!chat::parse(base+names[i]+(trace?"-TRACE":"")).mode.proof);
    }
    for(const char* bad:{"-PROOF-RAW-TRACE","-HEAD-PROOF","-K6-PIN2-PROOF-TRACE-TRACE","-PROOF-K6"}) {
        bool rejected=false;
        try { (void)chat::parse(base+bad); } catch(const std::invalid_argument&) { rejected=true; }
        need(rejected);
    }
    chat::TurnQuota q;
    constexpr uint64_t m=1048576;
    need(q.observe(900*m, 464*m, 1000*m, 536));
    q.reset();
    need(!q.observe(900*m, 400*m, 999*m, 536));
    need(!q.observe(900*m, 464*m+1, 1000*m, 536));
    const size_t shared=MoeExpertCache::required_bytes(114,511,2580480);
    const size_t layer=MoeLayerCache::required_bytes();
    need(shared>1318625280ULL+31 && shared<=1318651503ULL && layer<=shared);
    need(layer>MoeLayerCache::resident+MoeLayerCache::scratch+31 && MoeLayerCache::alignment()==32);
    std::printf("cache budgets shared=%zu layered=%zu\n",shared,layer);
    for(bool pin:{false,true}) {
        TestSlices reader;
        using Tiny=LayerCacheImpl<64,128>;
        Tiny cache(reader,pin);
        for(int i=0;i<114;++i)
            cache.bind(i,i/3,i%3,i*8192,(i%3==2 && i/3<18)?128:64,114*8192);
        size_t arena=0;
        cache.activate(Tiny::required_bytes(),&arena);
        need(arena==Tiny::resident+Tiny::scratch+31);
        for(int pass=0;pass<2;++pass) {
            const bool decode=pass!=0;
            const int many=decode?4:8;
            int64_t counts[64]{};
            for(int e=0;e<many;++e) counts[e]=1;
            for(int i=0;i<114;++i) for(int e=0;e<many;++e) {
                const auto* ptr=cache.acquire(i,e,e?nullptr:counts,many/4,decode,
                    decode && e+1<many?e+1:-1,nullptr);
                need(ptr && cache.pinned());
                uint64_t seen=0;
                std::memcpy(&seen,ptr,sizeof(seen));
                need(seen==uint64_t(i*8192+e*((i%3==2 && i/3<18)?128:64)));
                cache.release();
            }
            need(cache.settled());
        }
        const auto& ledger=cache.ledger();
        need(ledger.groups==76 && ledger.bypass==76 && ledger.hits==152 &&
             ledger.fills==228 && ledger.protected_ids==(pin?76u:0u));
    }
    std::puts("PASS paired proof profiles layer caches and quota");
}

static void check_fixed_ids() {
    const char* suffix[] = {"", "-K6", "-K6-PIN2"};
    for (int i = 0; i < 3; ++i) for (bool trace : {false,true}) {
        const auto wire = std::string("M24 8192 256 256 KV256-T2-D2") +
                          suffix[i] + "-PROOF-FIXED" + (trace ? "-TRACE" : "");
        auto p = chat::parse(wire);
        need(p.model == &chat::models[2] && p.trace == trace &&
             p.context == 8192 && p.predict == 256 && p.batch == 256 &&
             p.mode.fixed && p.mode.proof && p.mode.layer_policy == i &&
             p.mode.full_rows(p.model) && p.mode.admitted() && p.mode.reuse() &&
             !p.mode.reserve64 && !p.mode.raw && !p.mode.head &&
             p.mode.workers == 2 && p.mode.depth == 2 &&
             chat::bound_profile(*p.model,p.mode,p.trace) == wire);
    }
    for (const char* bad : {
        "M8 8192 256 256 KV256-T2-D2-PROOF-FIXED",
        "M24 8192 256 256 KV256+R64-T2-D2-PROOF-FIXED",
        "M24 8192 256 256 KV256-T2-D2-FIXED",
        "M24 8192 256 256 KV256-T2-D2-PROOF-FIXED-RAW-TRACE",
        "M24 8192 256 256 KV256-T2-D1-PROOF-FIXED",
        "M24 8192 256 256 REF256-T2-D2-PROOF-FIXED"}) {
        bool rejected = false;
        try { (void)chat::parse(bad); } catch(const std::invalid_argument&) { rejected = true; }
        need(rejected);
    }
    SeriesTurn from{}, to{};
    from.prompt_ids = {3,4};
    from.decode_ids = {5,6};
    to.prompt_ids = {3,4,5,6,7};
    need(to.extends(from));
    for (int i=0; i<4; ++i) {
        auto bad = to;
        ++bad.prompt_ids[i];
        need(!bad.extends(from));
    }
    to.prompt_ids.pop_back();
    need(!to.extends(from));
    need(!chat::parse("M24 8192 256 256 KV256+R64-T2-D2-PROOF").mode.fixed);
    std::puts("PASS fixed token profiles and exact continuation");
}

int main() {
    check_fixed_ids();
    check_proof();
    for (const char* model : {"M8", "M24"})
        for (bool reuse : {false, true})
            for (bool reserve : {false, true})
                for (bool trace : {false, true}) {
                    const auto wire = std::string(model) + " 8192 256 256 " +
                        (reuse ? "KV256" : "REF256") + (reserve ? "+R64" : "") +
                        (trace ? "-TRACE" : "");
                    const auto p = chat::parse(wire);
                    need(p.mode.reuse() == reuse && !p.mode.check() &&
                         p.mode.reserve64 == reserve && p.trace == trace &&
                         chat::bound_profile(*p.model, p.mode, p.trace) == wire);
                }
    need(!chat::parse("S 512 1 32").mode.kind && chat::reserve(256) == 257);
    for (const char* bad : {"M8 8192 256 256 KV256+R64-CHECK", "S 8192 256 256 KV256",
                            "M24 4096 256 256 REF256+R64", "M8 8192 256 256 KV256-CHECK-TRACE"}) {
        try { (void)chat::parse(bad); return 1; }
        catch (const std::invalid_argument&) {}
    }
    for (int n : {261, 282, 325, 346, 366, 7935}) {
        const int k = (n - 1) / 256 * 256;
        for (int start : {0, k}) {
            chat::Progress p;
            int seen = start;
            need(chat::prefill(n-start, 256, p, [] { return false; }, [&](int off, int count) {
                need(off+start == seen && count == std::min(256, n-seen));
                seen += count;
                return true;
            }));
            need(seen == n && p.accepted == n-start && p.full == (n-start)/256 && p.tail == n%256);
        }
    }
    chat::Progress interrupted;
    need(!chat::prefill(282, 256, interrupted, [&] { return interrupted.accepted == 256; },
                        [](int, int) { return true; }) && interrupted.accepted == 256);
    FinalSlots r;
    r.planned = true;
    r.close_ids = 23;
    r.first = 161;
    r.latest = 169;
    need(r.valid());
    r.forced = true;
    r.injected = 23;
    for (int begin : {160, 161, 169, 170}) {
        r.begin = begin;
        r.remaining = 256-begin-23;
        need(r.valid() == (begin == 161 || begin == 169));
    }
    need(r.boundary("<think>x") == FinalSlots::Inside &&
         r.boundary("<think>x</th") == FinalSlots::Fragment &&
         r.boundary("<think>\xd0") == FinalSlots::Fragment &&
         r.boundary("<think><think>") == FinalSlots::Invalid &&
         r.boundary("<think>x</think>OK") == FinalSlots::Outside);
    for (auto end : {DecodeTermination::EndOfGeneration, DecodeTermination::StopSequence}) {
        auto answer = chat::final_answer("<think>x</think>OK", end);
        need(answer.complete && answer.text == "OK" && answer.tagged);
        need(!chat::final_answer("<think>x</think>\xc2\xa0", end).complete);
    }
    need(!chat::final_answer("OK", DecodeTermination::TokenLimit).complete);
    need(!chat::clean_answer("\xe3\x80\x80") && chat::clean_answer("\xe3\x80\x80OK"));
    SavedBoundary saved{1, 7, {"process", "series", "first", "chat", std::string(64, 'a'), 1,
                               "M24 8192 256 256 KV256+R64"}};
    auto next = saved.link;
    next.step = 2;
    next.attempt = "second";
    need(saved.follows(next));
    for (int change = 0; change < 7; ++change) {
        auto bad = next;
        if (change == 0) bad.profile += "-TRACE";
        if (change == 1) bad.profile = "M24 8192 256 256 KV256";
        if (change == 2) bad.instance += "2";
        if (change == 3) bad.step = 3;
        if (change == 4) bad.body[0] = 'b';
        if (change == 5) bad.attempt = "first";
        if (change == 6) bad.chat += "2";
        need(!saved.follows(bad));
    }
    saved.link = next;
    next.step = 3;
    next.attempt = "third";
    need(saved.follows(next));
    std::puts("PASS chat boundary profiles tails reserve projection history");
}
]=])
add_executable(chat-boundary "${CMAKE_CURRENT_BINARY_DIR}/chat-boundary.cpp")
target_include_directories(chat-boundary PRIVATE "${bridge}" "${PRODUCT}/uwp")
foreach(t staged-reader stream-owner chat-boundary)
    target_compile_features(${t} PRIVATE cxx_std_17)
    target_include_directories(${t} PRIVATE "${PRODUCT}/include" "${PRODUCT}/llama.cpp/ggml/include")
    target_link_libraries(${t} PRIVATE ggml ggml-cpu ggml-base)
    if(MSVC)
        target_compile_options(${t} PRIVATE /utf-8 /bigobj /Zc:__cplusplus)
        target_compile_definitions(${t} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 45)
endforeach()
'@ | Set-Content -LiteralPath (Join-Path $native 'CMakeLists.txt') -Encoding utf8
$tree = Join-Path $native 'build'
Run-Native cmake @('-S',$native,'-B',$tree,'-G','Visual Studio 17 2022','-A','x64','-T','v143',
    '-DCMAKE_SYSTEM_VERSION=10.0.22621.0',"-DPRODUCT:PATH=$root")
Run-Native cmake @('--build',$tree,'--config','Release','--parallel','2')
$junit = Join-Path $out 'reader-tests.xml'
Run-Native ctest @('--test-dir',$tree,'-C','Release','-V','--no-tests=error','--test-output-size-passed','65536','--output-junit',$junit)
$cases = @(([xml](Get-Content -LiteralPath $junit -Raw)).SelectNodes('/testsuite/testcase'))
if ($cases.Count -ne 4) { throw 'expected four native tests' }
foreach ($name in @('chat-boundary','held-reader','staged-reader','stream-owner')) {
    $matched = @($cases | Where-Object { $_.GetAttribute('name') -ceq $name })
    if ($matched.Count -ne 1 -or $matched[0].GetAttribute('status') -cne 'run' -or
        $matched[0].SelectSingleNode('failure|error|skipped')) { throw "missing or failed Reader test: $name" }
    $trace = [string]$matched[0].'system-out'
    if ($name -eq 'staged-reader' -and $trace -notmatch 'test cases:\s+16\s+\|\s+16 passed\s+\|\s+0 failed\s+\|\s+0 skipped') { throw 'staged cases incomplete' }
    if ($name -eq 'chat-boundary' -and !$trace.Contains('PASS fixed token profiles and exact continuation')) { throw 'missing fixed token coverage' }
    if ($name -eq 'chat-boundary' -and !$trace.Contains('PASS paired proof profiles layer caches and quota')) { throw 'missing proof coverage' }
    if ($name -eq 'chat-boundary' -and !$trace.Contains('PASS chat boundary profiles tails reserve projection history')) { throw 'chat boundary coverage incomplete' }
    if ($name -eq 'stream-owner') {
        foreach ($i in 0..3) {
            $want = if ($i -lt 2) { 'second=5 journal=CANCELLED stopped_new_gate=1 submissions_delta=0 generate_delta=0 third=3' }
                    else { 'second=4 journal=ERROR stopped_new_gate=0 submissions_delta=0 generate_delta=0 third=1' }
            if (!$trace.Contains("renew scenario=$i accepted=1 deferred=1 $want opens=1 hash_passes=1 stale_accepted=0")) { throw "owner scenario $i failed" }
        }
        foreach ($key in @(
            'PASS Quit retry before/after close',
            'PASS explicit Stop before prepare and binding, no generation, closed',
            'PASS Stop and faults, expiry, isolated quarantine, primary reason retained',
            'PASS borrowed FILE extent 219312832 rejects 219312831',
            'PASS borrowed FILE extent 5155564768 rejects 860597472',
            'PASS borrowed FILE extent 14526258464 rejects 10231291168',
            'PASS closed failure codes, raw diagnostic excluded'
        )) { if (!$trace.Contains($key)) { throw 'owner tests incomplete' } }
    }
    Write-Host "READER_TEST passed $name"
}
$expectedPkgs = @{
    'Microsoft.Windows.CppWinRT'='2.0.240405.15'
    'Microsoft.AI.DirectML'='1.15.4'
    'Microsoft.ML.OnnxRuntime.DirectML'='1.24.4'
    'Microsoft.ML.OnnxRuntimeGenAI.DirectML'='0.14.1'
}
$pkgs = ([xml](Get-Content uwp/packages.config)).packages.package
if ($pkgs.Count -ne 4) { throw 'package count changed' }
foreach ($p in $pkgs) { if ($expectedPkgs[$p.id] -ne $p.version) { throw 'package version changed' } }
# No source build script: that script creates/exports a test PFX automatically.
Run-Native nuget @('restore','uwp/packages.config','-PackagesDirectory','uwp/packages','-NonInteractive','-Source','https://api.nuget.org/v3/index.json')
$vendorPins = @(
    @{name='onnxruntime.dll'; sha='f3c2e1cc9a61f67db2dbf45bef626e6e299490548fae5f6f22f89d441e77391e'; dir='vendor/onnxruntime-patched/win-x64'; pkg='Microsoft.ML.OnnxRuntime.DirectML.1.24.4'},
    @{name='onnxruntime-genai.dll'; sha='711a9538a9cd848e5d41a0dd25e67bb8632e5e69287496797b68c7b29d44d8b4'; dir='vendor/onnxruntime-genai-patched/win-x64'; pkg='Microsoft.ML.OnnxRuntimeGenAI.DirectML.0.14.1'}
)
foreach ($v in $vendorPins) {
    $file = Join-Path $v.dir $v.name
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $v.sha) { throw 'vendor SHA mismatch' }
    Copy-Item $file "uwp/packages/$($v.pkg)/runtimes/win-x64/native/$($v.name)" -Force
}

$crt = Get-ChildItem -Directory -Path "${env:ProgramFiles}\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT" |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $crt) { throw 'desktop CRT redist missing' }
foreach ($name in @('MSVCP140.dll','MSVCP140_1.dll','VCRUNTIME140.dll','VCRUNTIME140_1.dll')) {
    Copy-Item (Join-Path $crt.FullName $name) (Join-Path 'uwp' $name)
}
$expected = [ordered]@{
    Configuration='Release'; Platform='x64'; PlatformToolset='v143'; WindowsTargetPlatformVersion='10.0.22621.0'
    XllamaBackend='unified'; XllamaStoreSku='false'; XllamaMoeStreaming='true'; XllamaExpectedStream='true'
    AppxPackageSigningEnabled='false'; SignAssembly='false'; AppxSymbolPackageEnabled='false'; AppxBundle='Never'
}
$common = @('/m:2','/nologo')
foreach ($k in $expected.Keys) { $common += "/p:$k=$($expected[$k])" }
$watch = [Diagnostics.Stopwatch]::StartNew()
foreach ($project in @('uwp/ggml-uwp.vcxproj','uwp/llama-common-uwp.vcxproj')) {
    Run-Native $msbuild (@($project) + $common + @('/p:GenerateAppxPackageOnBuild=false'))
}
$app = $common + @('/p:GenerateAppxPackageOnBuild=true')
$expected.GenerateAppxPackageOnBuild='true'
$expected.XllamaStreamDefine='XLLAMA_UWP_READER=1;XLLAMA_MOE_STREAMING=1;'
$expected.XllamaOrtDefine='XLLAMA_USE_ORT=1;'
$expected.XllamaLlamaDefine='XLLAMA_USE_LLAMA=1;'
$q = '-getProperty:' + ($expected.Keys -join ',')
$raw = & $msbuild 'uwp/xllama.vcxproj' @app $q
if ($LASTEXITCODE) { throw 'MSBuild property query failed' }
$properties = (($raw -join [Environment]::NewLine) | ConvertFrom-Json).Properties
foreach ($k in $expected.Keys) {
    if ($properties.$k -cne $expected[$k]) { throw "evaluated $k mismatch" }
    Write-Host "MSBUILD $k=$($properties.$k)"
}
$log = Join-Path $env:RUNNER_TEMP 'streaming-reader-app.log'
Run-Native $msbuild (@('uwp/xllama.sln') + $app + @("/flp:logfile=$log;verbosity=normal;encoding=UTF-8"))
$watch.Stop()
$lines = Get-Content -LiteralPath $log -Encoding utf8
$selection = @($lines | Where-Object { $_ -match 'CPU chat enabled=true units=' })
$compiler = @($lines | Where-Object { $_ -match '(?i)\bcl\.exe\b' -and $_ -match 'XLLAMA_UWP_READER=1' -and $_ -match 'XLLAMA_MOE_STREAMING=1' })
$units = @('moe_expert_stream.cpp','windows_held_reader.cpp','stream_owner.cpp')
foreach ($unit in $units) {
    if (!($selection -match [regex]::Escape($unit)) -or !($compiler -match [regex]::Escape($unit))) { throw "no stream build evidence for $unit" }
    Write-Host "CL_STREAM_UNIT $unit"
}
if ($lines -match '(?i)\bsigntool\.exe\b') { throw 'unexpected signer invocation' }
$packages = @(Get-ChildItem 'uwp/AppPackages' -Recurse -File | Where-Object {
    $_.Extension -in '.msix','.appx' -and $_.FullName -notmatch '[\\/]Dependencies[\\/]'
})
if ($packages.Count -ne 1 -or $packages[0].Extension -ne '.msix' -or $packages[0].Length -gt 400MB) { throw 'expected one MSIX <=400MiB' }
$file = $packages[0].FullName
Run-Native python @('scripts/compile-shaders.py','--check-msix',$file)
$zip = [IO.Compression.ZipFile]::OpenRead($file)
try {
    foreach ($entry in $zip.Entries) {
        if ($entry.FullName -match '(?i)(^|/)CodeIntegrity\.cat$|\.(pfx|cer|p12|pem|key|p7x|gguf|safetensors|pdb|log)$') { throw 'forbidden MSIX member' }
    }
    $reader = [IO.StreamReader]::new($zip.GetEntry('AppxManifest.xml').Open())
    try { $identity = ([xml]($reader.ReadToEnd())).Package.Identity } finally { $reader.Dispose() }
    if ($identity.Name -cne 'GianlucaMazza.xllama' -or $identity.Publisher -cne 'CN=xllama-dev' -or
        $identity.Version -cne '1.16.0.0' -or $identity.ProcessorArchitecture -cne 'x64') { throw 'dev identity mismatch' }
    foreach ($v in $vendorPins) {
        $stream = $zip.GetEntry($v.name).Open()
        try { if ((Get-FileHash -InputStream $stream).Hash -ne $v.sha) { throw 'MSIX vendor mismatch' } } finally { $stream.Dispose() }
    }
} finally { $zip.Dispose() }
Run-Native git @('diff','--ignore-submodules=all','--exit-code','--quiet')
Run-Native git @('-C','llama.cpp','diff','--exit-code','--quiet')
$record = [ordered]@{
    schema='streaming-reader-unsigned-v2'; run=$env:GITHUB_RUN_ID; attempt=$env:GITHUB_RUN_ATTEMPT; job=$env:GITHUB_JOB
    head=$env:GITHUB_SHA; source_sha256=$env:SELECTED_SOURCE_LOCK; base=(git rev-parse HEAD); tree=(git write-tree)
    llama=(git -C llama.cpp rev-parse HEAD); patched_llama_tree=(git -C llama.cpp write-tree)
    patch_sha256=(Get-FileHash ../operator/recipe/FULL.patch).Hash.ToLowerInvariant()
    runner_image=$env:ImageVersion; msbuild=$properties; units=$units; patched_vendor=$vendorPins
    build_seconds=$watch.Elapsed.TotalSeconds; signed=$false; deploy=$false; model_runs=0
    reader_tests=@{passed=@('chat-boundary','held-reader','staged-reader','stream-owner');doctest_sha256=$testPin;sha256=(Get-FileHash $junit).Hash.ToLowerInvariant()}
    package=@{name=$packages[0].Name;bytes=$packages[0].Length;sha256=(Get-FileHash $file).Hash.ToLowerInvariant()}
    dependencies=@(Get-ChildItem uwp/packages -Recurse -File -Filter '*.nupkg' | ForEach-Object {
        @{name=$_.Name;bytes=$_.Length;sha256=(Get-FileHash $_.FullName).Hash.ToLowerInvariant()}
    })
}
Copy-Item -LiteralPath $file -Destination $out
$record | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $out 'BUILD-RECEIPT.json') -Encoding utf8
Write-Host "UNSIGNED_MSIX $($record.package.sha256) $($record.package.bytes)"

function Invoke-VerifiedSigning {
# Only run on an isolated, disposable hosted Windows job.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$PrivateRoot,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$SdkBin,
    [ValidateSet('LocalMachine')][string]$PublicTrustScope
)
$ErrorActionPreference = 'Stop'
# Diagnostics are best-effort: no validation/host/stack exception escapes into cleanup.
$script:PhaseStack = $null
try { $script:PhaseStack = [Collections.Generic.Stack[string]]::new() } catch { }
function Write-SigningPhase([string]$State, [string]$Phase) {
    try {
        if ($State -notin @('BEGIN','END') -or $Phase -cnotmatch '^[A-Za-z0-9_.-]{1,80}$') { return }
        if ($State -eq 'BEGIN' -and $null -ne $script:PhaseStack) { $script:PhaseStack.Push($Phase) }
        Write-Host ('[SIGN_PHASE] {0} {1} {2}' -f [DateTime]::UtcNow.ToString('o'),$State,$Phase)
        if ($State -eq 'END' -and $null -ne $script:PhaseStack -and $script:PhaseStack.Count -and $script:PhaseStack.Peek() -eq $Phase) { [void]$script:PhaseStack.Pop() }
    } catch { } # Logging failure must not skip cleanup or change operational outcome.
}
function Write-SigningFailure {
    try {
        $label = if ($null -ne $script:PhaseStack -and $script:PhaseStack.Count) { $script:PhaseStack.Peek() } else { 'UNSCOPED' }
        Write-Host ('[SIGN_PHASE] {0} FAIL {1}' -f [DateTime]::UtcNow.ToString('o'),$label)
        if ($null -ne $script:PhaseStack) { $script:PhaseStack.Clear() }
    } catch { } # No exception/error text is logged, including a logger's own error.
}
try {
Write-SigningPhase BEGIN 'INPUT_PREFLIGHT'
if ($env:OS -ne 'Windows_NT') { throw 'selected disposable Windows lane required' }
Write-SigningPhase BEGIN 'HOSTED_ADMIN_SCOPE'
if ($PublicTrustScope -cne 'LocalMachine') { throw 'explicit LocalMachine PUBLIC-only test trust selection required' }
if ($env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or $env:RUNNER_OS -cne 'Windows') { throw 'selected disposable hosted Windows runner required; no local machine mutation' }
$windowsIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
try {
    $principal = [Security.Principal.WindowsPrincipal]::new($windowsIdentity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'already-elevated runner required; no UAC/elevation/retry' }
} finally { $windowsIdentity.Dispose() }
Write-SigningPhase END 'HOSTED_ADMIN_SCOPE'
function Hash([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Public-Hash($Cert) {
    $h = [Security.Cryptography.SHA256]::Create()
    try { ([BitConverter]::ToString($h.ComputeHash($Cert.RawData))).Replace('-','').ToLowerInvariant() } finally { $h.Dispose() }
}
function Assert-NoChildTools {
    # Calls below are synchronous console invocations; no background process is started.
    # A remaining direct child, or inability to query, prevents cleanup/export.
    Write-SigningPhase BEGIN 'CHILD_OBSERVATION'
    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $PID" -Property ProcessId -OperationTimeoutSec 15 -ErrorAction Stop)
    if ($children.Count -ne 0) { throw 'owned signing call may still be active; retain key/trust, no export' }
Write-SigningPhase END 'CHILD_OBSERVATION'
}
foreach ($path in @($Archive,$PrivateRoot,$Output,$SdkBin)) {
    if (-not [IO.Path]::IsPathRooted($path)) { throw 'absolute job paths required' }
}
if ((Test-Path -LiteralPath $PrivateRoot) -or (Test-Path -LiteralPath $Output)) { throw 'exclusive roots required' }
$signtool = Join-Path $SdkBin 'signtool.exe'
if (-not (Test-Path -LiteralPath $signtool -PathType Leaf)) { throw 'selected SDK unavailable' }
$inputHash = Hash (Join-Path $Archive 'xllama_1.16.0.0_x64.msix')
$receiptHash = Hash (Join-Path $Archive 'BUILD-RECEIPT.json')
$testHash = Hash (Join-Path $Archive 'reader-tests.xml')
New-Item -ItemType Directory -Path $PrivateRoot | Out-Null
$validator = Join-Path $PrivateRoot 'package.py'
@'
"""Verify the exact unsigned input and the payload-preserving signed copy."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import os, struct
SOURCE = "d5e07fa3fb4ba4b512ba038941ff07d87539445fa5ee3e04681900c11461b6a4"
NAME = "xllama_1.16.0.0_x64.msix"
RECEIPT = "BUILD-RECEIPT.json"
CATALOG = "AppxMetadata/CodeIntegrity.cat"
SIGNATURE = "AppxSignature.p7x"
TYPES = "[Content_Types].xml"

def check(ok):
    if not ok:
        raise ValueError("package invariant")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def members(blob, count):
    with zipfile.ZipFile(BytesIO(blob)) as z:
        names = z.namelist()
        check(len(set(x.casefold() for x in names)) == len(names) == count)
        check(sum(i.file_size for i in z.infolist()) < 256 * 1024**2)
        for n in names:
            check(not re.search(r"[\\:]", n) and not set(n.split("/")) & {"", ".", ".."})
        return {n: z.read(n) for n in names}


def original(blob):
    check(0 < len(blob) < 256 * 1024**2)
    data = members(blob, 80)
    check(SIGNATURE not in data and b"appxsignature" not in data[TYPES].lower())
    check(digest("\n".join(sorted(data)).encode())=="1977e11d0641d9469cfc94da8e36d5e472d23d0ae237f2676df8ea2ee715ab94")
    check(digest(data["onnxruntime.dll"])=="f3c2e1cc9a61f67db2dbf45bef626e6e299490548fae5f6f22f89d441e77391e")
    check(digest(data["onnxruntime-genai.dll"])=="711a9538a9cd848e5d41a0dd25e67bb8632e5e69287496797b68c7b29d44d8b4")
    for n,pe in data.items():
        if n.lower().endswith((".exe",".dll")):
            pos=struct.unpack_from("<I",pe,60)[0]
            check(pe[:2]==b"MZ" and pe[pos:pos+6]==b"PE\0\0\x64\x86" and pe[pos+24:pos+26]==b"\x0b\x02")
            if n=="xllama.exe":
                check(struct.unpack_from("<II",pe,pos+24+112+32)==(0,0))
                check(all(k in pe for k in (b"prepare_load", b"binding_invalid", b"persistent_load", b"quarantined", b"prefill mismatch", b"xllama.history.v1", b"history binding", b"xllama.fulltrace.v1", b"xllama.chat.detail.prefix.v1", b"remaining_after_close", b"xllama.decode.window.v1", b"xllama.cache.v1", b"xllama.projection.v1", b"506+91.v1", b"xllama.proof.v1", b"xllama.controlled.v1", b"xllama.cache.layer.v1", b"xllama.logits.v1", b"xllama.memory.v1", b"xllama.fixed.v1", b"xllama.fixed.detail.v1", b"decode_last_sha256")))
    check(any(e.get("Name")=="Microsoft.VCLibs.140.00" and e.get("MinVersion")=="14.0.33519.0"
              for e in ET.fromstring(data["AppxManifest.xml"]).findall(".//{*}PackageDependency")))
    blocks(blob,data)
    root = ET.fromstring(data["AppxManifest.xml"])
    check(root.find("{*}Identity").attrib == dict(Name="GianlucaMazza.xllama",
          Publisher="CN=xllama-dev", Version="1.16.0.0", ProcessorArchitecture="x64"))
    check(root.find(".//{*}Application").attrib == dict(Id="xllama",
          Executable="xllama.exe", EntryPoint="xllama.App"))
    return data


def prepare(archive, target):
    check({q.name for q in archive.iterdir()} == {NAME, RECEIPT, "reader-tests.xml"})
    files = {q.name:q.read_bytes() for q in archive.iterdir()}
    row = json.loads(files[RECEIPT])
    check(row["base"]=="4a498164da462bab08e0ad9141052399dd1c2c38")
    check(os.environ["SELECTED_SOURCE_LOCK"] == SOURCE and re.fullmatch("[0-9a-f]{40}",os.environ["GITHUB_SHA"]))
    check(row["units"]==["moe_expert_stream.cpp","windows_held_reader.cpp","stream_owner.cpp"])
    check(all(row["msbuild"][k]==v for k,v in dict(Configuration="Release",Platform="x64",
          XllamaBackend="unified",XllamaStoreSku="false",XllamaExpectedStream="true").items()))
    check(row["signed"] is False and row["deploy"] is False and row["model_runs"] == 0)
    check((row["run"], row["attempt"], row["job"], row["head"], row["source_sha256"]) ==
          (os.environ["GITHUB_RUN_ID"], "1", "compile", os.environ["GITHUB_SHA"], SOURCE))
    check(row["package"] == {"name": NAME, "sha256": digest(files[NAME]), "bytes": len(files[NAME])})
    check(row["tree"] == "6497907e9651d446c63c5f9784f9035e8ca20a89")
    check(row["llama"] == "8642541b255bfb5dc39cd351a178be09013a55d6")
    check(row["patched_llama_tree"] == "2f4490dd84ba64c1d765f7bf43b2c983e274ee13")
    check(row["msbuild"]["XllamaMoeStreaming"] == "true")
    check(row["schema"] == "streaming-reader-unsigned-v2")
    check(row["patch_sha256"] == "6a3ddd125285d464ed85e72f60f1db79b99398ddd736d1dd6118d40dbac85891")
    check(row["msbuild"]["AppxPackageSigningEnabled"] == row["msbuild"]["SignAssembly"] == "false")
    junit = files["reader-tests.xml"]
    check(all(m in junit for m in [b'PASS fixed token profiles and exact continuation', b'PASS paired proof profiles layer caches and quota', b'PASS chat boundary profiles tails reserve projection history', b'PASS Quit retry before/after close', b'PASS explicit Stop before prepare and binding, no generation, closed', b'PASS Stop and faults, expiry, isolated quarantine, primary reason retained', b'PASS borrowed FILE extent 219312832 rejects 219312831', b'PASS borrowed FILE extent 5155564768 rejects 860597472', b'PASS borrowed FILE extent 14526258464 rejects 10231291168', b'PASS closed failure codes, raw diagnostic excluded']))
    check(row["reader_tests"] == {"passed": ["chat-boundary", "held-reader", "staged-reader", "stream-owner"], "doctest_sha256": "44faa038e9c3f9728efbda143748d01124ea0a27f4bf78f35a15d8fab2e039fb", "sha256": digest(junit)})
    cases = ET.fromstring(junit).findall("testcase")
    check(sorted(case.get("name") for case in cases) == row["reader_tests"]["passed"])
    check(all(c.get("status") == "run" and all(c.find(x) is None for x in ("failure", "error", "skipped")) for c in cases))
    original(files[NAME])
    with target.open("xb") as f:
        f.write(files[NAME])


def types(raw):
    nodes = ET.fromstring(raw)
    check(nodes.tag == "{http://schemas.openxmlformats.org/package/2006/content-types}Types")
    return sorted((e.tag, tuple(sorted(e.attrib.items()))) for e in nodes)


def compare(a, b):
    check(set(b) == set(a) | {SIGNATURE, CATALOG})
    check(b[SIGNATURE].startswith(b"PKCX") and len(b[SIGNATURE]) > 512)
    check(b[CATALOG].startswith(b"0") and len(b[CATALOG]) > 512)
    check(all(a[k] == b[k] for k in a if k != TYPES))
    entries = types(b[TYPES])
    tag = "{http://schemas.openxmlformats.org/package/2006/content-types}Override"
    for part, mime in [(SIGNATURE, "application/vnd.ms-appx.signature"),
                       (CATALOG, "application/vnd.ms-pkiseccat")]:
        entries.remove((tag, (("ContentType", mime), ("PartName", "/" + part))))
    check(entries == types(a[TYPES]))


MANIFEST = "AppxManifest.xml"
BLOCKS = "AppxBlockMap.xml"


def payload(source):
    files = original(source.read_bytes())
    del files[BLOCKS], files[TYPES]
    old = b'<Identity Name="GianlucaMazza.xllama" Publisher="CN=xllama-dev" Version="1.16.0.0" ProcessorArchitecture="x64" />'
    check(files[MANIFEST].count(old) == 1)
    files[MANIFEST] = files[MANIFEST].replace(old, old.replace(b"1.16.0.0", b"1.16.0.8"))
    check(ET.fromstring(files[MANIFEST]).find("{*}Identity").get("Version") == "1.16.0.8")
    return files


def stage(source, directory):
    files = payload(source)
    directory.mkdir()
    for n, data in files.items():
        target = directory / n
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)


def repacked(source, path):
    import base64
    import struct
    check(0 < path.stat().st_size < 256 * 1024**2)
    blob = path.read_bytes()
    data = members(blob, 80)
    files = payload(source)
    check(set(data) == set(files) | {TYPES, BLOCKS})
    check(all(data[k] == v for k, v in files.items()))
    check(types(data[TYPES]) == types(original(source.read_bytes())[TYPES]))
    blocks(blob,data)
    return data


def blocks(blob,data):
    import base64
    files=set(data)-{TYPES,BLOCKS}
    root = ET.fromstring(data[BLOCKS])
    check(root.tag == "{http://schemas.microsoft.com/appx/2010/blockmap}BlockMap")
    check(root.get("HashMethod") == "http://www.w3.org/2001/04/xmlenc#sha256")
    seen = set()
    with zipfile.ZipFile(BytesIO(blob)) as z:
        for item in root.findall("{*}File"):
            n = item.attrib["Name"].replace("\\", "/")
            check(n in files and n not in seen)
            seen.add(n)
            off = z.getinfo(n).header_offset
            check(int(item.attrib["LfhSize"]) == 30 + sum(struct.unpack_from("<HH", blob, off + 26)))
            value = data[n]
            check(int(item.attrib["Size"]) == len(value))
            check([base64.b64decode(x.attrib["Hash"], validate=True).hex() for x in item.findall("{*}Block")] ==
                  [digest(value[i:i+65536]) for i in range(0, len(value), 65536)])
            for x in item.findall("{*}FileHash"):
                check(base64.b64decode(x.attrib["Hash"], validate=True).hex() == digest(value))
    check(seen == set(files))


def verify(source, packed, signed):
    check(packed.stat().st_size < signed.stat().st_size < packed.stat().st_size + 131072)
    compare(repacked(source, packed), members(signed.read_bytes(), 82))


if __name__ == "__main__":
    try:
        mode, *paths = sys.argv[1:]
        {"prepare": prepare, "stage": stage, "packed": repacked, "verify": verify}[mode](*map(Path, paths))
    except Exception:
        sys.exit("Package check refused")
    print("Package check passed", mode)

'@ | Set-Content -LiteralPath $validator -Encoding utf8NoBOM
$original = Join-Path $PrivateRoot 'unsigned.msix'
$copy = Join-Path $PrivateRoot 'xllama_1.16.0.8_x64_signed.msix'
& python -I -S -B $validator prepare $Archive $original
if ($LASTEXITCODE -ne 0 -or (Hash $original) -cne $inputHash) { throw 'unsigned package refused' }
$payload = Join-Path $PrivateRoot 'payload'
$packed = Join-Path $PrivateRoot 'repacked.msix'
$makeappx = Join-Path $SdkBin 'MakeAppx.exe'
if (-not (Test-Path -LiteralPath $makeappx -PathType Leaf)) { throw 'selected packer unavailable' }
& python -I -S -B $validator stage $original $payload
if ($LASTEXITCODE -ne 0) { throw 'version change refused' }
& $makeappx pack /d $payload /p $packed /h SHA256 /no
if ($LASTEXITCODE -ne 0) { throw 'pack failed' }
$packedHash = Hash $packed
& python -I -S -B $validator packed $original $packed
if ($LASTEXITCODE -ne 0 -or (Hash $packed) -cne $packedHash) { throw 'repacked payload mismatch' }
[IO.File]::Copy($packed,$copy,$false)
if ((Hash $copy) -cne $packedHash) { throw 'copy mismatch' }
$tag = 'streaming-owned-sign-' + [Guid]::NewGuid().ToString('N')
Write-SigningPhase BEGIN 'CERT_STORE_SNAPSHOT'
$preMy = @(Get-ChildItem Cert:\CurrentUser\My | ForEach-Object { $_.Thumbprint })
Write-SigningPhase END 'CERT_STORE_SNAPSHOT'
$owned = $null; $thumb = $null; $publicHash = $null; $keyName = $null; $keyProvider = $null
$createAttempted = $false; $trustAttempted = $false; $operationError = $null
$cleanupErrors = @(); $callsReturned = $false; $cleanupProved = $false
Write-SigningPhase END 'INPUT_PREFLIGHT'
try {
    Assert-NoChildTools
    $createAttempted = $true
    # Exactly ONE key/certificate, CurrentUser scope, nonexportable CNG software key.
Write-SigningPhase BEGIN 'KEY_CREATE'
    $owned = New-SelfSignedCertificate -Type Custom -Subject 'CN=xllama-dev' `
        -FriendlyName $tag -CertStoreLocation 'Cert:\CurrentUser\My' `
        -Provider 'Microsoft Software Key Storage Provider' -KeyAlgorithm RSA -KeyLength 2048 `
        -HashAlgorithm SHA256 -KeyUsage DigitalSignature -KeyExportPolicy NonExportable `
        -NotAfter ([DateTime]::UtcNow.AddDays(7)) `
        -TextExtension @('2.5.29.37={text}1.3.6.1.5.5.7.3.3','2.5.29.19={text}')
Write-SigningPhase END 'KEY_CREATE'
Write-SigningPhase BEGIN 'KEY_BINDING'
    if ($preMy -contains $owned.Thumbprint) { throw 'owned certificate unexpectedly pre-existed; no deletion authority' }
    $thumb = $owned.Thumbprint
    $publicHash = Public-Hash $owned
    if ($owned.Subject -cne 'CN=xllama-dev' -or $owned.FriendlyName -ne $tag -or -not $owned.HasPrivateKey) { throw 'new signer binding failed' }
    $rsa = [Security.Cryptography.X509Certificates.RSACertificateExtensions]::GetRSAPrivateKey($owned)
    try {
        if ($rsa -isnot [Security.Cryptography.RSACng] -or $rsa.Key.IsMachineKey -or [int]$rsa.Key.ExportPolicy -ne 0) { throw 'owned CurrentUser nonexportable CNG key required' }
        $keyName = $rsa.Key.KeyName; $keyProvider = $rsa.Key.Provider
    } finally { if ($rsa) { $rsa.Dispose() } }
Write-SigningPhase END 'KEY_BINDING'
    # Export PUBLIC DER only, stripping any private-key association before trust add.
Write-SigningPhase BEGIN 'PUBLIC_TRUST_ADD'
Write-SigningPhase BEGIN 'PUBLIC_DER_EXPORT'
    $publicDer = $owned.Export([Security.Cryptography.X509Certificates.X509ContentType]::Cert)
Write-SigningPhase END 'PUBLIC_DER_EXPORT'
Write-SigningPhase BEGIN 'PUBLIC_CERT_CONSTRUCT'
    $public = [Security.Cryptography.X509Certificates.X509Certificate2]::new($publicDer)
Write-SigningPhase END 'PUBLIC_CERT_CONSTRUCT'
    try {
Write-SigningPhase BEGIN 'PUBLIC_CERT_BINDING'
        if ($public.HasPrivateKey -or (Public-Hash $public) -ne $publicHash) { throw 'public trust object binding failed' }
Write-SigningPhase END 'PUBLIC_CERT_BINDING'
Write-SigningPhase BEGIN 'MACHINE_ROOT_CONSTRUCT'
        $store = [Security.Cryptography.X509Certificates.X509Store]::new('Root','LocalMachine')
Write-SigningPhase END 'MACHINE_ROOT_CONSTRUCT'
        try {
Write-SigningPhase BEGIN 'MACHINE_ROOT_OPEN'
            $store.Open([Security.Cryptography.X509Certificates.OpenFlags]::ReadWrite -bor [Security.Cryptography.X509Certificates.OpenFlags]::OpenExistingOnly)
Write-SigningPhase END 'MACHINE_ROOT_OPEN'
Write-SigningPhase BEGIN 'MACHINE_ROOT_ABSENCE'
            if (@($store.Certificates.Find('FindByThumbprint',$thumb,$false)).Count -ne 0) { throw 'machine trust entry pre-existed; refuse ownership' }
Write-SigningPhase END 'MACHINE_ROOT_ABSENCE'
            # Mark only this exact PUBLIC certificate add attempt after absence proof.
            $trustAttempted = $true
Write-SigningPhase BEGIN 'MACHINE_ROOT_ADD'
            $store.Add($public)
Write-SigningPhase END 'MACHINE_ROOT_ADD'
Write-SigningPhase BEGIN 'MACHINE_ROOT_READBACK'
            $added = @($store.Certificates.Find('FindByThumbprint',$thumb,$false))
            if ($added.Count -ne 1 -or $added[0].HasPrivateKey -or (Public-Hash $added[0]) -ne $publicHash) { throw 'exact PUBLIC machine trust readback failed' }
Write-SigningPhase END 'MACHINE_ROOT_READBACK'
        } finally {
Write-SigningPhase BEGIN 'MACHINE_ROOT_CLOSE'
            $store.Close()
Write-SigningPhase END 'MACHINE_ROOT_CLOSE'
        }
    } finally {
Write-SigningPhase BEGIN 'PUBLIC_CERT_DISPOSE'
        $public.Dispose()
Write-SigningPhase END 'PUBLIC_CERT_DISPOSE'
    }
Write-SigningPhase END 'PUBLIC_TRUST_ADD'
    Assert-NoChildTools
    if ((Hash $copy) -cne $packedHash) { throw 'input changed before signing' }
    Write-SigningPhase BEGIN 'SDK_SIGN'
    & $signtool sign /fd SHA256 /s My /sha1 $thumb $copy
    if ($LASTEXITCODE -ne 0) { throw 'sign failed' }
    Write-SigningPhase END 'SDK_SIGN'
    Assert-NoChildTools
    $signedHash = Hash $copy
    Write-SigningPhase BEGIN 'SDK_VERIFY'
    & $signtool verify /pa /all /v $copy
    if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
    $auth = Get-AuthenticodeSignature -LiteralPath $copy
    if ($auth.Status -ne 'Valid' -or $auth.SignerCertificate.Thumbprint -ne $thumb -or
        (Public-Hash $auth.SignerCertificate) -ne $publicHash) { throw 'signer verification failed' }
    & python -I -S -B $validator verify $original $packed $copy
    if ($LASTEXITCODE -ne 0 -or (Hash $copy) -ne $signedHash) { throw 'payload mismatch' }
    Write-SigningPhase END 'SDK_VERIFY'
    Assert-NoChildTools
    $callsReturned = $true
} catch {
    $operationError = $_
    Write-SigningFailure
} finally {
    # Cleanup only after synchronous calls unwind AND no owned child remains.
    # Abrupt worker/job kill cannot promise finally: no cleanup/export success inferred.
Write-SigningPhase BEGIN 'CLEANUP'
    $terminal = $false
    try { Assert-NoChildTools; $terminal = $true } catch { $cleanupErrors += 'TOOL_TERMINAL_UNKNOWN'; Write-SigningFailure }
    if ($terminal -and $thumb) {
        if ($trustAttempted) {
            try {
Write-SigningPhase BEGIN 'OWNED_TRUST_REMOVE'
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_CONSTRUCT'
                $store = [Security.Cryptography.X509Certificates.X509Store]::new('Root','LocalMachine')
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_CONSTRUCT'
                try {
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_OPEN'
                    $store.Open([Security.Cryptography.X509Certificates.OpenFlags]::ReadWrite -bor [Security.Cryptography.X509Certificates.OpenFlags]::OpenExistingOnly)
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_OPEN'
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_FIND'
                    $matches = @($store.Certificates.Find('FindByThumbprint',$thumb,$false))
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_FIND'
                    foreach ($item in $matches) {
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_BINDING'
                        if ((Public-Hash $item) -ne $publicHash -or $item.HasPrivateKey) { throw 'foreign machine trust entry; refuse removal' }
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_BINDING'
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_REMOVE'
                        $store.Remove($item)
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_REMOVE'
                    }
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_ABSENCE'
                    if (@($store.Certificates.Find('FindByThumbprint',$thumb,$false)).Count -ne 0) { throw 'owned machine trust removal unproven' }
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_ABSENCE'
                } finally {
Write-SigningPhase BEGIN 'CLEAN_MACHINE_ROOT_CLOSE'
                    $store.Close()
Write-SigningPhase END 'CLEAN_MACHINE_ROOT_CLOSE'
                }
                # Reopen both views READ ONLY after removal. Never delete CurrentUser roots.
                foreach ($view in @('LocalMachine','CurrentUser')) {
Write-SigningPhase BEGIN ('CLEAN_ROOT_VERIFY_CONSTRUCT_' + $view)
                    $verifyStore = [Security.Cryptography.X509Certificates.X509Store]::new('Root',$view)
Write-SigningPhase END ('CLEAN_ROOT_VERIFY_CONSTRUCT_' + $view)
                    try {
Write-SigningPhase BEGIN ('CLEAN_ROOT_VERIFY_OPEN_' + $view)
                        $verifyStore.Open([Security.Cryptography.X509Certificates.OpenFlags]::ReadOnly -bor [Security.Cryptography.X509Certificates.OpenFlags]::OpenExistingOnly)
Write-SigningPhase END ('CLEAN_ROOT_VERIFY_OPEN_' + $view)
Write-SigningPhase BEGIN ('CLEAN_ROOT_VERIFY_ABSENCE_' + $view)
                        if (@($verifyStore.Certificates.Find('FindByThumbprint',$thumb,$false)).Count -ne 0) { throw 'owned public test trust still visible; no export' }
Write-SigningPhase END ('CLEAN_ROOT_VERIFY_ABSENCE_' + $view)
                    } finally {
Write-SigningPhase BEGIN ('CLEAN_ROOT_VERIFY_CLOSE_' + $view)
                        $verifyStore.Close()
Write-SigningPhase END ('CLEAN_ROOT_VERIFY_CLOSE_' + $view)
                    }
                }
Write-SigningPhase END 'OWNED_TRUST_REMOVE'
            } catch { $cleanupErrors += 'OWNED_PUBLIC_TRUST_CLEANUP_UNPROVEN'; Write-SigningFailure }
        }
        try {
Write-SigningPhase BEGIN 'OWNED_KEY_REMOVE'
            $ownedPath = "Cert:\CurrentUser\My\$thumb"
            if (Test-Path -LiteralPath $ownedPath) {
                $current = Get-Item -LiteralPath $ownedPath
                if ((Public-Hash $current) -ne $publicHash -or $current.FriendlyName -ne $tag -or $preMy -contains $thumb) { throw 'foreign signer entry; refuse removal' }
                Remove-Item -LiteralPath $ownedPath -DeleteKey -Force -Confirm:$false -ErrorAction Stop
            }
            if (Test-Path -LiteralPath $ownedPath) { throw 'owned signer entry remains' }
            if (-not $keyName -or -not $keyProvider -or [Security.Cryptography.CngKey]::Exists($keyName,$keyProvider)) { throw 'owned private key deletion unproven' }
Write-SigningPhase END 'OWNED_KEY_REMOVE'
        } catch { $cleanupErrors += 'OWNED_PRIVATE_KEY_CLEANUP_UNPROVEN'; Write-SigningFailure }
    } elseif ($createAttempted) { $cleanupErrors += 'KEY_CREATION_OR_TERMINAL_STATE_UNKNOWN_RETAIN' }
    if ($owned) { $owned.Dispose() }
    $cleanupProved = $terminal -and $thumb -and $cleanupErrors.Count -eq 0
    [ordered]@{ schema='streaming-owned-signing-cleanup-v1'; signer_thumbprint=$thumb;
        public_trust_scope='LocalMachine/Root'; private_key_scope='CurrentUser/My';
        calls_returned=$callsReturned; terminal_children_absent=$terminal; cleanup_proved=$cleanupProved;
        errors=$cleanupErrors; private_key_exported=$false; device_mutations=0
    } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $PrivateRoot 'OWNED-CLEANUP.json') -Encoding utf8
Write-SigningPhase END 'CLEANUP'
}
if ($operationError) { throw $operationError }
if (-not $callsReturned -or -not $cleanupProved) { throw 'signature or exact owned cleanup incomplete; no export/retry' }
Write-SigningPhase BEGIN 'PUBLIC_EXPORT'
if ((Hash $copy) -ne $signedHash -or (Hash $original) -ne $inputHash -or (Hash $packed) -ne $packedHash) { throw 'changed package' }
New-Item -ItemType Directory -Path $Output | Out-Null
$cer = Join-Path $Output 'xllama-dev.cer'
[IO.File]::WriteAllBytes($cer,$publicDer)
$package = Join-Path $Output 'xllama_1.16.0.8_x64_signed.msix'
[IO.File]::Copy($copy,$package,$false)
if ((Hash $cer) -ne $publicHash -or (Hash $package) -ne $signedHash) { throw 'export mismatch' }
[ordered]@{
    schema='xllama-streaming-built-and-signed-v1'
    run=$env:GITHUB_RUN_ID; attempt=$env:GITHUB_RUN_ATTEMPT; job=$env:GITHUB_JOB
    head=$env:GITHUB_SHA; source_sha256=$env:SELECTED_SOURCE_LOCK
    build_receipt_sha256=$receiptHash; junit_sha256=$testHash
    unsigned_sha256=$inputHash; signed_sha256=$signedHash; signed_bytes=(Get-Item $package).Length
    name='GianlucaMazza.xllama'; publisher='CN=xllama-dev'; version='1.16.0.8'; arch='x64'
    signer_thumbprint=$thumb; certificate_sha256=$publicHash
    sdk='10.0.22621.0'; signtool_exit=0; authenticode='Valid'; cleanup_proved=$cleanupProved
    private_key_exported=$false; repacked=$true; packaged_from_version='1.16.0.0'; repacked_sha256=$packedHash; device_mutations=0
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $Output 'SIGNING-RECEIPT.json') -Encoding utf8NoBOM
foreach ($name in @('BUILD-RECEIPT.json','reader-tests.xml')) {
    Copy-Item -LiteralPath (Join-Path $Archive $name) -Destination $Output
}
if ((Hash (Join-Path $Output 'BUILD-RECEIPT.json')) -ne $receiptHash -or
    (Hash (Join-Path $Output 'reader-tests.xml')) -ne $testHash) { throw 'receipt changed' }
foreach ($item in @(@{path=$original;name='xllama_1.16.0.0_x64.msix';sha=$inputHash},
                     @{path=$packed;name='xllama_1.16.0.8_x64.msix';sha=$packedHash})) {
    $dst = Join-Path $Output $item.name
    [IO.File]::Copy($item.path,$dst,$false)
    if ((Hash $dst) -ne $item.sha) { throw 'exported unsigned changed' }
}
if (@(Get-ChildItem -Force -LiteralPath $Output).Count -ne 7) { throw 'unexpected public inventory' }
Write-SigningPhase END 'PUBLIC_EXPORT'
} catch {
    $originalSigningError = $_
    Write-SigningFailure
    throw $originalSigningError
}

}
Set-Location $env:GITHUB_WORKSPACE
$params = @{
    Archive = $out
    PrivateRoot = Join-Path $env:RUNNER_TEMP 'private-copy'
    Output = Join-Path $env:RUNNER_TEMP 'verified-output'
    SdkBin = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin/10.0.22621.0/x64'
    PublicTrustScope = 'LocalMachine'
}
Invoke-VerifiedSigning @params

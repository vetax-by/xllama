// SPDX-License-Identifier: MIT
// Windows desktop SDK smoke test. Three bytes, no models or app state.
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include "uwp/windows_held_reader.h"
#include <windows.h>

using namespace xllama::uwp;
int main() {
    wchar_t base[MAX_PATH + 1]{};
    const auto n = GetTempPathW(MAX_PATH, base);
    if (!n || n >= MAX_PATH)
        return 1;
    wchar_t path[MAX_PATH + 1]{};
    if (!GetTempFileNameW(base, L"rdr", 0, path))
        return 2;
    struct Cleanup {
        const wchar_t* name;
        ~Cleanup() {
            DeleteFileW(name);
        }
    } cleanup{path};
    {
        HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return 3;
        DWORD size = 0;
        bool ok = WriteFile(file, "abc", 3, &size, nullptr) != FALSE;
        if (!CloseHandle(file) || !ok || size != 3)
            return 4;
    }
    const auto limit = Clock::now() + std::chrono::seconds(20);
    std::atomic_bool stopped{false};
    auto hash = [&](FILE* f, uint64_t count) { return digest_file(f, count, stopped, limit); };
    ExpectedFile abc{3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"};
    {
        auto source = open_windows_input_candidate(path, abc, hash, limit, 1, 3);
        auto reader = source.make_reader(3);
        unsigned char dst[3]{};
        if (reader->read(0, dst, 3) != 3 || std::memcmp(dst, "abc", 3) != 0)
            return 5;
        source.control->request_stop(1);
        try {
            reader->read(1, dst, 1);
            return 6;
        } catch (const StoppedRead&) {
        }
        if (!source.control->renew(2, limit) || reader->read(2, dst, 1) != 1 || dst[0] != 'c')
            return 7;
        reader.reset();
        if (!source.control->drain_to_terminal())
            return 8;
    }
    abc.sha256[0] = '0';
    try {
        open_windows_input_candidate(path, abc, hash, limit, 1, 3);
        return 9;
    } catch (const std::runtime_error&) {
        return 0;
    }
}

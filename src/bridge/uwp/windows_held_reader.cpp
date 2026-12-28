// SPDX-License-Identifier: MIT
#if !defined(_WIN32)
    #error "Windows implementation requires Windows/UWP SDK"
#endif
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include "windows_held_reader.h"
#include <algorithm>
#include <fcntl.h>
#include <io.h>
#include <iomanip>
#include <sstream>
#include <system_error>
#include <windows.h>

namespace xllama::uwp {
namespace {
[[noreturn]] void winfail(const char* what) {
    const DWORD error = GetLastError();
    throw std::system_error(static_cast<int>(error), std::system_category(), what);
}
struct Handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    Handle() = default;
    explicit Handle(HANDLE h) : value(h) {}
    Handle(Handle&& o) noexcept : value(o.release()) {}
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) {
            if (value != INVALID_HANDLE_VALUE && value != nullptr)
                CloseHandle(value);
            value = o.release();
        }
        return *this;
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() {
        if (value != INVALID_HANDLE_VALUE && value != nullptr)
            CloseHandle(value);
    }
    HANDLE release() noexcept {
        auto h = value;
        value = INVALID_HANDLE_VALUE;
        return h;
    }
};
struct Identity {
    FILE_ID_INFO id{};
    FILE_STANDARD_INFO standard{};
    FILE_BASIC_INFO basic{};
};
bool inspect(HANDLE h, Identity& out) noexcept {
    FILE_ATTRIBUTE_TAG_INFO tag{};
    return GetFileType(h) == FILE_TYPE_DISK &&
           GetFileInformationByHandleEx(h, FileIdInfo, &out.id, sizeof(out.id)) &&
           GetFileInformationByHandleEx(h, FileStandardInfo, &out.standard, sizeof(out.standard)) &&
           GetFileInformationByHandleEx(h, FileBasicInfo, &out.basic, sizeof(out.basic)) &&
           GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
           !(tag.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) &&
           !out.standard.Directory && !out.standard.DeletePending &&
           out.standard.NumberOfLinks == 1 && out.standard.EndOfFile.QuadPart > 0;
}
bool same(const Identity& a, const Identity& b) noexcept {
    return a.id.VolumeSerialNumber == b.id.VolumeSerialNumber &&
           std::memcmp(a.id.FileId.Identifier, b.id.FileId.Identifier,
                       sizeof(a.id.FileId.Identifier)) == 0 &&
           a.standard.EndOfFile.QuadPart == b.standard.EndOfFile.QuadPart &&
           a.basic.CreationTime.QuadPart == b.basic.CreationTime.QuadPart &&
           a.basic.LastWriteTime.QuadPart == b.basic.LastWriteTime.QuadPart &&
           a.basic.ChangeTime.QuadPart == b.basic.ChangeTime.QuadPart;
}
struct FileOwner final {
    FILE* file = nullptr;
    Handle async_file;
    Identity identity{};
    std::shared_ptr<TurnGate> gate;
    std::mutex factory_mutex;
    bool reader_created = false;
    ~FileOwner() {
        if (file)
            std::fclose(file);
    }
    bool stable() const noexcept {
        Identity a{}, b{};
        auto sync = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(file)));
        return inspect(sync, a) && inspect(async_file.value, b) && same(a, identity) &&
               same(b, identity);
    }
};
class WindowsIo {
    std::shared_ptr<FileOwner> file_;
    Handle event_;
    OVERLAPPED operation_{};
    bool pending_ = false;

  public:
    explicit WindowsIo(std::shared_ptr<FileOwner> file)
        : file_(std::move(file)),
          event_(CreateEventExW(nullptr, nullptr, CREATE_EVENT_MANUAL_RESET, EVENT_ALL_ACCESS)) {
        if (!event_.value)
            winfail("CreateEventExW");
    }
    WindowsIo(WindowsIo&&) = default;
    WindowsIo(const WindowsIo&) = delete;
    bool identity() const noexcept {
        return !pending_ && file_->stable();
    }
    IoResult start(uint64_t offset, unsigned char* stage, size_t bytes) noexcept {
        if (pending_)
            return {false, 0, ERROR_INVALID_PARAMETER};
        if (bytes > MAXDWORD)
            return {true, 0, ERROR_INVALID_PARAMETER};
        if (!ResetEvent(event_.value))
            return {true, 0, GetLastError()};
        operation_ = {};
        operation_.Offset = static_cast<DWORD>(offset);
        operation_.OffsetHigh = static_cast<DWORD>(offset >> 32);
        operation_.hEvent = event_.value;
        // For asynchronous handles, ReadFile's byte-count pointer is NULL.
        // Even immediate success is collected through the same completion path.
        if (ReadFile(file_->async_file.value, stage, static_cast<DWORD>(bytes), nullptr,
                     &operation_)) {
            pending_ = true;
            return {false, 0, 0};
        }
        const DWORD error = GetLastError();
        if (error != ERROR_IO_PENDING)
            return {true, 0, error};
        pending_ = true;
        return {false, 0, 0};
    }
    void cancel() noexcept {
        // ERROR_NOT_FOUND can race completion; neither it nor success is a drain proof.
        if (pending_)
            (void)CancelIoEx(file_->async_file.value, &operation_);
    }
    IoResult poll(uint32_t milliseconds) noexcept {
        DWORD done = 0;
        if (GetOverlappedResultEx(file_->async_file.value, &operation_, &done, milliseconds,
                                  FALSE)) {
            pending_ = false;
            return {true, done, 0};
        }
        const DWORD error = GetLastError();
        if (error == WAIT_TIMEOUT || error == ERROR_IO_INCOMPLETE || error == WAIT_IO_COMPLETION)
            return {false, 0, 0};
        // Only the kernel-signalled, private manual-reset event permits error
        // completion. Unexpected API/wait failure with no signal stays UNKNOWN.
        if (WaitForSingleObjectEx(event_.value, 0, FALSE) == WAIT_OBJECT_0) {
            pending_ = false;
            return {true, done, error, error == ERROR_OPERATION_ABORTED};
        }
        return {false, 0, error ? error : ERROR_INVALID_DATA};
    }
};
using FileCore = StagedReaderCore<WindowsIo>;

using FileControl = HeldControl<FileOwner, FileCore>;
using PlatformReader = StagedFileReader<FileCore>;
Handle open_file(const std::wstring& path, bool overlapped) {
    CREATEFILE2_EXTENDED_PARAMETERS p{};
    p.dwSize = sizeof(p);
    p.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
    p.dwFileFlags = FILE_FLAG_OPEN_REPARSE_POINT | (overlapped ? FILE_FLAG_OVERLAPPED : 0);
    Handle result(CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &p));
    if (result.value == INVALID_HANDLE_VALUE)
        winfail("CreateFile2 read/share-read");
    return result;
}
} // namespace
WindowsInputCandidate open_windows_input_candidate(const std::wstring& path,
                                                   const ExpectedFile& expected,
                                                   const ValidateHeldFile& validate,
                                                   Clock::time_point deadline, uint64_t turn,
                                                   size_t stage_ceiling) {
    if (!turn || path.empty() || path.find(L'\0') != std::wstring::npos || !expected.bytes ||
        expected.sha256.size() != 64 || !validate || !stage_ceiling ||
        stage_ceiling > staged::stage_limit || deadline <= Clock::now() ||
        !std::all_of(expected.sha256.begin(), expected.sha256.end(),
                     [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }))
        throw std::invalid_argument("explicit Windows held-source admission required");
    auto owner = std::make_shared<FileOwner>();
    owner->gate = std::make_shared<TurnGate>(turn, deadline);
    Handle sync;
    try {
        sync = open_file(path, false);
    } catch (const std::system_error& e) {
        if (e.code().value() == ERROR_FILE_NOT_FOUND || e.code().value() == ERROR_PATH_NOT_FOUND)
            throw MissingInput(e.code(), "initial file open");
        throw;
    }
    owner->async_file = open_file(path, true);
    Identity second{};
    if (!inspect(sync.value, owner->identity) || !inspect(owner->async_file.value, second) ||
        !same(owner->identity, second) ||
        static_cast<uint64_t>(owner->identity.standard.EndOfFile.QuadPart) != expected.bytes)
        throw std::runtime_error("held loader/Reader files do not match expected identity/size");
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(sync.value), _O_RDONLY | _O_BINARY);
    if (fd == -1)
        throw std::runtime_error("_open_osfhandle");
    sync.release(); // descriptor now owns original synchronous HANDLE
    owner->file = _fdopen(fd, "rb");
    if (!owner->file) {
        _close(fd);
        throw std::runtime_error("_fdopen");
    }
    // Hashing is supplied by the trusted admission caller, never pathname re-open.
    const auto start = Clock::now();
    const auto actual = validate(owner->file, expected.bytes);
    const auto hash_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    if (actual.bytes_checked != expected.bytes || actual.sha256 != expected.sha256 ||
        !owner->stable() || _fseeki64(owner->file, 0, SEEK_SET) != 0 || Clock::now() >= deadline)
        throw std::runtime_error("whole held-file validation failed");
    std::ostringstream id;
    id << std::hex << owner->identity.id.VolumeSerialNumber << ':';
    for (auto v : owner->identity.id.FileId.Identifier)
        id << std::setw(2) << std::setfill('0') << static_cast<unsigned>(v);
    WindowsInputCandidate result;
    result.file = owner->file;
    result.file_anchor = owner;
    auto control = std::make_shared<FileControl>(owner);
    result.admission_anchor = owner;
    result.control = control;
    result.admission = {expected.bytes, expected.sha256, static_cast<uint64_t>(hash_ns), id.str()};
    result.validate_terminal = [owner](FILE* file, uint64_t expected_turn) {
        if (file != owner->file || !owner->stable())
            throw std::runtime_error("Windows held binding invalid");
        const auto state = owner->gate->snapshot();
        if (state.turn != expected_turn || Clock::now() >= state.deadline)
            throw std::runtime_error("Windows held binding stale or expired");
    };
    result.validate_binding = [owner, check = result.validate_terminal](FILE* file,
                                                                        uint64_t expected_turn) {
        check(file, expected_turn);
        const auto state = owner->gate->snapshot();
        if (state.turn != expected_turn || state.stopped || Clock::now() >= state.deadline)
            throw std::runtime_error("Windows held file stopped or stale");
    };
    result.make_reader = [owner, control,
                          stage_ceiling](size_t required) -> std::shared_ptr<WindowsReader> {
        std::lock_guard<std::mutex> guard(owner->factory_mutex);
        if (owner->reader_created || owner->gate->snapshot().stopped || !required ||
            required > stage_ceiling || !owner->stable())
            throw std::runtime_error("single bounded Reader admission");
        auto core = std::make_shared<FileCore>(
            WindowsIo(owner), static_cast<uint64_t>(owner->identity.standard.EndOfFile.QuadPart),
            required, owner->gate);
        auto reader = std::make_shared<PlatformReader>(core);
        std::atomic_store(&control->core, core);
        owner->reader_created = true;
        return reader;
    };
    return result;
}
} // namespace xllama::uwp

#include <bcrypt.h>
namespace xllama::uwp {
ValidationResult digest_file(FILE* f, uint64_t bytes, const std::atomic_bool& stopped,
                             Clock::time_point deadline) {
    struct Hash {
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        BCRYPT_HASH_HANDLE state = nullptr;
        ~Hash() {
            if (state)
                BCryptDestroyHash(state);
            if (algorithm)
                BCryptCloseAlgorithmProvider(algorithm, 0);
        }
    } hash;
    if (BCryptOpenAlgorithmProvider(&hash.algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
        BCryptCreateHash(hash.algorithm, &hash.state, nullptr, 0, nullptr, 0, 0) < 0)
        throw std::runtime_error("BCrypt SHA256 setup");
    std::vector<unsigned char> chunk(1024 * 1024);
    for (uint64_t at = 0; at < bytes;) {
        const auto n = static_cast<ULONG>((std::min<uint64_t>)(chunk.size(), bytes - at));
        if (stopped || Clock::now() >= deadline || fread(chunk.data(), 1, n, f) != n ||
            BCryptHashData(hash.state, chunk.data(), n, 0) < 0)
            throw std::runtime_error("held SHA256 read");
        at += n;
    }
    unsigned char digest[32];
    if (fgetc(f) != EOF || ferror(f) || !feof(f) ||
        BCryptFinishHash(hash.state, digest, sizeof digest, 0) < 0)
        throw std::runtime_error("held SHA256 finish");
    std::ostringstream hex;
    for (unsigned char b : digest)
        hex << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    return {bytes, hex.str()};
}
} // namespace xllama::uwp

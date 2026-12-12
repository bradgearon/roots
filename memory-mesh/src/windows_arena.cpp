#include "roots/windows_arena.hpp"
#include <objbase.h>
#include <system_error>
namespace roots::memory {
static void winfail(const char* operation) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}
file_arena::file_arena(const std::filesystem::path& directory, std::size_t bytes, const policy& p) {
    p.validate();
    if (!bytes || bytes > p.arena_mib * MiB) throw std::invalid_argument("Arena exceeds configured per-allocation cap");
    std::filesystem::create_directories(directory);
    GUID guid{};
    if (FAILED(CoCreateGuid(&guid))) throw std::runtime_error("CoCreateGuid failed");
    wchar_t name[40]{};
    if (!StringFromGUID2(guid,name,40)) throw std::runtime_error("StringFromGUID2 failed");
    const auto path = directory / (std::wstring(L"roots-arena-") + name + L".bin");
    try {
        file_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr,
            CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) winfail("CreateFileW");
        LARGE_INTEGER end{}; end.QuadPart = static_cast<LONGLONG>(bytes);
        if (!SetFilePointerEx(file_,end,nullptr,FILE_BEGIN) || !SetEndOfFile(file_)) winfail("SetEndOfFile");
        section_ = CreateFileMappingW(file_,nullptr,PAGE_READWRITE,0,0,nullptr);
        if (!section_) winfail("CreateFileMappingW");
        view_ = MapViewOfFile(section_,FILE_MAP_READ | FILE_MAP_WRITE,0,0,bytes);
        if (!view_) winfail("MapViewOfFile");
        size_ = bytes;
    } catch (...) { cleanup(); throw; }
}
void file_arena::cleanup() noexcept {
    if (view_) UnmapViewOfFile(view_);
    if (section_) CloseHandle(section_);
    if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    view_ = nullptr; section_ = nullptr; file_ = INVALID_HANDLE_VALUE; size_ = 0;
}
void file_arena::flush() {
    if (!FlushViewOfFile(view_,size_)) winfail("FlushViewOfFile");
    if (!FlushFileBuffers(file_)) winfail("FlushFileBuffers");
}
}

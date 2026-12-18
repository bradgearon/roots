# Pinned seekable llama_file extension; never edit the upstream checkout.
set(map_file "${ROOTS_LLAMA_SOURCE}/src/llama-mmap.cpp")
file(READ "${map_file}" map_source)
function(roots_map_replace old new)
  string(FIND "${map_source}" "${old}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "RootsMap pinned llama_file anchor changed: ${old}")
  endif()
  string(REPLACE "${old}" "${new}" map_source "${map_source}")
  set(map_source "${map_source}" PARENT_SCOPE)
endfunction()
roots_map_replace([=[struct llama_file::impl {]=] [=[struct llama_file::impl {
    std::unique_ptr<roots::memory::rootsmap_reader> roots_map;
    mutable size_t roots_pos = 0;
    bool open_roots_map(const char * fname, const char * mode) {
        if (!roots::model_bytes::is_map(fname)) return false;
        if (std::strcmp(mode, "rb") != 0) throw std::runtime_error("RootsMap is read-only");
        roots_map = roots::model_bytes::open_map(std::filesystem::u8path(fname));
        if (roots_map->size() > SIZE_MAX) throw std::runtime_error("RootsMap extent");
        size = static_cast<size_t>(roots_map->size());
        return true;
    }
    void roots_seek(size_t offset, int whence) const {
        if (whence == SEEK_SET) {
            if (offset > size) throw std::runtime_error("RootsMap seek extent");
            roots_pos = offset; return;
        }
        if (whence != SEEK_CUR && whence != SEEK_END) throw std::runtime_error("RootsMap seek mode");
        const auto base = whence == SEEK_CUR ? roots_pos : size;
        if (offset > SIZE_MAX / 2) {
            const auto back = size_t(0) - offset;
            if (back > base) throw std::runtime_error("RootsMap seek extent");
            roots_pos = base - back;
        } else {
            if (offset > size - base) throw std::runtime_error("RootsMap seek extent");
            roots_pos = base + offset;
        }
    }
    void roots_read(void * ptr, size_t len) {
        roots_map->read_at(roots_pos, ptr, len); roots_pos += len;
    }]=])
roots_map_replace([=[        fp = ggml_fopen(fname, mode);]=] [=[        if (open_roots_map(fname, mode)) return;
        fp = ggml_fopen(fname, mode);]=])
roots_map_replace([=[const bool use_direct_io = false) : fname(fname) {]=] [=[const bool use_direct_io = false) : fname(fname) {
        if (open_roots_map(fname, mode)) return;]=])
roots_map_replace([=[        } else if (owns_fp) {
            std::fclose(fp);]=] [=[        } else if (owns_fp && fp) {
            std::fclose(fp);]=])
roots_map_replace([=[size_t llama_file::tell() const { return pimpl->tell(); }]=] [=[size_t llama_file::tell() const { return pimpl->roots_map ? pimpl->roots_pos : pimpl->tell(); }]=])
roots_map_replace([=[bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }]=] [=[bool llama_file::has_direct_io() const { return !pimpl->roots_map && pimpl->has_direct_io(); }]=])
roots_map_replace([=[int llama_file::file_id() const {]=] [=[int llama_file::file_id() const {
    if (pimpl->roots_map) throw std::runtime_error("RootsMap has no single mmap file descriptor");]=])
roots_map_replace([=[void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }]=] [=[void llama_file::seek(size_t offset, int whence) const { if (pimpl->roots_map) pimpl->roots_seek(offset, whence); else pimpl->seek(offset, whence); }]=])
roots_map_replace([=[void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }]=] [=[void llama_file::read_raw(void * ptr, size_t len) { if (pimpl->roots_map) pimpl->roots_read(ptr, len); else pimpl->read_raw(ptr, len); }]=])
roots_map_replace([=[void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }]=] [=[void llama_file::read_raw_unsafe(void * ptr, size_t len) { read_raw(ptr, len); }]=])
roots_map_replace([=[void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }]=] [=[void llama_file::read_raw_unsafe(void * ptr, size_t len) { if (pimpl->roots_map) pimpl->roots_read(ptr, len); else pimpl->read_raw_unsafe(ptr, len); }]=])
roots_map_replace([=[uint32_t llama_file::read_u32() { return pimpl->read_u32(); }]=] [=[uint32_t llama_file::read_u32() { uint32_t v; read_raw(&v, sizeof(v)); return v; }]=])
roots_map_replace([=[void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }]=] [=[void llama_file::write_raw(const void * ptr, size_t len) const { if (pimpl->roots_map) throw std::runtime_error("RootsMap is read-only"); pimpl->write_raw(ptr, len); }]=])
roots_map_replace([=[void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }]=] [=[void llama_file::write_u32(uint32_t val) const { write_raw(&val, sizeof(val)); }]=])
set(map_generated "${CMAKE_CURRENT_BINARY_DIR}/roots-map-llama-mmap.cpp")
file(WRITE "${map_generated}.tmp" "#include \"roots-model-byte-source.h\"\n${map_source}")
configure_file("${map_generated}.tmp" "${map_generated}" COPYONLY)
set_source_files_properties("${map_file}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${map_generated}")
target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ROOTS_LLAMA_SOURCE}/src")
find_package(Threads REQUIRED)
target_link_libraries(llama PRIVATE Threads::Threads)
if(WIN32)
  target_compile_definitions(llama PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${map_file}" "${CMAKE_CURRENT_LIST_FILE}")

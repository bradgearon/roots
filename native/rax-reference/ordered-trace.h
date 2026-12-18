#pragma once
// Opt-in CPU timeline; no GPU synchronization added. All timestamps are
// monotonic nanoseconds relative to trace open, not GPU execution time.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <atomic>
#include <thread>
#include <cstdint>
#include <stdexcept>
#include <functional>
namespace roots::rax2::ordered {
using Clock=std::chrono::steady_clock;
inline std::atomic<bool> enabled{false};
inline std::mutex mutex;
inline std::ofstream output;
inline Clock::time_point origin;
inline std::uint64_t sequence=0,span_sequence=0;
inline thread_local std::int64_t position=-1;
inline thread_local const char* phase="startup_or_boundary";
inline void open(const char* path){
    if(!path||!*path)return;
    output.open(std::filesystem::u8path(path),std::ios::out|std::ios::trunc);
    if(!output)throw std::runtime_error("cannot open ordered trace");
    origin=Clock::now();
    output<<"seq\tspan\tedge\tt_ns\tthread\tphase\tposition\tstage\tamount\n";
    enabled.store(true,std::memory_order_release);
}
inline void flush() noexcept {
    if(!enabled.load(std::memory_order_acquire))return;
    try{std::lock_guard<std::mutex> guard(mutex);output.flush();}catch(...){}
}
inline std::uint64_t event(std::uint64_t id,const char* edge,const char* stage,std::uint64_t amount) noexcept {
    try{
        const auto t=Clock::now();
        std::lock_guard<std::mutex> guard(mutex);
        if(!id)id=++span_sequence;
        output<<++sequence<<'\t'<<id<<'\t'<<edge<<'\t'
            <<std::chrono::duration_cast<std::chrono::nanoseconds>(t-origin).count()<<'\t'
            <<std::hash<std::thread::id>{}(std::this_thread::get_id())<<'\t'
            <<phase<<'\t'<<position<<'\t'<<stage<<'\t'<<amount<<'\n';
        return id;
    }catch(...){return 0;}
}
struct Scope{
    const char* stage;std::uint64_t amount,id=0;
    explicit Scope(const char* s,std::uint64_t a=0) noexcept:stage(s),amount(a){
        if(enabled.load(std::memory_order_relaxed))id=event(0,"begin",stage,amount);
    }
    ~Scope(){if(id)event(id,"end",stage,amount);}
    Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
};
struct Position{
    std::int64_t old=position;const char* old_phase=phase;
    Position(std::int64_t p,const char* name) noexcept {position=p;phase=name;}
    ~Position(){position=old;phase=old_phase;}
};
}
#define ROOTS_ORDER_CALL(name,expression) ([&]() -> decltype(auto) { ::roots::rax2::ordered::Scope roots_order_scope(name); return (expression); }())
#define ROOTS_ORDER_SCOPE(name,amount) ::roots::rax2::ordered::Scope roots_order_scope(name,amount)

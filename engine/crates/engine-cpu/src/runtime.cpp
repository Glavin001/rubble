// engine-cpu's runtime: runs the lanes of a workgroup of a Slang kernel compiled to C++
// (engine-slang-build cpp_layout) on one OS thread.
//
// RUBBLE_CPU_THREADS=<n> (default 1) runs a dispatch's workgroups on n OS threads, the
// caller and n-1 workers that take chunks of workgroups in turn. Workgroups of one
// dispatch are independent on a GPU too (in any order, at once); their atomics are the
// shim's relaxed C++ atomics and the dispatch returns once every workgroup is done.
//
// Lanes run on guarded fiber stacks, never the caller's (Slang puts a lane's arrays on
// the stack). A kernel without barriers runs every lane in turn on one fiber. In a
// kernel with barriers each lane is a fiber: the scheduler resumes every lane that is
// not finished in turn, and each runs until its next barrier (rubble_cpu_barrier) or its
// end, so every lane reaches barrier n before any lane passes it, as on a GPU. The
// context switch saves the callee-saved registers and the floating-point control
// words (x86-64 SysV, AArch64; Linux and macOS).
//
// RUBBLE_CPU_SHUFFLE=<seed> resumes the lanes in a different random order at every
// barrier: a kernel whose results depend on the lanes' order between barriers (a
// race on a GPU) gives different results run to run.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#define RUBBLE_SYM(x) "_" #x
#else
#define RUBBLE_SYM(x) #x
#endif

extern "C" void rubble_ctx_switch(void** save_sp, void* to_sp);
extern "C" void rubble_fiber_trampoline();

#if defined(__x86_64__)
asm(".text\n"
    ".p2align 4\n"
    ".globl " RUBBLE_SYM(rubble_ctx_switch) "\n" RUBBLE_SYM(rubble_ctx_switch) ":\n"
    "    pushq %rbp\n"
    "    pushq %rbx\n"
    "    pushq %r12\n"
    "    pushq %r13\n"
    "    pushq %r14\n"
    "    pushq %r15\n"
    "    subq $8, %rsp\n"
    "    stmxcsr (%rsp)\n"
    "    fnstcw 4(%rsp)\n"
    "    movq %rsp, (%rdi)\n"
    "    movq %rsi, %rsp\n"
    "    ldmxcsr (%rsp)\n"
    "    fldcw 4(%rsp)\n"
    "    addq $8, %rsp\n"
    "    popq %r15\n"
    "    popq %r14\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n"
    ".p2align 4\n"
    ".globl " RUBBLE_SYM(rubble_fiber_trampoline) "\n" RUBBLE_SYM(rubble_fiber_trampoline) ":\n"
    "    movq %r12, %rdi\n"
    "    andq $-16, %rsp\n"
    "    callq *%r13\n"
    "    ud2\n");
#elif defined(__aarch64__)
asm(".text\n"
    ".p2align 4\n"
    ".globl " RUBBLE_SYM(rubble_ctx_switch) "\n" RUBBLE_SYM(rubble_ctx_switch) ":\n"
    "    sub sp, sp, #176\n"
    "    stp x19, x20, [sp, #0]\n"
    "    stp x21, x22, [sp, #16]\n"
    "    stp x23, x24, [sp, #32]\n"
    "    stp x25, x26, [sp, #48]\n"
    "    stp x27, x28, [sp, #64]\n"
    "    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n"
    "    stp d10, d11, [sp, #112]\n"
    "    stp d12, d13, [sp, #128]\n"
    "    stp d14, d15, [sp, #144]\n"
    "    mrs x9, fpcr\n"
    "    str x9, [sp, #160]\n"
    "    mov x9, sp\n"
    "    str x9, [x0]\n"
    "    mov sp, x1\n"
    "    ldr x9, [sp, #160]\n"
    "    msr fpcr, x9\n"
    "    ldp x19, x20, [sp, #0]\n"
    "    ldp x21, x22, [sp, #16]\n"
    "    ldp x23, x24, [sp, #32]\n"
    "    ldp x25, x26, [sp, #48]\n"
    "    ldp x27, x28, [sp, #64]\n"
    "    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n"
    "    ldp d10, d11, [sp, #112]\n"
    "    ldp d12, d13, [sp, #128]\n"
    "    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #176\n"
    "    ret\n"
    ".p2align 4\n"
    ".globl " RUBBLE_SYM(rubble_fiber_trampoline) "\n" RUBBLE_SYM(rubble_fiber_trampoline) ":\n"
    "    mov x0, x19\n"
    "    blr x20\n"
    "    brk #0\n");
#else
#error "engine-cpu's runtime has a context switch for x86-64 and AArch64 only"
#endif

namespace {

// Slang's ComputeThreadVaryingInput: groupID, groupThreadID (uint3 each).
struct LaneInput {
    uint32_t group[3];
    uint32_t thread[3];
};

typedef void (*LaneFn)(LaneInput* lane, void* globals);
typedef void (*ResetFn)();

enum : uint8_t { READY, WAITING, DONE };

struct Lane {
    void* sp;
    LaneInput input;
    uint8_t state;
    // Barriers passed this workgroup, and (RUBBLE_CPU_BARRIER_SITES=1) the code that called
    // the last one's `sync()`.
    uint64_t barriers;
    void* site;
};

struct Group {
    LaneFn fn = nullptr;
    ResetFn reset = nullptr;
    void* globals = nullptr;
    void* main_sp = nullptr;
    std::vector<Lane> lanes;
    std::vector<char*> stacks;
    std::vector<uint32_t> order;
    size_t stack_bytes = 0;
    uint32_t current = 0;
    bool in_fiber = false;
    uint64_t rng = 0;
    bool shuffle_set = false;
    // The lanes' float control words (this thread's, FTZ added with RUBBLE_CPU_FTZ).
    uint32_t csr[2] = {0, 0};
    uint64_t fpcr = 0;
};

thread_local Group g;

size_t stack_bytes() {
    static size_t bytes = [] {
        const char* kb = std::getenv("RUBBLE_CPU_STACK_KB");
        size_t k = kb ? std::strtoull(kb, nullptr, 10) : 256;
        return (k < 16 ? 16 : k) * 1024;
    }();
    return bytes;
}

// RUBBLE_CPU_FTZ=1: the lanes flush subnormal floats to zero (inputs and results), as
// GPUs may (WGSL allows it).
bool flush_subnormals() {
    static bool on = [] {
        const char* s = std::getenv("RUBBLE_CPU_FTZ");
        return s && s[0] == '1';
    }();
    return on;
}

// RUBBLE_CPU_BARRIER_SITES=1: a round of a workgroup whose lanes wait at different
// barriers prints each site (an offset in the binary for `addr2line -f -e`). Needs frame
// pointers (`ENGINE_CPU_CXXFLAGS="-O0 -fno-omit-frame-pointer"`).
bool barrier_sites() {
    static bool on = [] {
        const char* s = std::getenv("RUBBLE_CPU_BARRIER_SITES");
        return s && s[0] == '1';
    }();
    return on;
}
void print_site(uint32_t lane, void* site) {
    Dl_info info;
    uintptr_t base = dladdr(site, &info) && info.dli_fbase ? uintptr_t(info.dli_fbase) : 0;
    std::fprintf(stderr, "rubble_cpu: lane %u waits at a barrier called from +0x%zx\n", lane, size_t(uintptr_t(site) - base));
}

uint64_t shuffle_seed() {
    static uint64_t seed = [] {
        const char* s = std::getenv("RUBBLE_CPU_SHUFFLE");
        return s ? std::strtoull(s, nullptr, 10) | 1 : 0;
    }();
    return seed;
}

// Stacks with a guard page below each (an overflow faults instead of corrupting).
void ensure_stacks(size_t n) {
    size_t bytes = stack_bytes();
    long page = sysconf(_SC_PAGESIZE);
    while (g.stacks.size() < n) {
        size_t total = bytes + page;
        void* m = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) {
            std::fprintf(stderr, "engine-cpu: cannot map a lane stack\n");
            std::abort();
        }
        mprotect(m, page, PROT_NONE);
        g.stacks.push_back(static_cast<char*>(m) + page);
    }
    g.stack_bytes = bytes;
}

// A barrier-free dispatch: every lane of every workgroup called in turn on one fiber
// (one switch a dispatch; the stack is still a guarded fiber stack).
struct Direct {
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t begin, end; // workgroups by linear index (x fastest)
};
thread_local Direct direct;
thread_local Lane direct_lane;

void run_direct() {
    LaneInput in;
    for (uint32_t w = direct.begin; w < direct.end; ++w) {
        uint32_t x = w % direct.groups[0], y = (w / direct.groups[0]) % direct.groups[1], z = w / (direct.groups[0] * direct.groups[1]);
        g.reset();
        for (uint32_t c = 0; c < direct.threads[2]; ++c)
            for (uint32_t b = 0; b < direct.threads[1]; ++b)
                for (uint32_t a = 0; a < direct.threads[0]; ++a) {
                    in.group[0] = x;
                    in.group[1] = y;
                    in.group[2] = z;
                    in.thread[0] = a;
                    in.thread[1] = b;
                    in.thread[2] = c;
                    g.fn(&in, g.globals);
                }
    }
}

extern "C" void rubble_fiber_main(void* arg) {
    Lane* lane = static_cast<Lane*>(arg);
    if (lane == &direct_lane) {
        run_direct();
    } else {
        g.fn(&lane->input, g.globals);
    }
    lane->state = DONE;
    void* dead;
    rubble_ctx_switch(&dead, g.main_sp);
    std::abort();
}

void* fiber_stack_init(char* stack, size_t bytes, Lane* lane) {
    uintptr_t top = (reinterpret_cast<uintptr_t>(stack) + bytes) & ~uintptr_t(15);
#if defined(__x86_64__)
    uint64_t* s = reinterpret_cast<uint64_t*>(top);
    s[-1] = 0;                                                   // (alignment)
    s[-2] = reinterpret_cast<uint64_t>(&rubble_fiber_trampoline); // ret
    s[-3] = 0;                                                   // rbp
    s[-4] = 0;                                                   // rbx
    s[-5] = reinterpret_cast<uint64_t>(lane);                    // r12: argument
    s[-6] = reinterpret_cast<uint64_t>(&rubble_fiber_main);      // r13: function
    s[-7] = 0;                                                   // r14
    s[-8] = 0;                                                   // r15
    std::memcpy(&s[-9], g.csr, 8);
    return &s[-9];
#else
    uint64_t* s = reinterpret_cast<uint64_t*>(top - 176);
    std::memset(s, 0, 176);
    s[0] = reinterpret_cast<uint64_t>(lane);                     // x19: argument
    s[1] = reinterpret_cast<uint64_t>(&rubble_fiber_main);       // x20: function
    s[11] = reinterpret_cast<uint64_t>(&rubble_fiber_trampoline); // x30
    s[20] = g.fpcr;
    return s;
#endif
}

void capture_float_control() {
#if defined(__x86_64__)
    asm volatile("stmxcsr %0" : "=m"(g.csr[0]));
    asm volatile("fnstcw %0" : "=m"(g.csr[1]));
    if (flush_subnormals()) g.csr[0] |= 0x8040; // FTZ | DAZ
#else
    asm volatile("mrs %0, fpcr" : "=r"(g.fpcr));
    if (flush_subnormals()) g.fpcr |= (1ull << 24); // FZ
#endif
}

uint64_t next_random() {
    g.rng ^= g.rng << 13;
    g.rng ^= g.rng >> 7;
    g.rng ^= g.rng << 17;
    return g.rng;
}

// One workgroup's lanes as fibers until every one is done. Returns the barriers some
// lanes reached after others had returned (non-uniform barriers).
uint64_t run_fibers(uint32_t n) {
    ensure_stacks(n);
    for (uint32_t i = 0; i < n; ++i) {
        g.lanes[i].state = READY;
        g.lanes[i].barriers = 0;
        g.lanes[i].site = nullptr;
        g.lanes[i].sp = fiber_stack_init(g.stacks[i], g.stack_bytes, &g.lanes[i]);
    }
    g.order.resize(n);
    for (uint32_t i = 0; i < n; ++i) g.order[i] = i;
    uint64_t uneven = 0;
    g.in_fiber = true;
    for (;;) {
        if (g.rng) {
            for (uint32_t i = n; i > 1; --i) {
                uint32_t j = uint32_t(next_random() % i);
                uint32_t t = g.order[i - 1];
                g.order[i - 1] = g.order[j];
                g.order[j] = t;
            }
        }
        uint32_t waiting = 0, done = 0;
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t i = g.order[k];
            Lane& l = g.lanes[i];
            if (l.state == DONE) continue;
            l.state = READY;
            g.current = i;
            rubble_ctx_switch(&g.main_sp, l.sp);
        }
        for (uint32_t i = 0; i < n; ++i) {
            waiting += g.lanes[i].state == WAITING;
            done += g.lanes[i].state == DONE;
        }
        if (waiting == 0) break;
        if (done) ++uneven;
        if (barrier_sites()) {
            void* first = nullptr;
            bool split = false;
            for (uint32_t i = 0; i < n; ++i) {
                if (g.lanes[i].state != WAITING) continue;
                if (!first) first = g.lanes[i].site;
                split = split || g.lanes[i].site != first;
            }
            if (split) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (g.lanes[i].state == WAITING && (i < 4 || g.lanes[i].site != first)) print_site(i, g.lanes[i].site);
                }
            }
        }
    }
    g.in_fiber = false;
    // Lanes that passed different numbers of barriers (a barrier in code some lanes skip:
    // on a GPU undefined; here the lanes fall out of step).
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint32_t i = 0; i < n; ++i) {
        lo = g.lanes[i].barriers < lo ? g.lanes[i].barriers : lo;
        hi = g.lanes[i].barriers > hi ? g.lanes[i].barriers : hi;
    }
    if (n && lo != hi) ++uneven;
    return uneven;
}

} // namespace

extern "C" void rubble_cpu_barrier() {
    Lane& l = g.lanes[g.current];
    l.barriers++;
    // (The caller of the kernel's barrier wrapper: `sync()` and the like.)
    if (barrier_sites()) l.site = __builtin_return_address(1);
    l.state = WAITING;
    rubble_ctx_switch(&l.sp, g.main_sp);
}

// Resume the lanes in a random order at every barrier from now on on this thread
// (seed 0: in lane order). See RUBBLE_CPU_SHUFFLE.
extern "C" void rubble_cpu_set_shuffle(uint64_t seed) {
    g.rng = seed ? (seed | 1) : 0;
    g.shuffle_set = true;
}

namespace {

// One dispatch, shared by the threads that run it.
struct Job {
    LaneFn fn;
    ResetFn reset;
    void* globals;
    uint32_t groups[3], threads[3];
    int fibers;
    uint32_t csr[2];
    uint64_t fpcr;
    uint64_t rng;
    uint32_t total, chunk;
    std::atomic<uint32_t> next{0};
    std::atomic<uint64_t> uneven{0};
    std::atomic<uint32_t> active{0};
};

// Workgroups [begin, end) of `j` on this thread.
uint64_t run_range(const Job& j, uint32_t begin, uint32_t end) {
    uint32_t n = j.threads[0] * j.threads[1] * j.threads[2];
    g.fn = j.fn;
    g.reset = j.reset;
    g.globals = j.globals;
    if (g.lanes.size() < n) g.lanes.resize(n);
    std::memcpy(g.csr, j.csr, sizeof g.csr);
    g.fpcr = j.fpcr;
    // (A lane shuffle follows the workgroup, not the thread that runs it.)
    if (j.rng) g.rng = (j.rng ^ (uint64_t(begin) * 0x9E3779B97F4A7C15ull)) | 1;
    if (!j.fibers) {
        // No barriers: one fiber runs every lane in turn.
        ensure_stacks(1);
        direct = Direct{{j.groups[0], j.groups[1], j.groups[2]}, {j.threads[0], j.threads[1], j.threads[2]}, begin, end};
        direct_lane.state = READY;
        direct_lane.sp = fiber_stack_init(g.stacks[0], g.stack_bytes, &direct_lane);
        g.in_fiber = true;
        rubble_ctx_switch(&g.main_sp, direct_lane.sp);
        g.in_fiber = false;
        return 0;
    }
    uint64_t uneven = 0;
    for (uint32_t w = begin; w < end; ++w) {
        uint32_t x = w % j.groups[0], y = (w / j.groups[0]) % j.groups[1], z = w / (j.groups[0] * j.groups[1]);
        uint32_t i = 0;
        for (uint32_t c = 0; c < j.threads[2]; ++c)
            for (uint32_t b = 0; b < j.threads[1]; ++b)
                for (uint32_t a = 0; a < j.threads[0]; ++a, ++i) {
                    LaneInput& in = g.lanes[i].input;
                    in.group[0] = x;
                    in.group[1] = y;
                    in.group[2] = z;
                    in.thread[0] = a;
                    in.thread[1] = b;
                    in.thread[2] = c;
                }
        j.reset();
        uneven += run_fibers(n);
    }
    return uneven;
}

void take_chunks(Job& j) {
    uint64_t uneven = 0;
    for (;;) {
        uint32_t b = j.next.fetch_add(j.chunk, std::memory_order_relaxed);
        if (b >= j.total) break;
        uint32_t e = b + j.chunk < j.total ? b + j.chunk : j.total;
        uneven += run_range(j, b, e);
    }
    if (uneven) j.uneven.fetch_add(uneven, std::memory_order_relaxed);
}

uint32_t thread_count() {
    static uint32_t n = [] {
        const char* s = std::getenv("RUBBLE_CPU_THREADS");
        long k = s ? std::strtol(s, nullptr, 10) : 1;
        return uint32_t(k < 1 ? 1 : (k > 256 ? 256 : k));
    }();
    return n;
}

// The workers: they spin a while for the next dispatch (a frame is hundreds of short
// dispatches) and then sleep.
struct Pool {
    std::atomic<uint64_t> generation{0};
    std::atomic<Job*> job{nullptr};
    std::atomic<uint32_t> sleepers{0};
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::thread> workers;

    void start(uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) workers.emplace_back([this] { work(); });
        for (auto& w : workers) w.detach();
    }
    void work() {
        uint64_t seen = 0;
        for (;;) {
            uint64_t gen = generation.load(std::memory_order_acquire);
            for (uint32_t spin = 0; gen == seen && spin < (1u << 16); ++spin) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#else
                asm volatile("yield");
#endif
                gen = generation.load(std::memory_order_acquire);
            }
            if (gen == seen) {
                std::unique_lock<std::mutex> lock(m);
                sleepers.fetch_add(1);
                cv.wait(lock, [&] { return generation.load(std::memory_order_acquire) != seen; });
                sleepers.fetch_sub(1);
                gen = generation.load(std::memory_order_acquire);
            }
            seen = gen;
            Job* j = job.load(std::memory_order_acquire);
            take_chunks(*j);
            j->active.fetch_sub(1, std::memory_order_release);
        }
    }
    void run(Job& j) {
        j.active.store(uint32_t(workers.size()), std::memory_order_relaxed);
        job.store(&j, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_acq_rel);
        if (sleepers.load()) {
            std::lock_guard<std::mutex> lock(m);
            cv.notify_all();
        }
        take_chunks(j);
        while (j.active.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#else
            asm volatile("yield");
#endif
        }
    }
};

Pool& pool() {
    static Pool* p = [] {
        Pool* q = new Pool;
        q->start(thread_count() - 1);
        return q;
    }();
    return *p;
}

std::mutex dispatch_lock;

} // namespace

// Run groups (gx, gy, gz) of (tx, ty, tz) lanes of `fn` over `globals`, on this thread
// and (RUBBLE_CPU_THREADS > 1) the pool's workers, each workgroup after `reset` (zeroes
// the module's workgroup memory on the thread that runs it). `fibers`: the kernel has
// barriers. Returns the non-uniform barriers met (0 for a well-formed kernel).
extern "C" uint64_t rubble_cpu_dispatch(LaneFn fn, ResetFn reset, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty,
                                        uint32_t tz, void* globals, int fibers) {
    if (!g.shuffle_set) {
        g.rng = shuffle_seed();
        g.shuffle_set = true;
    }
    capture_float_control();
    Job j;
    j.fn = fn;
    j.reset = reset;
    j.globals = globals;
    j.groups[0] = gx;
    j.groups[1] = gy;
    j.groups[2] = gz;
    j.threads[0] = tx;
    j.threads[1] = ty;
    j.threads[2] = tz;
    j.fibers = fibers;
    std::memcpy(j.csr, g.csr, sizeof j.csr);
    j.fpcr = g.fpcr;
    j.rng = g.rng;
    j.total = gx * gy * gz;
    uint32_t threads = thread_count();
    if (threads <= 1 || j.total <= 1) return run_range(j, 0, j.total);
    // Four chunks a thread: the last workgroups of a dispatch are often its heavy ones.
    j.chunk = j.total / (threads * 4);
    j.chunk = j.chunk < 1 ? 1 : j.chunk;
    // (One dispatch in the pool at a time: callers on other threads take turns.)
    std::lock_guard<std::mutex> lock(dispatch_lock);
    pool().run(j);
    return j.uneven.load(std::memory_order_relaxed);
}

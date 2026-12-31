// Keeps Mesa's software Vulkan (lavapipe, seen in 25.2.8) alive where it reads a buffer for no one.
//
//   cc -O2 -shared -fPIC -o /tmp/null_lane.so tools/software-vulkan/null_lane.c
//   LD_PRELOAD=/tmp/null_lane.so VK_ICD_FILENAMES=.../lvp_icd.json cargo test ...
//
// lavapipe runs 8 shader lanes at once and takes a buffer's address from the first active one.
// Inside a branch that no lane takes it falls back to lane 0's, which is null where lane 0 never
// came to the block that made it, and reads the buffer's size from address 8: a crash, though
// everything read after it is masked off. (The World's grid query, with bodies larger than a
// cell: `a_vehicle_sized_box_goes_through_a_standing_wall`.)
//
// This gives that one instruction, `mov 8(%base), %r32` with a null base, the address of an empty
// buffer (size 0) and lets it go on. Any other fault goes the way it did. A lane that is active
// always has its own address, so nothing a shader asks for is changed. It says how often it acted
// when the process ends. For software Vulkan on x86-64 alone; no GPU needs it.
#define _GNU_SOURCE
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <ucontext.h>

static struct { const void *at; int64_t size; } nothing[2];
static uint8_t zeros[4096];
static atomic_ulong repaired;
static struct sigaction before;

static void on_fault(int sig, siginfo_t *info, void *context) {
    static const int REG[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    ucontext_t *c = context;
    const uint8_t *p = (const uint8_t *)c->uc_mcontext.gregs[REG_RIP];
    if (info->si_code > 0 && (uintptr_t)info->si_addr == 8 && p) {
        int high = 0;
        if ((*p & 0xf0) == 0x40) high = *p++ & 1 ? 8 : 0;
        // mov r32, [base + 8]: the size of a buffer's record.
        if (p[0] == 0x8b && (p[1] & 0xc0) == 0x40 && (p[1] & 7) != 4 && p[2] == 8) {
            greg_t *base = &c->uc_mcontext.gregs[REG[high + (p[1] & 7)]];
            if (*base == 0) {
                *base = (greg_t)nothing;
                atomic_fetch_add(&repaired, 1);
                return;
            }
        }
    }
    sigaction(sig, &before, NULL); // faults again, as without this
}

static void report(void) {
    unsigned long n = atomic_load(&repaired);
    if (n) fprintf(stderr, "null_lane: %lu reads for no lane given an empty buffer\n", n);
}

__attribute__((constructor)) static void install(void) {
    nothing[0].at = zeros;
    struct sigaction a = {0};
    a.sa_sigaction = on_fault;
    a.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &a, &before);
    atexit(report);
}

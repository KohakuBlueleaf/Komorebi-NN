// Commands in a row on a watched core: math goes on by itself, mover B ends each last.
//     watch MATH.so MOVER.so counters|log
#include <dlfcn.h>
#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

#include "watch.h"

int main(int, char** given) {
    for (const uint32_t at : {kControl, kRegisters}) {
        const int how = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
        void* const wanted = reinterpret_cast<void*>(uintptr_t(at));
        if (mmap(wanted, 4096, PROT_READ | PROT_WRITE, how, -1, 0) != wanted) {
            return std::puts("no memory at the registers' address"), 77;
        }
    }
    const bool logs = std::strcmp(given[3], "log") == 0;
    const uint32_t commands = logs ? 20000 : 100000;
    const auto machine = std::make_unique<Machine>();
    machine->overlaps = logs;
    if (logs) {  // of no room: what is written there is not looked at
        for (auto& each : machine->noted.buffer) {
            each.data[kNoted - 5] = 0x4E4E4C47;
        }
    }
    std::thread cpus[2];
    for (int k = 0; k < 2; ++k) {
        void* const library = dlopen(given[1 + k], RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            return std::puts(dlerror()), 2;
        }
        const auto run = (
            reinterpret_cast<void (*)(Machine*, uint32_t)>(dlsym(library, "run"))
        );
        cpus[k] = std::thread(run, machine.get(), commands);
    }
    uint32_t seen = 0, quiet = 0;
    while (seen != commands && quiet < 100) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const uint32_t now = machine->done;
        quiet = now == seen ? quiet + 1 : 0;
        seen = now;
    }
    if (seen != commands) {
        std::printf("a CPU waits for ever in command %u of %u\n", seen, commands);
        std::fflush(stdout);
        std::_Exit(1);  // it cannot be joined
    }
    cpus[0].join();
    cpus[1].join();
    std::printf("%u commands ended\n", commands);
}

// host-RAM availability for the reserve check (ram_guard.h)
#include "ram_guard.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace p100e {

uint64_t ram_available_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPhys : 0;
#else
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char key[64]; unsigned long long v = 0; char unit[16];
    uint64_t r = 0;
    while (fscanf(f, "%63s %llu %15s", key, &v, unit) == 3) if (std::string(key) == "MemAvailable:") { r = (uint64_t) v * 1024; break; }
    fclose(f);
    return r;
#endif
}

std::string proc_mem_summary() {
    char b[256];
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pc{}; pc.cb = sizeof pc;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pc, sizeof pc)) return "process memory unknown";
    snprintf(b, sizeof b, "WorkingSet %.0f MiB, Private %.0f MiB", pc.WorkingSetSize / 1048576.0, pc.PrivateUsage / 1048576.0);
    return b;
#else
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return "process memory unknown";
    char line[256]; unsigned long long rss = 0, lck = 0, pin = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long long v;
        if (sscanf(line, "VmRSS: %llu", &v) == 1) rss = v;
        else if (sscanf(line, "VmLck: %llu", &v) == 1) lck = v;
        else if (sscanf(line, "VmPin: %llu", &v) == 1) pin = v;
    }
    fclose(f);
    snprintf(b, sizeof b, "VmRSS %.0f MiB, VmLck %.0f MiB, VmPin %.0f MiB", rss / 1024.0, lck / 1024.0, pin / 1024.0);
    return b;
#endif
}

} // namespace p100e

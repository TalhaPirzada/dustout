#include "gf_triggers.h"

#include <chrono>

#if defined(__APPLE__)
#  include <mach/mach_time.h>
#elif defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

namespace {

const char* platform_name() {
#if defined(__APPLE__)
    return "macos";
#elif defined(_WIN32)
    return "windows";
#elif defined(__linux__)
    return "linux";
#else
    return "posix";
#endif
}

}  // namespace

extern "C" {

uint32_t gf_triggers_abi_version(void) {
    return GF_TRIGGERS_ABI_VERSION;
}

int32_t gf_triggers_version_info(gf_triggers_version_info_t* out_info) {
    if (out_info == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    out_info->abi_version = GF_TRIGGERS_ABI_VERSION;
    out_info->abi_major = GF_TRIGGERS_ABI_MAJOR;
    out_info->abi_minor = GF_TRIGGERS_ABI_MINOR;
    out_info->struct_size_probe = static_cast<uint32_t>(sizeof(gf_permission_probe_t));
    out_info->engine_name = "gf_triggers";
    out_info->build_platform = platform_name();
    return GF_TRIGGERS_OK;
}

const char* gf_triggers_status_string(int32_t status_code) {
    switch (status_code) {
        case GF_TRIGGERS_OK:
            return "GF_TRIGGERS_OK";
        case GF_TRIGGERS_ERR_NULL_POINTER:
            return "GF_TRIGGERS_ERR_NULL_POINTER";
        case GF_TRIGGERS_ERR_INVALID_ARGUMENT:
            return "GF_TRIGGERS_ERR_INVALID_ARGUMENT";
        case GF_TRIGGERS_ERR_PERMISSION_DENIED:
            return "GF_TRIGGERS_ERR_PERMISSION_DENIED";
        case GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE:
            return "GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE";
        case GF_TRIGGERS_ERR_NOT_SUPPORTED:
            return "GF_TRIGGERS_ERR_NOT_SUPPORTED";
        case GF_TRIGGERS_ERR_ALREADY_RUNNING:
            return "GF_TRIGGERS_ERR_ALREADY_RUNNING";
        case GF_TRIGGERS_ERR_REGISTRATION_FAILED:
            return "GF_TRIGGERS_ERR_REGISTRATION_FAILED";
        case GF_TRIGGERS_ERR_INTERNAL:
            return "GF_TRIGGERS_ERR_INTERNAL";
        default:
            return "GF_TRIGGERS_ERR_UNKNOWN";
    }
}

uint64_t gf_triggers_monotonic_now_ns(void) {
#if defined(__APPLE__)
    static mach_timebase_info_data_t s_tb = {0, 0};
    if (s_tb.denom == 0) {
        mach_timebase_info(&s_tb);
    }
    const uint64_t ticks = mach_absolute_time();
    if (s_tb.numer == s_tb.denom) {
        return ticks;
    }
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(ticks) * s_tb.numer) / s_tb.denom
    );
#elif defined(_WIN32)
    static LARGE_INTEGER s_freq = {{0, 0}};
    if (s_freq.QuadPart == 0) {
        QueryPerformanceFrequency(&s_freq);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    const uint64_t qpc = static_cast<uint64_t>(now.QuadPart);
    const uint64_t freq = static_cast<uint64_t>(s_freq.QuadPart);
    const uint64_t sec = qpc / freq;
    const uint64_t rem = qpc % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
#else
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()
    );
#endif
}

int32_t gf_triggers_mic_permission_status(void) {
    gf_permission_probe_t probe{};
    const int32_t rc = gf_triggers_probe_permissions(&probe);
    if (rc != GF_TRIGGERS_OK) {
        return GF_AUTH_UNKNOWN;
    }
    return probe.mic_auth_status;
}

}  // extern "C"

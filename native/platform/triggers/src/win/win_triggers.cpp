#include "gf_triggers.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX  // keep windows.h from breaking std::min and std::max
#endif
#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int32_t query_consent_store(const wchar_t* capability) {
    const wchar_t* base = L"Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\";
    std::wstring subkey(base);
    subkey += capability;

    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, subkey.c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS) {
        return GF_AUTH_AUTHORIZED;
    }

    wchar_t value[64]{};
    DWORD bytes = sizeof(value);
    DWORD type = 0;
    const LONG rc = RegQueryValueExW(
        key, L"Value", nullptr, &type, reinterpret_cast<LPBYTE>(value), &bytes
    );
    RegCloseKey(key);
    if (rc != ERROR_SUCCESS || type != REG_SZ) {
        return GF_AUTH_UNKNOWN;
    }
    if (_wcsicmp(value, L"Allow") == 0) {
        return GF_AUTH_AUTHORIZED;
    }
    if (_wcsicmp(value, L"Deny") == 0) {
        return GF_AUTH_DENIED;
    }
    return GF_AUTH_UNKNOWN;
}

int32_t check_default_wasapi_endpoint_available() {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr);
    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* device = nullptr;
    int32_t available = 0;

    if (SUCCEEDED(CoCreateInstance(
            __uuidof(MMDeviceEnumerator),
            nullptr,
            CLSCTX_ALL,
            __uuidof(IMMDeviceEnumerator),
            reinterpret_cast<void**>(&enumerator))) &&
        enumerator != nullptr) {
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eCapture, eConsole, &device)) &&
            device != nullptr) {
            available = 1;
            device->Release();
        }
        enumerator->Release();
    }
    if (did_init) {
        CoUninitialize();
    }
    return available;
}

UINT map_modifiers_to_win32(uint32_t gf_mods) {
    UINT out = MOD_NOREPEAT;
    if ((gf_mods & GF_MOD_CTRL) != 0u) {
        out |= MOD_CONTROL;
    }
    if ((gf_mods & GF_MOD_ALT) != 0u) {
        out |= MOD_ALT;
    }
    if ((gf_mods & GF_MOD_SHIFT) != 0u) {
        out |= MOD_SHIFT;
    }
    if ((gf_mods & GF_MOD_CMD_OR_WIN) != 0u) {
        out |= MOD_WIN;
    }
    return out;
}

}  // namespace

struct gf_audio_tap {
    uint32_t sample_rate = 48000;
    uint32_t frames_per_buffer = 512;
    uint32_t ring_capacity = 48000;

    std::vector<float> ring;
    std::atomic<uint64_t> write_pos{0};
    std::atomic<uint64_t> read_pos{0};
    std::atomic<uint64_t> tail_end_ns{0};
    std::atomic<uint64_t> dropped_frames{0};
    std::atomic<bool> running{false};

    std::atomic<gf_audio_tap_cb> user_cb{nullptr};
    std::atomic<void*> user_data{nullptr};

    std::mutex lifecycle_mutex;
    std::thread capture_thread;
};

namespace {

void wasapi_capture_loop(gf_audio_tap_t* tap) {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr);

    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* device = nullptr;
    IAudioClient* client = nullptr;
    IAudioCaptureClient* capture = nullptr;
    WAVEFORMATEX* mix_fmt = nullptr;

    do {
        if (FAILED(CoCreateInstance(
                __uuidof(MMDeviceEnumerator),
                nullptr,
                CLSCTX_ALL,
                __uuidof(IMMDeviceEnumerator),
                reinterpret_cast<void**>(&enumerator))) ||
            enumerator == nullptr) {
            break;
        }
        if (FAILED(enumerator->GetDefaultAudioEndpoint(eCapture, eConsole, &device)) ||
            device == nullptr) {
            break;
        }
        if (FAILED(device->Activate(
                __uuidof(IAudioClient),
                CLSCTX_ALL,
                nullptr,
                reinterpret_cast<void**>(&client))) ||
            client == nullptr) {
            break;
        }
        if (FAILED(client->GetMixFormat(&mix_fmt)) || mix_fmt == nullptr) {
            break;
        }
        const REFERENCE_TIME buffer_duration = 1000000;  // 100 ms in 100-ns units
        if (FAILED(client->Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                0,
                buffer_duration,
                0,
                mix_fmt,
                nullptr))) {
            break;
        }
        if (FAILED(client->GetService(
                __uuidof(IAudioCaptureClient),
                reinterpret_cast<void**>(&capture))) ||
            capture == nullptr) {
            break;
        }
        if (FAILED(client->Start())) {
            break;
        }

        const uint32_t channels = std::max<uint32_t>(1, mix_fmt->nChannels);
        const bool is_float = (mix_fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) ||
            (mix_fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE && mix_fmt->wBitsPerSample == 32);

        std::vector<float> mono_scratch;
        while (tap->running.load(std::memory_order_acquire)) {
            UINT32 packet_frames = 0;
            if (FAILED(capture->GetNextPacketSize(&packet_frames))) {
                break;
            }
            if (packet_frames == 0) {
                Sleep(5);
                continue;
            }
            while (packet_frames > 0 && tap->running.load(std::memory_order_acquire)) {
                BYTE* data = nullptr;
                UINT32 num_frames = 0;
                DWORD flags = 0;
                if (FAILED(capture->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr))) {
                    break;
                }
                const uint64_t now_ns = gf_triggers_monotonic_now_ns();
                mono_scratch.resize(num_frames);
                if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data == nullptr) {
                    std::fill(mono_scratch.begin(), mono_scratch.end(), 0.0f);
                } else if (is_float) {
                    const float* fdata = reinterpret_cast<const float*>(data);
                    for (UINT32 i = 0; i < num_frames; ++i) {
                        float sum = 0.0f;
                        for (uint32_t ch = 0; ch < channels; ++ch) {
                            sum += fdata[i * channels + ch];
                        }
                        mono_scratch[i] = sum / static_cast<float>(channels);
                    }
                } else {
                    const int16_t* idata = reinterpret_cast<const int16_t*>(data);
                    for (UINT32 i = 0; i < num_frames; ++i) {
                        float sum = 0.0f;
                        for (uint32_t ch = 0; ch < channels; ++ch) {
                            sum += static_cast<float>(idata[i * channels + ch]) / 32768.0f;
                        }
                        mono_scratch[i] = sum / static_cast<float>(channels);
                    }
                }

                const uint32_t cap = tap->ring_capacity;
                const uint32_t to_write = std::min<uint32_t>(num_frames, cap);
                const float* write_src = mono_scratch.data() + (num_frames - to_write);
                const uint64_t w = tap->write_pos.load(std::memory_order_relaxed);
                const uint32_t start_idx = static_cast<uint32_t>(w % cap);
                const uint32_t first_part = std::min(to_write, cap - start_idx);
                const uint32_t second_part = to_write - first_part;

                std::memcpy(tap->ring.data() + start_idx, write_src, first_part * sizeof(float));
                if (second_part > 0) {
                    std::memcpy(tap->ring.data(), write_src + first_part, second_part * sizeof(float));
                }

                tap->tail_end_ns.store(now_ns, std::memory_order_relaxed);
                tap->write_pos.store(w + to_write, std::memory_order_release);

                gf_audio_tap_cb cb = tap->user_cb.load(std::memory_order_acquire);
                if (cb != nullptr && num_frames > 0) {
                    cb(
                        mono_scratch.data(),
                        num_frames,
                        mix_fmt->nSamplesPerSec,
                        now_ns,
                        tap->user_data.load(std::memory_order_relaxed)
                    );
                }

                capture->ReleaseBuffer(num_frames);
                if (FAILED(capture->GetNextPacketSize(&packet_frames))) {
                    packet_frames = 0;
                }
            }
        }
        client->Stop();
    } while (false);

    if (mix_fmt != nullptr) CoTaskMemFree(mix_fmt);
    if (capture != nullptr) capture->Release();
    if (client != nullptr) client->Release();
    if (device != nullptr) device->Release();
    if (enumerator != nullptr) enumerator->Release();
    if (did_init) CoUninitialize();
}

}  // namespace

struct gf_hotkey_entry_t {
    int32_t id;
    UINT vk;
    UINT mods;
};

struct gf_hotkey_ctx {
    gf_hotkey_cb callback = nullptr;
    void* user_data = nullptr;
    std::mutex mutex;
    std::unordered_map<int32_t, gf_hotkey_entry_t> entries;
    std::atomic<bool> running{false};
    DWORD thread_id = 0;
    std::mutex ready_mutex;
    std::condition_variable ready_cv;
    bool worker_ready = false;
    std::thread worker;
};

extern "C" {

int32_t gf_triggers_probe_permissions(gf_permission_probe_t* out_probe) {
    if (out_probe == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    out_probe->mic_auth_status = query_consent_store(L"microphone");
    out_probe->mic_device_available = check_default_wasapi_endpoint_available();
    out_probe->cam_auth_status = query_consent_store(L"webcam");
    out_probe->cam_device_available = 1;
    out_probe->listen_event_access = 1;
    out_probe->accessibility_trusted = 1;
    out_probe->carbon_hotkeys_supported = 0;
    out_probe->reserved = 0;
    return GF_TRIGGERS_OK;
}

gf_audio_tap_t* gf_audio_tap_create(
    uint32_t sample_rate,
    uint32_t frames_per_buffer,
    uint32_t ring_capacity_frames
) {
    if (sample_rate == 0) sample_rate = 48000;
    if (frames_per_buffer == 0) frames_per_buffer = 512;
    if (ring_capacity_frames == 0) ring_capacity_frames = sample_rate;
    auto* tap = new (std::nothrow) gf_audio_tap();
    if (tap == nullptr) return nullptr;
    tap->sample_rate = sample_rate;
    tap->frames_per_buffer = frames_per_buffer;
    tap->ring_capacity = ring_capacity_frames;
    tap->ring.assign(ring_capacity_frames, 0.0f);
    return tap;
}

int32_t gf_audio_tap_set_callback(gf_audio_tap_t* tap, gf_audio_tap_cb cb, void* user_data) {
    if (tap == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
    tap->user_data.store(user_data, std::memory_order_relaxed);
    tap->user_cb.store(cb, std::memory_order_release);
    return GF_TRIGGERS_OK;
}

int32_t gf_audio_tap_start(gf_audio_tap_t* tap) {
    if (tap == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
    if (tap->running.load(std::memory_order_acquire)) {
        return GF_TRIGGERS_ERR_ALREADY_RUNNING;
    }
    gf_permission_probe_t probe{};
    gf_triggers_probe_permissions(&probe);
    if (probe.mic_auth_status != GF_AUTH_AUTHORIZED) {
        return GF_TRIGGERS_ERR_PERMISSION_DENIED;
    }
    if (probe.mic_device_available == 0) {
        return GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE;
    }
    tap->running.store(true, std::memory_order_release);
    tap->capture_thread = std::thread(wasapi_capture_loop, tap);
    return GF_TRIGGERS_OK;
}

int32_t gf_audio_tap_read(
    gf_audio_tap_t* tap,
    float* out_samples,
    uint32_t max_frames,
    uint32_t* out_frames_read,
    uint64_t* out_timestamp_ns
) {
    if (tap == nullptr || out_samples == nullptr || out_frames_read == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    const uint32_t cap = tap->ring_capacity;
    const uint64_t w = tap->write_pos.load(std::memory_order_acquire);
    uint64_t r = tap->read_pos.load(std::memory_order_relaxed);
    if (w <= r) {
        *out_frames_read = 0;
        if (out_timestamp_ns != nullptr) *out_timestamp_ns = gf_triggers_monotonic_now_ns();
        return GF_TRIGGERS_OK;
    }
    uint64_t avail = w - r;
    if (avail > cap) {
        tap->dropped_frames.fetch_add(avail - cap, std::memory_order_relaxed);
        r = w - cap;
        avail = cap;
    }
    const uint32_t to_read = static_cast<uint32_t>(std::min<uint64_t>(avail, max_frames));
    const uint32_t start_idx = static_cast<uint32_t>(r % cap);
    const uint32_t first_part = std::min(to_read, cap - start_idx);
    const uint32_t second_part = to_read - first_part;
    std::memcpy(out_samples, tap->ring.data() + start_idx, first_part * sizeof(float));
    if (second_part > 0) {
        std::memcpy(out_samples + first_part, tap->ring.data(), second_part * sizeof(float));
    }
    const uint64_t end_ns = tap->tail_end_ns.load(std::memory_order_relaxed);
    tap->read_pos.store(r + to_read, std::memory_order_release);
    *out_frames_read = to_read;
    if (out_timestamp_ns != nullptr) {
        const uint64_t offset_ns = (avail * 1000000000ULL) / tap->sample_rate;
        *out_timestamp_ns = (end_ns >= offset_ns) ? (end_ns - offset_ns) : 0ULL;
    }
    return GF_TRIGGERS_OK;
}

int32_t gf_audio_tap_stop(gf_audio_tap_t* tap) {
    if (tap == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
        tap->running.store(false, std::memory_order_release);
        if (tap->capture_thread.joinable()) {
            to_join = std::move(tap->capture_thread);
        }
    }
    if (to_join.joinable()) to_join.join();
    return GF_TRIGGERS_OK;
}

uint32_t gf_audio_tap_sample_rate(const gf_audio_tap_t* tap) {
    return (tap != nullptr) ? tap->sample_rate : 0u;
}

uint64_t gf_audio_tap_dropped_frames(const gf_audio_tap_t* tap) {
    return (tap != nullptr) ? tap->dropped_frames.load(std::memory_order_relaxed) : 0ULL;
}

void gf_audio_tap_destroy(gf_audio_tap_t* tap) {
    if (tap == nullptr) return;
    gf_audio_tap_stop(tap);
    delete tap;
}

gf_hotkey_ctx_t* gf_hotkey_create(gf_hotkey_cb cb, void* user_data) {
    auto* ctx = new (std::nothrow) gf_hotkey_ctx();
    if (ctx == nullptr) return nullptr;
    ctx->callback = cb;
    ctx->user_data = user_data;
    return ctx;
}

int32_t gf_hotkey_register(
    gf_hotkey_ctx_t* ctx,
    int32_t hotkey_id,
    uint32_t key_code,
    uint32_t modifiers
) {
    if (ctx == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    if (hotkey_id < 0) return GF_TRIGGERS_ERR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->entries[hotkey_id] = gf_hotkey_entry_t{
        hotkey_id, static_cast<UINT>(key_code), map_modifiers_to_win32(modifiers)
    };
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_unregister(gf_hotkey_ctx_t* ctx, int32_t hotkey_id) {
    if (ctx == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->entries.erase(hotkey_id);
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_unregister_all(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->entries.clear();
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_start(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->running.load(std::memory_order_acquire)) {
        return GF_TRIGGERS_ERR_ALREADY_RUNNING;
    }
    {
        std::lock_guard<std::mutex> rlk(ctx->ready_mutex);
        ctx->worker_ready = false;
        ctx->thread_id = 0;
    }
    ctx->running.store(true, std::memory_order_release);
    try {
        ctx->worker = std::thread([ctx]() {
            MSG init_msg{};
            PeekMessageW(&init_msg, nullptr, WM_USER, WM_USER, PM_NOREMOVE);
            {
                std::lock_guard<std::mutex> rlk(ctx->ready_mutex);
                ctx->thread_id = GetCurrentThreadId();
                ctx->worker_ready = true;
            }
            ctx->ready_cv.notify_one();

            {
                std::lock_guard<std::mutex> lk(ctx->mutex);
                for (const auto& kv : ctx->entries) {
                    RegisterHotKey(nullptr, kv.second.id, kv.second.mods, kv.second.vk);
                }
            }
            MSG msg{};
            while (ctx->running.load(std::memory_order_acquire) &&
                   GetMessageW(&msg, nullptr, 0, 0) > 0) {
                if (msg.message == WM_HOTKEY && ctx->callback != nullptr) {
                    ctx->callback(
                        static_cast<int32_t>(msg.wParam),
                        gf_triggers_monotonic_now_ns(),
                        ctx->user_data
                    );
                }
            }
            {
                std::lock_guard<std::mutex> lk(ctx->mutex);
                for (const auto& kv : ctx->entries) {
                    UnregisterHotKey(nullptr, kv.second.id);
                }
            }
        });
    } catch (...) {
        ctx->running.store(false, std::memory_order_release);
        return GF_TRIGGERS_ERR_INTERNAL;
    }
    {
        std::unique_lock<std::mutex> rlk(ctx->ready_mutex);
        ctx->ready_cv.wait(rlk, [ctx]() { return ctx->worker_ready; });
    }
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_stop(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) return GF_TRIGGERS_ERR_NULL_POINTER;
    std::thread to_join;
    DWORD tid = 0;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        ctx->running.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> rlk(ctx->ready_mutex);
            tid = ctx->thread_id;
            ctx->thread_id = 0;
        }
        if (ctx->worker.joinable()) {
            to_join = std::move(ctx->worker);
        }
    }
    if (tid != 0) {
        PostThreadMessageW(tid, WM_QUIT, 0, 0);
    }
    if (to_join.joinable()) to_join.join();
    return GF_TRIGGERS_OK;
}

void gf_hotkey_destroy(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) return;
    gf_hotkey_stop(ctx);
    gf_hotkey_unregister_all(ctx);
    delete ctx;
}

}  // extern "C"

#endif  // _WIN32

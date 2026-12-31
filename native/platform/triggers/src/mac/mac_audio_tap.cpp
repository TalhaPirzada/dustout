#include "gf_triggers.h"

#include <AudioToolbox/AudioQueue.h>
#include <CoreAudio/CoreAudio.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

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
    AudioQueueRef queue = nullptr;
    AudioQueueBufferRef buffers[4] = {nullptr, nullptr, nullptr, nullptr};
};

namespace {

constexpr uint32_t kNumQueueBuffers = 4;

void audio_queue_input_callback(
    void* in_user_data,
    AudioQueueRef in_aq,
    AudioQueueBufferRef in_buffer,
    const AudioTimeStamp* /*in_start_time*/,
    UInt32 /*in_num_packets*/,
    const AudioStreamPacketDescription* /*in_packet_desc*/
) {
    auto* tap = static_cast<gf_audio_tap_t*>(in_user_data);
    if (tap == nullptr || in_buffer == nullptr) {
        return;
    }
    if (!tap->running.load(std::memory_order_acquire)) {
        return;
    }

    const uint64_t now_ns = gf_triggers_monotonic_now_ns();
    const uint32_t num_frames = static_cast<uint32_t>(
        in_buffer->mAudioDataByteSize / sizeof(float)
    );
    const float* src = static_cast<const float*>(in_buffer->mAudioData);

    if (src != nullptr && num_frames > 0 && tap->ring_capacity > 0) {
        const uint32_t cap = tap->ring_capacity;
        const uint32_t to_write = std::min(num_frames, cap);
        const float* write_src = src + (num_frames - to_write);

        if (num_frames > cap) {
            tap->dropped_frames.fetch_add(num_frames - cap, std::memory_order_relaxed);
        }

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
        if (cb != nullptr) {
            cb(src, num_frames, tap->sample_rate, now_ns, tap->user_data.load(std::memory_order_relaxed));
        }
    }

    if (tap->running.load(std::memory_order_acquire)) {
        AudioQueueEnqueueBuffer(in_aq, in_buffer, 0, nullptr);
    }
}

}  // namespace

extern "C" {

gf_audio_tap_t* gf_audio_tap_create(
    uint32_t sample_rate,
    uint32_t frames_per_buffer,
    uint32_t ring_capacity_frames
) {
    if (sample_rate == 0) {
        sample_rate = 48000;
    }
    if (frames_per_buffer == 0) {
        frames_per_buffer = 512;
    }
    if (ring_capacity_frames == 0) {
        ring_capacity_frames = sample_rate;
    }
    if (sample_rate < 8000 || sample_rate > 192000) {
        return nullptr;
    }
    if (frames_per_buffer > ring_capacity_frames) {
        ring_capacity_frames = frames_per_buffer * 4;
    }

    auto* tap = new (std::nothrow) gf_audio_tap();
    if (tap == nullptr) {
        return nullptr;
    }
    tap->sample_rate = sample_rate;
    tap->frames_per_buffer = frames_per_buffer;
    tap->ring_capacity = ring_capacity_frames;
    try {
        tap->ring.assign(ring_capacity_frames, 0.0f);
    } catch (...) {
        delete tap;
        return nullptr;
    }
    return tap;
}

int32_t gf_audio_tap_set_callback(
    gf_audio_tap_t* tap,
    gf_audio_tap_cb cb,
    void* user_data
) {
    if (tap == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
    tap->user_data.store(user_data, std::memory_order_relaxed);
    tap->user_cb.store(cb, std::memory_order_release);
    return GF_TRIGGERS_OK;
}

int32_t gf_audio_tap_start(gf_audio_tap_t* tap) {
    if (tap == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }

    std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
    if (tap->running.load(std::memory_order_acquire)) {
        return GF_TRIGGERS_ERR_ALREADY_RUNNING;
    }

    gf_permission_probe_t probe{};
    const int32_t probe_rc = gf_triggers_probe_permissions(&probe);
    if (probe_rc != GF_TRIGGERS_OK) {
        return GF_TRIGGERS_ERR_INTERNAL;
    }
    if (probe.mic_auth_status != GF_AUTH_AUTHORIZED) {
        return GF_TRIGGERS_ERR_PERMISSION_DENIED;
    }
    if (probe.mic_device_available == 0) {
        return GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE;
    }

    tap->write_pos.store(0, std::memory_order_relaxed);
    tap->read_pos.store(0, std::memory_order_relaxed);
    tap->tail_end_ns.store(0, std::memory_order_relaxed);
    tap->dropped_frames.store(0, std::memory_order_relaxed);
    std::fill(tap->ring.begin(), tap->ring.end(), 0.0f);

    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = static_cast<Float64>(tap->sample_rate);
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked;
    fmt.mFramesPerPacket = 1;
    fmt.mChannelsPerFrame = 1;
    fmt.mBitsPerChannel = 32;
    fmt.mBytesPerFrame = sizeof(float);
    fmt.mBytesPerPacket = sizeof(float);

    OSStatus st = AudioQueueNewInput(
        &fmt,
        audio_queue_input_callback,
        tap,
        nullptr,
        kCFRunLoopCommonModes,
        0,
        &tap->queue
    );
    if (st != noErr || tap->queue == nullptr) {
        tap->queue = nullptr;
        return GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE;
    }

    const UInt32 buf_bytes = tap->frames_per_buffer * static_cast<UInt32>(sizeof(float));
    for (uint32_t i = 0; i < kNumQueueBuffers; ++i) {
        st = AudioQueueAllocateBuffer(tap->queue, buf_bytes, &tap->buffers[i]);
        if (st != noErr || tap->buffers[i] == nullptr) {
            AudioQueueDispose(tap->queue, true);
            tap->queue = nullptr;
            for (auto& b : tap->buffers) {
                b = nullptr;
            }
            return GF_TRIGGERS_ERR_INTERNAL;
        }
        st = AudioQueueEnqueueBuffer(tap->queue, tap->buffers[i], 0, nullptr);
        if (st != noErr) {
            AudioQueueDispose(tap->queue, true);
            tap->queue = nullptr;
            for (auto& b : tap->buffers) {
                b = nullptr;
            }
            return GF_TRIGGERS_ERR_INTERNAL;
        }
    }

    tap->running.store(true, std::memory_order_release);
    st = AudioQueueStart(tap->queue, nullptr);
    if (st != noErr) {
        tap->running.store(false, std::memory_order_release);
        AudioQueueDispose(tap->queue, true);
        tap->queue = nullptr;
        for (auto& b : tap->buffers) {
            b = nullptr;
        }
        return GF_TRIGGERS_ERR_INTERNAL;
    }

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
    if (max_frames == 0) {
        *out_frames_read = 0;
        if (out_timestamp_ns != nullptr) {
            *out_timestamp_ns = gf_triggers_monotonic_now_ns();
        }
        return GF_TRIGGERS_OK;
    }

    const uint32_t cap = tap->ring_capacity;
    const uint64_t w = tap->write_pos.load(std::memory_order_acquire);
    uint64_t r = tap->read_pos.load(std::memory_order_relaxed);

    if (w <= r) {
        *out_frames_read = 0;
        if (out_timestamp_ns != nullptr) {
            *out_timestamp_ns = gf_triggers_monotonic_now_ns();
        }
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
        const uint64_t offset_ns = static_cast<uint64_t>(
            (static_cast<unsigned __int128>(avail) * 1000000000ULL) / tap->sample_rate
        );
        *out_timestamp_ns = (end_ns >= offset_ns) ? (end_ns - offset_ns) : 0ULL;
    }

    return GF_TRIGGERS_OK;
}

int32_t gf_audio_tap_stop(gf_audio_tap_t* tap) {
    if (tap == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    std::lock_guard<std::mutex> lock(tap->lifecycle_mutex);
    tap->running.store(false, std::memory_order_release);
    if (tap->queue != nullptr) {
        AudioQueueStop(tap->queue, true);
        AudioQueueDispose(tap->queue, true);
        tap->queue = nullptr;
    }
    for (auto& b : tap->buffers) {
        b = nullptr;
    }
    return GF_TRIGGERS_OK;
}

uint32_t gf_audio_tap_sample_rate(const gf_audio_tap_t* tap) {
    return (tap != nullptr) ? tap->sample_rate : 0u;
}

uint64_t gf_audio_tap_dropped_frames(const gf_audio_tap_t* tap) {
    return (tap != nullptr) ? tap->dropped_frames.load(std::memory_order_relaxed) : 0ULL;
}

void gf_audio_tap_destroy(gf_audio_tap_t* tap) {
    if (tap == nullptr) {
        return;
    }
    gf_audio_tap_stop(tap);
    delete tap;
}

}  // extern "C"

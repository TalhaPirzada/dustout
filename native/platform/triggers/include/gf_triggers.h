#ifndef GF_TRIGGERS_H
#define GF_TRIGGERS_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef GF_TRIGGERS_EXPORTS
#    define GF_TRIGGERS_API __declspec(dllexport)
#  else
#    define GF_TRIGGERS_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define GF_TRIGGERS_API __attribute__((visibility("default")))
#else
#  define GF_TRIGGERS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GF_TRIGGERS_ABI_MAJOR 1u
#define GF_TRIGGERS_ABI_MINOR 0u
#define GF_TRIGGERS_ABI_VERSION ((GF_TRIGGERS_ABI_MAJOR << 16) | GF_TRIGGERS_ABI_MINOR)

typedef enum gf_triggers_status_t {
    GF_TRIGGERS_OK = 0,
    GF_TRIGGERS_ERR_NULL_POINTER = -1,
    GF_TRIGGERS_ERR_INVALID_ARGUMENT = -2,
    GF_TRIGGERS_ERR_PERMISSION_DENIED = -3,
    GF_TRIGGERS_ERR_DEVICE_UNAVAILABLE = -4,
    GF_TRIGGERS_ERR_NOT_SUPPORTED = -5,
    GF_TRIGGERS_ERR_ALREADY_RUNNING = -6,
    GF_TRIGGERS_ERR_REGISTRATION_FAILED = -7,
    GF_TRIGGERS_ERR_INTERNAL = -8
} gf_triggers_status_t;

typedef enum gf_auth_status_t {
    GF_AUTH_UNKNOWN = -1,
    GF_AUTH_NOT_DETERMINED = 0,
    GF_AUTH_RESTRICTED = 1,
    GF_AUTH_DENIED = 2,
    GF_AUTH_AUTHORIZED = 3
} gf_auth_status_t;

enum gf_hotkey_modifier_t {
    GF_MOD_CTRL = 1u << 0,
    GF_MOD_ALT = 1u << 1,
    GF_MOD_SHIFT = 1u << 2,
    GF_MOD_CMD_OR_WIN = 1u << 3
};

typedef struct gf_triggers_version_info_t {
    uint32_t abi_version;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t struct_size_probe;
    const char* engine_name;
    const char* build_platform;
} gf_triggers_version_info_t;

/* 32 bytes, naturally 4-byte aligned, zero implicit padding */
typedef struct gf_permission_probe_t {
    int32_t mic_auth_status;         /* gf_auth_status_t */
    int32_t mic_device_available;    /* 0 or 1 */
    int32_t cam_auth_status;         /* gf_auth_status_t */
    int32_t cam_device_available;    /* 0 or 1 */
    int32_t listen_event_access;     /* 0 or 1 */
    int32_t accessibility_trusted;   /* 0 or 1 */
    int32_t carbon_hotkeys_supported;/* 0 or 1 */
    int32_t reserved;                /* 0 */
} gf_permission_probe_t;

typedef struct gf_audio_tap gf_audio_tap_t;
typedef struct gf_hotkey_ctx gf_hotkey_ctx_t;

typedef void (*gf_audio_tap_cb)(
    const float* samples,
    uint32_t num_frames,
    uint32_t sample_rate,
    uint64_t timestamp_ns,
    void* user_data
);

typedef void (*gf_hotkey_cb)(
    int32_t hotkey_id,
    uint64_t timestamp_ns,
    void* user_data
);

/* Version, Clock & Diagnostics */
GF_TRIGGERS_API uint32_t gf_triggers_abi_version(void);
GF_TRIGGERS_API int32_t gf_triggers_version_info(gf_triggers_version_info_t* out_info);
GF_TRIGGERS_API const char* gf_triggers_status_string(int32_t status_code);
GF_TRIGGERS_API uint64_t gf_triggers_monotonic_now_ns(void);

/* Strictly non-prompting OS permission & device probe */
GF_TRIGGERS_API int32_t gf_triggers_probe_permissions(gf_permission_probe_t* out_probe);
GF_TRIGGERS_API int32_t gf_triggers_mic_permission_status(void);

/* Shared non-exclusive local-RAM circular-buffer audio tap */
GF_TRIGGERS_API gf_audio_tap_t* gf_audio_tap_create(
    uint32_t sample_rate,
    uint32_t frames_per_buffer,
    uint32_t ring_capacity_frames
);
GF_TRIGGERS_API int32_t gf_audio_tap_set_callback(
    gf_audio_tap_t* tap,
    gf_audio_tap_cb cb,
    void* user_data
);
GF_TRIGGERS_API int32_t gf_audio_tap_start(gf_audio_tap_t* tap);
GF_TRIGGERS_API int32_t gf_audio_tap_read(
    gf_audio_tap_t* tap,
    float* out_samples,
    uint32_t max_frames,
    uint32_t* out_frames_read,
    uint64_t* out_timestamp_ns
);
GF_TRIGGERS_API int32_t gf_audio_tap_stop(gf_audio_tap_t* tap);
GF_TRIGGERS_API uint32_t gf_audio_tap_sample_rate(const gf_audio_tap_t* tap);
GF_TRIGGERS_API uint64_t gf_audio_tap_dropped_frames(const gf_audio_tap_t* tap);
GF_TRIGGERS_API void gf_audio_tap_destroy(gf_audio_tap_t* tap);

/* Cross-platform global hotkey manager */
GF_TRIGGERS_API gf_hotkey_ctx_t* gf_hotkey_create(gf_hotkey_cb cb, void* user_data);
GF_TRIGGERS_API int32_t gf_hotkey_register(
    gf_hotkey_ctx_t* ctx,
    int32_t hotkey_id,
    uint32_t key_code,
    uint32_t modifiers
);
GF_TRIGGERS_API int32_t gf_hotkey_unregister(gf_hotkey_ctx_t* ctx, int32_t hotkey_id);
GF_TRIGGERS_API int32_t gf_hotkey_unregister_all(gf_hotkey_ctx_t* ctx);
GF_TRIGGERS_API int32_t gf_hotkey_start(gf_hotkey_ctx_t* ctx);
GF_TRIGGERS_API int32_t gf_hotkey_stop(gf_hotkey_ctx_t* ctx);
GF_TRIGGERS_API void gf_hotkey_destroy(gf_hotkey_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* GF_TRIGGERS_H */

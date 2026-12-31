#ifndef GF_ENGINE_H
#define GF_ENGINE_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef GF_ENGINE_EXPORTS
#    define GF_API __declspec(dllexport)
#  else
#    define GF_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define GF_API __attribute__((visibility("default")))
#else
#  define GF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GF_ENGINE_ABI_MAJOR 1u
#define GF_ENGINE_ABI_MINOR 0u
#define GF_ENGINE_ABI_VERSION ((GF_ENGINE_ABI_MAJOR << 16) | GF_ENGINE_ABI_MINOR)

typedef enum gf_status_t {
    GF_OK = 0,
    GF_ERR_NULL_POINTER = -1,
    GF_ERR_INVALID_ARGUMENT = -2,
    GF_ERR_INVALID_CONFIG = -3,
    GF_ERR_OUT_OF_MEMORY = -4,
    GF_ERR_BACKEND_UNAVAILABLE = -5,
    GF_ERR_INTERNAL = -6
} gf_status_t;

typedef enum gf_backend_t {
    GF_BACKEND_AUTO = 0,
    GF_BACKEND_METAL = 1,
    GF_BACKEND_OPENGL = 2,
    GF_BACKEND_CPU = 3
} gf_backend_t;

typedef enum gf_degradation_tier_t {
    GF_TIER_HIGH = 0,
    GF_TIER_MEDIUM = 1,
    GF_TIER_LOW = 2,
    GF_TIER_CPU_FALLBACK = 3
} gf_degradation_tier_t;

typedef enum gf_disintegration_style_t {
    GF_STYLE_SLOW_CINEMATIC_DRIFT = 0,
    GF_STYLE_WIND_RIGHT = 1,
    GF_STYLE_WIND_LEFT = 2,
    GF_STYLE_RISING_UPWARD = 3,
    GF_STYLE_OUTWARD_EXPLOSION = 4
} gf_disintegration_style_t;

typedef struct gf_version_info_t {
    uint32_t abi_version;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t struct_size_config;
    uint32_t struct_size_metrics;
    const char* engine_name;
    const char* build_platform;
} gf_version_info_t;

/* 36 bytes, naturally 4-byte aligned, zero implicit padding */
typedef struct gf_effect_config_t {
    int32_t style;                  /* gf_disintegration_style_t */
    float effect_duration;          /* [0.5, 8.0] s */
    float particle_density;         /* [0.1, 1.0] */
    float particle_size;            /* [1.0, 12.0] px */
    float wind_direction;           /* [0.0, 360.0] deg */
    float wind_intensity;           /* [0.0, 2.0] */
    float turbulence;               /* [0.0, 2.0] */
    float disintegration_spread;    /* [0.1, 1.0] */
    float fade_duration;            /* [0.3, 5.0] s */
} gf_effect_config_t;

/* 32 bytes, naturally aligned, zero implicit padding on LP64/LLP64 */
typedef struct gf_metrics_t {
    uint32_t active_particles;
    uint32_t emitted_this_frame;
    uint32_t outside_mask_spawn_count;
    int32_t active_backend;         /* gf_backend_t */
    int32_t degradation_tier;       /* gf_degradation_tier_t */
    float render_ms;
    uint64_t first_emission_timestamp_ns;
} gf_metrics_t;

typedef struct gf_engine gf_engine_t;

GF_API uint32_t gf_engine_abi_version(void);
GF_API int32_t gf_engine_version_info(gf_version_info_t* out_info);
GF_API const char* gf_engine_status_string(int32_t status_code);

GF_API gf_engine_t* gf_engine_create(
    int32_t width,
    int32_t height,
    int32_t preferred_backend,
    uint64_t seed
);

GF_API int32_t gf_engine_set_config(
    gf_engine_t* engine,
    const gf_effect_config_t* cfg
);

GF_API int32_t gf_engine_trigger(
    gf_engine_t* engine,
    double t_trigger_sec
);

GF_API int32_t gf_engine_reset(gf_engine_t* engine);

GF_API int32_t gf_engine_step_and_render(
    gf_engine_t* engine,
    const uint8_t* live_rgb,
    const uint8_t* clean_rgb,
    const float* soft_mask,
    const float* edge_dist,
    double dt,
    double elapsed,
    uint8_t allow_live_read,
    uint8_t* out_rgb,
    gf_metrics_t* out_metrics
);

GF_API int32_t gf_engine_force_tier(
    gf_engine_t* engine,
    int32_t tier
);

GF_API void gf_engine_destroy(gf_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif /* GF_ENGINE_H */

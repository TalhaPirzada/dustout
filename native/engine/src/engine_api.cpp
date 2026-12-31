#include "gf_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>
#include <vector>

static_assert(sizeof(gf_effect_config_t) == 36, "gf_effect_config_t must remain 36 bytes");
static_assert(sizeof(gf_metrics_t) == 32, "gf_metrics_t must remain 32 bytes");

namespace {

/* Structure-of-arrays particle storage (mirrors dustout.particles.engine). */
struct Particles {
    std::vector<float> x, y, vx, vy, birth, life;
    std::vector<uint8_t> rgb;
    size_t size() const { return x.size(); }
    void clear() {
        x.clear(); y.clear(); vx.clear(); vy.clear(); birth.clear(); life.clear(); rgb.clear();
    }
};

/* SplitMix64 PRNG: deterministic for a given seed and call sequence. */
struct Rng {
    uint64_t state = 0;
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
    float normal() {
        const float u1 = std::max(uniform(), 1e-7f);
        const float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

}  // namespace

struct gf_engine {
    int32_t width;
    int32_t height;
    size_t rgb_bytes;
    int32_t preferred_backend;
    int32_t active_backend;
    int32_t degradation_tier;
    uint64_t seed;
    gf_effect_config_t config;
    bool triggered;
    double t_trigger_sec;
    uint64_t first_emission_timestamp_ns;
    uint64_t trigger_count;
    double prev_progress;
    bool has_origin;
    float origin_x;
    float origin_y;
    Rng rng;
    Particles particles;
    std::vector<float> noise;      /* uniform [0,1] coherent noise, width*height */
};

namespace {

constexpr int32_t kMaxDimension = 16384;

bool in_range_f(float value, float min_v, float max_v) {
    return std::isfinite(value) && value >= min_v && value <= max_v;
}

bool validate_config(const gf_effect_config_t& cfg) {
    if (cfg.style < GF_STYLE_SLOW_CINEMATIC_DRIFT || cfg.style > GF_STYLE_OUTWARD_EXPLOSION) {
        return false;
    }
    if (!in_range_f(cfg.effect_duration, 0.5f, 8.0f)) {
        return false;
    }
    if (!in_range_f(cfg.particle_density, 0.1f, 1.0f)) {
        return false;
    }
    if (!in_range_f(cfg.particle_size, 1.0f, 12.0f)) {
        return false;
    }
    if (!in_range_f(cfg.wind_direction, 0.0f, 360.0f)) {
        return false;
    }
    if (!in_range_f(cfg.wind_intensity, 0.0f, 2.0f)) {
        return false;
    }
    if (!in_range_f(cfg.turbulence, 0.0f, 2.0f)) {
        return false;
    }
    if (!in_range_f(cfg.disintegration_spread, 0.1f, 1.0f)) {
        return false;
    }
    if (!in_range_f(cfg.fade_duration, 0.3f, 5.0f)) {
        return false;
    }
    return true;
}

gf_effect_config_t default_config() {
    gf_effect_config_t cfg{};
    cfg.style = GF_STYLE_SLOW_CINEMATIC_DRIFT;
    cfg.effect_duration = 2.5f;
    cfg.particle_density = 0.65f;
    cfg.particle_size = 3.5f;
    cfg.wind_direction = 340.0f;
    cfg.wind_intensity = 0.6f;
    cfg.turbulence = 0.5f;
    cfg.disintegration_spread = 0.5f;
    cfg.fade_duration = 1.5f;
    return cfg;
}

const char* platform_name() {
#if defined(__APPLE__)
    return "macos";
#elif defined(_WIN32)
    return "windows";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}


/* ---- Effect model: keep in sync with src/dustout/particles/engine.py ---- */
constexpr float kThresholdSpan = 0.9f;
constexpr double kOnsetProgress = 0.02;
constexpr float kFadeTailFraction = 0.4f;
constexpr float kSpawnProbability = 0.6f;
constexpr float kHaloThreshold = 0.02f;
constexpr float kForegroundThreshold = 0.5f;
constexpr float kVerticalEdgeRamp = 4.0f;
constexpr float kTurbulenceAccel = 220.0f;
constexpr size_t kBaseParticleCap = 200000;
constexpr double kMaxDt = 0.25;

struct StyleDynamics {
    float launch_wind, launch_lift, launch_jitter;
    float accel_wind, accel_lift, drag;
    float radial_speed, radial_speed_jitter;
    float vertical_order;
};

/* Indexed by gf_disintegration_style_t. */
constexpr StyleDynamics kStyles[5] = {
    {45.0f, 60.0f, 12.0f, 20.0f, 50.0f, 0.5f, 0.0f, 0.0f, 0.5f},   /* slow cinematic drift */
    {90.0f, 10.0f, 15.0f, 160.0f, 5.0f, 0.2f, 0.0f, 0.0f, 0.0f},   /* wind right */
    {90.0f, 10.0f, 15.0f, 160.0f, 5.0f, 0.2f, 0.0f, 0.0f, 0.0f},   /* wind left */
    {15.0f, 70.0f, 15.0f, 10.0f, 60.0f, 0.3f, 0.0f, 0.0f, -0.35f}, /* rising upward */
    {20.0f, 0.0f, 20.0f, 10.0f, 0.0f, 1.6f, 170.0f, 150.0f, 0.0f}, /* outward explosion */
};

float tier_budget(int32_t tier) {
    switch (tier) {
        case GF_TIER_MEDIUM: return 0.6f;
        case GF_TIER_LOW: return 0.35f;
        case GF_TIER_CPU_FALLBACK: return 0.5f;
        default: return 1.0f;
    }
}

/* Multi-octave value noise, then rank-equalized to a uniform [0, 1] distribution. */
void build_noise(gf_engine_t* e) {
    const int w = e->width, h = e->height;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<float> acc(n, 0.0f);
    Rng rng{e->seed ^ 0xA5A5A5A5A5A5A5A5ull};
    float amp = 1.0f;
    float cell = std::max(8.0f, static_cast<float>(std::min(w, h)) / 10.0f);
    for (int octave = 0; octave < 3; ++octave) {
        const int gw = static_cast<int>(std::ceil(w / cell)) + 2;
        const int gh = static_cast<int>(std::ceil(h / cell)) + 2;
        std::vector<float> grid(static_cast<size_t>(gw) * gh);
        for (float& g : grid) g = rng.uniform();
        for (int y = 0; y < h; ++y) {
            const float gy = y / cell;
            const int y0 = static_cast<int>(gy);
            float ty = gy - y0;
            ty = ty * ty * (3.0f - 2.0f * ty);
            for (int x = 0; x < w; ++x) {
                const float gx = x / cell;
                const int x0 = static_cast<int>(gx);
                float tx = gx - x0;
                tx = tx * tx * (3.0f - 2.0f * tx);
                const float a = grid[static_cast<size_t>(y0) * gw + x0];
                const float b = grid[static_cast<size_t>(y0) * gw + x0 + 1];
                const float c = grid[static_cast<size_t>(y0 + 1) * gw + x0];
                const float d = grid[static_cast<size_t>(y0 + 1) * gw + x0 + 1];
                acc[static_cast<size_t>(y) * w + x] +=
                    amp * ((a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty);
            }
        }
        amp *= 0.5f;
        cell = std::max(2.0f, cell * 0.5f);
    }
    /* Histogram equalization over 1024 bins. */
    float lo = acc[0], hi = acc[0];
    for (float v : acc) { lo = std::min(lo, v); hi = std::max(hi, v); }
    const float span = std::max(hi - lo, 1e-6f);
    constexpr int kBins = 1024;
    std::vector<uint32_t> hist(kBins, 0);
    std::vector<uint16_t> bin(n);
    for (size_t i = 0; i < n; ++i) {
        const int b = std::min(kBins - 1, static_cast<int>((acc[i] - lo) / span * kBins));
        bin[i] = static_cast<uint16_t>(b);
        ++hist[b];
    }
    std::vector<float> cdf(kBins);
    uint64_t running = 0;
    for (int b = 0; b < kBins; ++b) {
        running += hist[b];
        cdf[b] = static_cast<float>(running) / static_cast<float>(n);
    }
    e->noise.resize(n);
    for (size_t i = 0; i < n; ++i) e->noise[i] = cdf[bin[i]];
}

void reset_effect(gf_engine_t* e) {
    e->particles.clear();
    e->triggered = false;
    e->t_trigger_sec = 0.0;
    e->first_emission_timestamp_ns = 0u;
    e->prev_progress = -1.0;
    e->has_origin = false;
}

void integrate(gf_engine_t* e, float scale, float dt) {
    Particles& p = e->particles;
    if (p.size() == 0 || dt <= 0.0f) return;
    const gf_effect_config_t& cfg = e->config;
    const StyleDynamics& dyn = kStyles[cfg.style];
    const float theta = cfg.wind_direction * 0.0174532925f;
    const float wx = std::cos(theta) * cfg.wind_intensity;
    const float wy = std::sin(theta) * cfg.wind_intensity;
    const float ax = wx * dyn.accel_wind * scale * dt;
    const float ay = (wy * dyn.accel_wind - dyn.accel_lift) * scale * dt;
    const float turb = cfg.turbulence * kTurbulenceAccel * scale * dt;
    const float damp = std::exp(-dyn.drag * dt);
    for (size_t i = 0; i < p.size(); ++i) {
        p.vx[i] = (p.vx[i] + ax + e->rng.normal() * turb) * damp;
        p.vy[i] = (p.vy[i] + ay + e->rng.normal() * turb) * damp;
        p.x[i] += p.vx[i] * dt;
        p.y[i] += p.vy[i] * dt;
    }
}

void cull(gf_engine_t* e, float elapsed) {
    Particles& p = e->particles;
    if (p.size() == 0) return;
    const gf_effect_config_t& cfg = e->config;
    if (elapsed >= cfg.effect_duration + kFadeTailFraction * cfg.fade_duration) {
        p.clear();
        return;
    }
    const float margin = std::max(4.0f, cfg.particle_size);
    size_t k = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const bool alive = (elapsed - p.birth[i]) < p.life[i] && p.x[i] > -margin &&
                           p.x[i] < e->width + margin && p.y[i] > -margin &&
                           p.y[i] < e->height + margin;
        if (!alive) continue;
        p.x[k] = p.x[i]; p.y[k] = p.y[i]; p.vx[k] = p.vx[i]; p.vy[k] = p.vy[i];
        p.birth[k] = p.birth[i]; p.life[k] = p.life[i];
        std::memcpy(&p.rgb[k * 3], &p.rgb[i * 3], 3);
        ++k;
    }
    p.x.resize(k); p.y.resize(k); p.vx.resize(k); p.vy.resize(k);
    p.birth.resize(k); p.life.resize(k); p.rgb.resize(k * 3);
}

/* Erode the silhouette in out_rgb and emit particles; returns emitted count. */
uint32_t erode_and_emit(gf_engine_t* e, const uint8_t* live, const uint8_t* clean,
                        const float* soft, const float* edge, float elapsed, float scale,
                        uint8_t* out, uint32_t* outside_count) {
    const gf_effect_config_t& cfg = e->config;
    const StyleDynamics& dyn = kStyles[cfg.style];
    const int w = e->width, h = e->height;
    const float spread = cfg.disintegration_spread;
    const double progress = elapsed / cfg.effect_duration + kOnsetProgress;
    const float prog = static_cast<float>(progress);
    const float prev = static_cast<float>(e->prev_progress);
    const bool use_prev = e->prev_progress > 0.0;
    const float v = std::fabs(dyn.vertical_order);

    if (!e->has_origin) {
        double sx = 0.0, sy = 0.0, cnt = 0.0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (soft[static_cast<size_t>(y) * w + x] >= kForegroundThreshold) {
                    sx += x; sy += y; cnt += 1.0;
                }
        if (cnt > 0.0) {
            e->has_origin = true;
            e->origin_x = static_cast<float>(sx / cnt);
            e->origin_y = static_cast<float>(sy / cnt);
        }
    }

    const float prob = cfg.particle_density * kSpawnProbability * tier_budget(e->degradation_tier);
    const size_t cap = std::max<size_t>(1, static_cast<size_t>(kBaseParticleCap * tier_budget(e->degradation_tier)));
    const float theta = cfg.wind_direction * 0.0174532925f;
    const float wx = std::cos(theta) * cfg.wind_intensity;
    const float wy = std::sin(theta) * cfg.wind_intensity;
    const float ox = e->has_origin ? e->origin_x : w * 0.5f;
    const float oy = e->has_origin ? e->origin_y : h * 0.5f;
    Particles& p = e->particles;
    uint32_t emitted = 0;
    *outside_count = 0;

    for (int y = 0; y < h; ++y) {
        float ramp = (y + 0.5f) / h;
        if (dyn.vertical_order < 0.0f) ramp = 1.0f - ramp;
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const float s = std::isfinite(soft[i]) ? soft[i] : 0.0f;
            if (s <= kHaloThreshold) continue;
            float ed = edge ? edge[i] : 0.0f;
            if (!std::isfinite(ed)) ed = 0.0f;
            const float base = ed * (1.0f - spread) + e->noise[i] * spread;
            float t = base;
            if (v > 0.0f) {
                t = base * (1.0f - v) + std::min(base * kVerticalEdgeRamp, 1.0f) * ramp * v;
            }
            t *= kThresholdSpan;
            if (!(t < prog)) continue;
            std::memcpy(out + i * 3, clean + i * 3, 3);
            if (s < kForegroundThreshold) continue; /* halo: erode, never spawn */
            if (use_prev && t < prev) continue;      /* already emitted earlier */
            if (e->rng.uniform() >= prob || p.size() >= cap) continue;

            const float px = x + e->rng.uniform() - 0.5f;
            const float py = y + e->rng.uniform() - 0.5f;
            float vx = wx * dyn.launch_wind + e->rng.normal() * dyn.launch_jitter;
            float vy = wy * dyn.launch_wind - dyn.launch_lift + e->rng.normal() * dyn.launch_jitter;
            if (dyn.radial_speed > 0.0f) {
                const float dx = px - ox, dy = py - oy;
                const float inv = 1.0f / (std::sqrt(dx * dx + dy * dy) + 1e-3f);
                const float speed = dyn.radial_speed + dyn.radial_speed_jitter * e->rng.uniform();
                vx += dx * inv * speed;
                vy += dy * inv * speed;
            }
            p.x.push_back(px);
            p.y.push_back(py);
            p.vx.push_back(vx * scale);
            p.vy.push_back(vy * scale);
            p.birth.push_back(elapsed);
            p.life.push_back(cfg.fade_duration * (0.55f + 0.45f * e->rng.uniform()));
            p.rgb.insert(p.rgb.end(), live + i * 3, live + i * 3 + 3);
            ++emitted;
        }
    }
    e->prev_progress = progress;
    return emitted;
}

void render_particles(const gf_engine_t* e, float elapsed, uint8_t* out) {
    const Particles& p = e->particles;
    if (p.size() == 0) return;
    const gf_effect_config_t& cfg = e->config;
    float tail = 1.0f;
    if (elapsed > cfg.effect_duration) {
        tail = std::max(0.0f, 1.0f - (elapsed - cfg.effect_duration) / (kFadeTailFraction * cfg.fade_duration));
    }
    const int k = std::max(1, static_cast<int>(std::lround(cfg.particle_size)));
    const int r_lo = (k - 1) / 2;
    const int r_hi = k / 2;
    const int w = e->width, h = e->height;
    for (size_t i = 0; i < p.size(); ++i) {
        const float age = std::max(0.0f, elapsed - p.birth[i]);
        float a = std::clamp(1.0f - age / p.life[i], 0.0f, 1.0f);
        a = std::pow(a, 0.8f) * tail;
        if (a <= 0.0f) continue;
        const int cx = static_cast<int>(std::lround(p.x[i]));
        const int cy = static_cast<int>(std::lround(p.y[i]));
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
        const int x0 = std::max(0, cx - r_lo), x1 = std::min(w - 1, cx + r_hi);
        const int y0 = std::max(0, cy - r_lo), y1 = std::min(h - 1, cy + r_hi);
        const uint8_t* c = &p.rgb[i * 3];
        for (int y = y0; y <= y1; ++y) {
            uint8_t* row = out + (static_cast<size_t>(y) * w) * 3;
            for (int x = x0; x <= x1; ++x) {
                uint8_t* px = row + static_cast<size_t>(x) * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    px[ch] = static_cast<uint8_t>(std::lround(px[ch] + (c[ch] - px[ch]) * a));
                }
            }
        }
    }
}

}  // namespace

extern "C" {

GF_API uint32_t gf_engine_abi_version(void) {
    return GF_ENGINE_ABI_VERSION;
}

GF_API int32_t gf_engine_version_info(gf_version_info_t* out_info) {
    if (!out_info) {
        return GF_ERR_NULL_POINTER;
    }
    out_info->abi_version = GF_ENGINE_ABI_VERSION;
    out_info->abi_major = GF_ENGINE_ABI_MAJOR;
    out_info->abi_minor = GF_ENGINE_ABI_MINOR;
    out_info->struct_size_config = static_cast<uint32_t>(sizeof(gf_effect_config_t));
    out_info->struct_size_metrics = static_cast<uint32_t>(sizeof(gf_metrics_t));
    out_info->engine_name = "gf_engine";
    out_info->build_platform = platform_name();
    return GF_OK;
}

GF_API const char* gf_engine_status_string(int32_t status_code) {
    switch (status_code) {
        case GF_OK:
            return "GF_OK";
        case GF_ERR_NULL_POINTER:
            return "GF_ERR_NULL_POINTER";
        case GF_ERR_INVALID_ARGUMENT:
            return "GF_ERR_INVALID_ARGUMENT";
        case GF_ERR_INVALID_CONFIG:
            return "GF_ERR_INVALID_CONFIG";
        case GF_ERR_OUT_OF_MEMORY:
            return "GF_ERR_OUT_OF_MEMORY";
        case GF_ERR_BACKEND_UNAVAILABLE:
            return "GF_ERR_BACKEND_UNAVAILABLE";
        case GF_ERR_INTERNAL:
            return "GF_ERR_INTERNAL";
        default:
            return "GF_ERR_UNKNOWN";
    }
}

GF_API gf_engine_t* gf_engine_create(
    int32_t width,
    int32_t height,
    int32_t preferred_backend,
    uint64_t seed
) {
    if (width <= 0 || height <= 0 || width > kMaxDimension || height > kMaxDimension) {
        return nullptr;
    }
    if (preferred_backend < GF_BACKEND_AUTO || preferred_backend > GF_BACKEND_CPU) {
        return nullptr;
    }

    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (pixel_count > (static_cast<size_t>(-1) / 3u)) {
        return nullptr;
    }

    gf_engine_t* engine = new (std::nothrow) gf_engine_t();
    if (!engine) {
        return nullptr;
    }

    engine->width = width;
    engine->height = height;
    engine->rgb_bytes = pixel_count * 3u;
    engine->preferred_backend = preferred_backend;
    // The particle simulation runs on the CPU; Metal/OpenGL backends can slot in later.
    engine->active_backend = GF_BACKEND_CPU;
    engine->degradation_tier =
        (preferred_backend == GF_BACKEND_CPU) ? GF_TIER_CPU_FALLBACK : GF_TIER_HIGH;
    engine->seed = seed;
    engine->config = default_config();
    engine->trigger_count = 0u;
    reset_effect(engine);
    try {
        build_noise(engine);
    } catch (const std::bad_alloc&) {
        delete engine;
        return nullptr;
    }
    return engine;
}

GF_API int32_t gf_engine_set_config(
    gf_engine_t* engine,
    const gf_effect_config_t* cfg
) {
    if (!engine || !cfg) {
        return GF_ERR_NULL_POINTER;
    }
    if (!validate_config(*cfg)) {
        return GF_ERR_INVALID_CONFIG;
    }
    engine->config = *cfg;
    return GF_OK;
}

GF_API int32_t gf_engine_trigger(
    gf_engine_t* engine,
    double t_trigger_sec
) {
    if (!engine) {
        return GF_ERR_NULL_POINTER;
    }
    if (!std::isfinite(t_trigger_sec) || t_trigger_sec < 0.0) {
        return GF_ERR_INVALID_ARGUMENT;
    }
    reset_effect(engine);
    engine->rng.state = engine->seed * 0x9E3779B97F4A7C15ull + engine->trigger_count;
    ++engine->trigger_count;
    engine->triggered = true;
    engine->t_trigger_sec = t_trigger_sec;
    return GF_OK;
}

GF_API int32_t gf_engine_reset(gf_engine_t* engine) {
    if (!engine) {
        return GF_ERR_NULL_POINTER;
    }
    reset_effect(engine);
    return GF_OK;
}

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
) {
    if (!engine || !clean_rgb || !out_rgb || !out_metrics) {
        return GF_ERR_NULL_POINTER;
    }
    if (!std::isfinite(dt) || dt < 0.0 || !std::isfinite(elapsed) || elapsed < 0.0) {
        return GF_ERR_INVALID_ARGUMENT;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint32_t emitted = 0u;
    uint32_t outside = 0u;

    try {
        if (allow_live_read != 0u) {
            if (!live_rgb) {
                return GF_ERR_NULL_POINTER;
            }
            std::memcpy(out_rgb, live_rgb, engine->rgb_bytes);
        } else {
            /* Strict zero-leakage guard: live_rgb MUST NOT be dereferenced when allow_live_read == 0. */
            std::memcpy(out_rgb, clean_rgb, engine->rgb_bytes);
        }

        if (engine->triggered) {
            const float scale = static_cast<float>(std::min(engine->width, engine->height)) / 480.0f;
            const float el = static_cast<float>(elapsed);
            integrate(engine, scale, static_cast<float>(std::min(dt, kMaxDt)));
            cull(engine, el);
            if (allow_live_read != 0u && soft_mask) {
                emitted = erode_and_emit(engine, live_rgb, clean_rgb, soft_mask, edge_dist, el,
                                         scale, out_rgb, &outside);
                if (emitted > 0u && engine->first_emission_timestamp_ns == 0u) {
                    engine->first_emission_timestamp_ns =
                        static_cast<uint64_t>(std::llround((engine->t_trigger_sec + elapsed) * 1e9));
                }
            }
            render_particles(engine, el, out_rgb);
        }
    } catch (const std::bad_alloc&) {
        return GF_ERR_OUT_OF_MEMORY;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    out_metrics->active_particles = static_cast<uint32_t>(engine->particles.size());
    out_metrics->emitted_this_frame = emitted;
    out_metrics->outside_mask_spawn_count = outside;
    out_metrics->active_backend = engine->active_backend;
    out_metrics->degradation_tier = engine->degradation_tier;
    out_metrics->render_ms = static_cast<float>(elapsed_ms);
    out_metrics->first_emission_timestamp_ns = engine->first_emission_timestamp_ns;

    return GF_OK;
}

GF_API int32_t gf_engine_force_tier(
    gf_engine_t* engine,
    int32_t tier
) {
    if (!engine) {
        return GF_ERR_NULL_POINTER;
    }
    if (tier < GF_TIER_HIGH || tier > GF_TIER_CPU_FALLBACK) {
        return GF_ERR_INVALID_ARGUMENT;
    }
    engine->degradation_tier = tier;
    return GF_OK;
}

GF_API void gf_engine_destroy(gf_engine_t* engine) {
    delete engine;
}

}  // extern "C"

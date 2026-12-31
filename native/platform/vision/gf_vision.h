#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GF_VISION_QUALITY_FAST 0
#define GF_VISION_QUALITY_BALANCED 1
#define GF_VISION_QUALITY_ACCURATE 2

#define GF_VISION_OK 0
#define GF_VISION_ERR_UNSUPPORTED 1
#define GF_VISION_ERR_INVALID_ARG -1
#define GF_VISION_ERR_RUNTIME -2

/**
 * Probe whether macOS Vision person segmentation executes cleanly on this host.
 * Returns GF_VISION_OK (0) on success, GF_VISION_ERR_UNSUPPORTED (1) on old macOS,
 * or GF_VISION_ERR_RUNTIME (<0) with *out_native_error populated (e.g. -6662).
 */
int32_t gf_vision_probe(
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
);

/**
 * Segment a person foreground mask from an RGB24 frame into a C-contiguous
 * float32 mask in [0.0, 1.0] of dimensions (height, width).
 */
int32_t gf_vision_segment_rgb(
    const uint8_t* rgb_data,
    int32_t width,
    int32_t height,
    int32_t quality_level,
    float* out_mask_f32,
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
);

/** Landmarks per hand, and floats per landmark (x, y, confidence). */
#define GF_VISION_HAND_JOINTS 21
#define GF_VISION_HAND_FLOATS (GF_VISION_HAND_JOINTS * 3)

/**
 * Detect hand landmarks in an RGB24 frame.
 *
 * out_landmarks must hold max_hands * GF_VISION_HAND_FLOATS floats. For each of the
 * *out_count hands it receives 21 (x, y, confidence) triples: wrist, then thumb, index,
 * middle, ring and little finger, each from the base joint to the tip. x and y are in
 * [0, 1] with the origin at the top left. A landmark Vision could not place has
 * confidence 0.
 */
int32_t gf_vision_detect_hands_rgb(
    const uint8_t* rgb_data,
    int32_t width,
    int32_t height,
    int32_t max_hands,
    float* out_landmarks,
    int32_t* out_count,
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
);

#ifdef __cplusplus
}
#endif

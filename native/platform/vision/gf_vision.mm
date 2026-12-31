#import "gf_vision.h"

#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void write_error_msg(char* err_buf, int32_t err_buf_len, const char* msg) {
    if (err_buf == nullptr || err_buf_len <= 0) {
        return;
    }
    if (msg == nullptr) {
        err_buf[0] = '\0';
        return;
    }
    std::snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s", msg);
}

void write_nserror(NSError* error, int32_t* out_native_error, char* err_buf, int32_t err_buf_len) {
    if (error == nil) {
        if (out_native_error != nullptr) {
            *out_native_error = 0;
        }
        write_error_msg(err_buf, err_buf_len, "Unknown Vision error");
        return;
    }
    if (out_native_error != nullptr) {
        *out_native_error = static_cast<int32_t>(error.code);
    }
    NSString* desc = error.localizedDescription ?: @"Vision request failed";
    NSString* formatted = [NSString stringWithFormat:@"%@ (%ld): %@",
                           error.domain ?: @"VisionError",
                           static_cast<long>(error.code),
                           desc];
    write_error_msg(err_buf, err_buf_len, [formatted UTF8String]);
}

void resample_u8_to_f32(
    const uint8_t* src,
    int32_t src_w,
    int32_t src_h,
    size_t src_stride,
    float* dst,
    int32_t dst_w,
    int32_t dst_h
) {
    constexpr float kInv255 = 1.0f / 255.0f;
    if (src_w == dst_w && src_h == dst_h) {
        for (int32_t y = 0; y < dst_h; ++y) {
            const uint8_t* row = src + static_cast<size_t>(y) * src_stride;
            float* out_row = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
            for (int32_t x = 0; x < dst_w; ++x) {
                out_row[x] = static_cast<float>(row[x]) * kInv255;
            }
        }
        return;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int32_t y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * scale_y - 0.5f,
                                    0.0f,
                                    static_cast<float>(src_h - 1));
        const int32_t y0 = static_cast<int32_t>(std::floor(fy));
        const int32_t y1 = std::min(y0 + 1, src_h - 1);
        const float wy = fy - static_cast<float>(y0);
        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_stride;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_stride;
        float* out_row = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w);

        for (int32_t x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * scale_x - 0.5f,
                                        0.0f,
                                        static_cast<float>(src_w - 1));
            const int32_t x0 = static_cast<int32_t>(std::floor(fx));
            const int32_t x1 = std::min(x0 + 1, src_w - 1);
            const float wx = fx - static_cast<float>(x0);

            const float v00 = static_cast<float>(row0[x0]);
            const float v01 = static_cast<float>(row0[x1]);
            const float v10 = static_cast<float>(row1[x0]);
            const float v11 = static_cast<float>(row1[x1]);
            const float top = v00 + (v01 - v00) * wx;
            const float bot = v10 + (v11 - v10) * wx;
            const float val = (top + (bot - top) * wy) * kInv255;
            out_row[x] = std::clamp(val, 0.0f, 1.0f);
        }
    }
}

// Copy an RGB24 frame into a new BGRA pixel buffer (caller releases). Null on failure.
CVPixelBufferRef create_bgra_buffer(
    const uint8_t* rgb_data,
    int32_t width,
    int32_t height,
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
) {
    NSDictionary* attrs = @{
        (NSString*)kCVPixelBufferCGImageCompatibilityKey : @YES,
        (NSString*)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES,
        (NSString*)kCVPixelBufferIOSurfacePropertiesKey : @{},
    };
    CVPixelBufferRef pixelBuffer = nullptr;
    CVReturn cvRet = CVPixelBufferCreate(
        kCFAllocatorDefault,
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        kCVPixelFormatType_32BGRA,
        (__bridge CFDictionaryRef)attrs,
        &pixelBuffer
    );
    if (cvRet != kCVReturnSuccess || pixelBuffer == nullptr) {
        if (out_native_error != nullptr) {
            *out_native_error = static_cast<int32_t>(cvRet);
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "CVPixelBufferCreate failed with CVReturn %d", static_cast<int>(cvRet));
        write_error_msg(err_buf, err_buf_len, msg);
        return nullptr;
    }

    CVPixelBufferLockBaseAddress(pixelBuffer, 0);
    uint8_t* dstBase = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pixelBuffer));
    const size_t dstStride = CVPixelBufferGetBytesPerRow(pixelBuffer);
    const size_t srcStride = static_cast<size_t>(width) * 3u;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* srcRow = rgb_data + static_cast<size_t>(y) * srcStride;
        uint8_t* dstRow = dstBase + static_cast<size_t>(y) * dstStride;
        for (int32_t x = 0; x < width; ++x) {
            dstRow[x * 4 + 0] = srcRow[x * 3 + 2];  // B
            dstRow[x * 4 + 1] = srcRow[x * 3 + 1];  // G
            dstRow[x * 4 + 2] = srcRow[x * 3 + 0];  // R
            dstRow[x * 4 + 3] = 255;                // A
        }
    }
    CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);
    return pixelBuffer;
}

}  // namespace

extern "C" {

int32_t gf_vision_segment_rgb(
    const uint8_t* rgb_data,
    int32_t width,
    int32_t height,
    int32_t quality_level,
    float* out_mask_f32,
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
) {
    if (out_native_error != nullptr) {
        *out_native_error = 0;
    }
    write_error_msg(err_buf, err_buf_len, "");

    if (rgb_data == nullptr || out_mask_f32 == nullptr || width <= 0 || height <= 0) {
        write_error_msg(err_buf, err_buf_len, "Invalid arguments to gf_vision_segment_rgb");
        return GF_VISION_ERR_INVALID_ARG;
    }

    if (@available(macOS 12.0, *)) {
        @autoreleasepool {
            CVPixelBufferRef pixelBuffer =
                create_bgra_buffer(rgb_data, width, height, out_native_error, err_buf, err_buf_len);
            if (pixelBuffer == nullptr) {
                return GF_VISION_ERR_RUNTIME;
            }

            VNGeneratePersonSegmentationRequest* request =
                [[VNGeneratePersonSegmentationRequest alloc] init];
            if (quality_level >= GF_VISION_QUALITY_ACCURATE) {
                request.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelAccurate;
            } else if (quality_level == GF_VISION_QUALITY_BALANCED) {
                request.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelBalanced;
            } else {
                request.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelFast;
            }
            request.outputPixelFormat = kCVPixelFormatType_OneComponent8;

            VNImageRequestHandler* handler =
                [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pixelBuffer options:@{}];
            NSError* error = nil;
            BOOL ok = [handler performRequests:@[request] error:&error];
            CVPixelBufferRelease(pixelBuffer);

            if (!ok || error != nil) {
                write_nserror(error, out_native_error, err_buf, err_buf_len);
                return GF_VISION_ERR_RUNTIME;
            }

            VNPixelBufferObservation* obs = request.results.firstObject;
            if (obs == nil || obs.pixelBuffer == nullptr) {
                write_error_msg(err_buf, err_buf_len, "Vision returned empty segmentation results");
                return GF_VISION_ERR_RUNTIME;
            }

            CVPixelBufferRef maskBuf = obs.pixelBuffer;
            CVPixelBufferLockBaseAddress(maskBuf, kCVPixelBufferLock_ReadOnly);
            const int32_t maskW = static_cast<int32_t>(CVPixelBufferGetWidth(maskBuf));
            const int32_t maskH = static_cast<int32_t>(CVPixelBufferGetHeight(maskBuf));
            const size_t maskStride = CVPixelBufferGetBytesPerRow(maskBuf);
            const uint8_t* maskBase =
                static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(maskBuf));

            if (maskBase == nullptr || maskW <= 0 || maskH <= 0) {
                CVPixelBufferUnlockBaseAddress(maskBuf, kCVPixelBufferLock_ReadOnly);
                write_error_msg(err_buf, err_buf_len, "Invalid output mask pixel buffer");
                return GF_VISION_ERR_RUNTIME;
            }

            resample_u8_to_f32(
                maskBase,
                maskW,
                maskH,
                maskStride,
                out_mask_f32,
                width,
                height
            );
            CVPixelBufferUnlockBaseAddress(maskBuf, kCVPixelBufferLock_ReadOnly);
            return GF_VISION_OK;
        }
    } else {
        write_error_msg(err_buf, err_buf_len, "VNGeneratePersonSegmentationRequest requires macOS 12.0+");
        return GF_VISION_ERR_UNSUPPORTED;
    }
}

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
) {
    if (out_native_error != nullptr) {
        *out_native_error = 0;
    }
    if (out_count != nullptr) {
        *out_count = 0;
    }
    write_error_msg(err_buf, err_buf_len, "");

    if (rgb_data == nullptr || out_landmarks == nullptr || out_count == nullptr || width <= 0 ||
        height <= 0 || max_hands <= 0) {
        write_error_msg(err_buf, err_buf_len, "Invalid arguments to gf_vision_detect_hands_rgb");
        return GF_VISION_ERR_INVALID_ARG;
    }

    if (@available(macOS 11.0, *)) {
        @autoreleasepool {
            CVPixelBufferRef pixelBuffer =
                create_bgra_buffer(rgb_data, width, height, out_native_error, err_buf, err_buf_len);
            if (pixelBuffer == nullptr) {
                return GF_VISION_ERR_RUNTIME;
            }

            VNDetectHumanHandPoseRequest* request = [[VNDetectHumanHandPoseRequest alloc] init];
            request.maximumHandCount = static_cast<NSUInteger>(max_hands);
            VNImageRequestHandler* handler =
                [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pixelBuffer options:@{}];
            NSError* error = nil;
            BOOL ok = [handler performRequests:@[request] error:&error];
            CVPixelBufferRelease(pixelBuffer);
            if (!ok || error != nil) {
                write_nserror(error, out_native_error, err_buf, err_buf_len);
                return GF_VISION_ERR_RUNTIME;
            }

            NSArray<VNHumanHandPoseObservationJointName>* joints = @[
                VNHumanHandPoseObservationJointNameWrist,
                VNHumanHandPoseObservationJointNameThumbCMC,
                VNHumanHandPoseObservationJointNameThumbMP,
                VNHumanHandPoseObservationJointNameThumbIP,
                VNHumanHandPoseObservationJointNameThumbTip,
                VNHumanHandPoseObservationJointNameIndexMCP,
                VNHumanHandPoseObservationJointNameIndexPIP,
                VNHumanHandPoseObservationJointNameIndexDIP,
                VNHumanHandPoseObservationJointNameIndexTip,
                VNHumanHandPoseObservationJointNameMiddleMCP,
                VNHumanHandPoseObservationJointNameMiddlePIP,
                VNHumanHandPoseObservationJointNameMiddleDIP,
                VNHumanHandPoseObservationJointNameMiddleTip,
                VNHumanHandPoseObservationJointNameRingMCP,
                VNHumanHandPoseObservationJointNameRingPIP,
                VNHumanHandPoseObservationJointNameRingDIP,
                VNHumanHandPoseObservationJointNameRingTip,
                VNHumanHandPoseObservationJointNameLittleMCP,
                VNHumanHandPoseObservationJointNameLittlePIP,
                VNHumanHandPoseObservationJointNameLittleDIP,
                VNHumanHandPoseObservationJointNameLittleTip,
            ];

            int32_t count = 0;
            for (VNHumanHandPoseObservation* hand in request.results) {
                if (count >= max_hands) {
                    break;
                }
                NSError* pointsError = nil;
                NSDictionary<VNHumanHandPoseObservationJointName, VNRecognizedPoint*>* points =
                    [hand recognizedPointsForJointsGroupName:VNHumanHandPoseObservationJointsGroupNameAll
                                                       error:&pointsError];
                if (points == nil) {
                    continue;
                }
                float* out = out_landmarks + static_cast<size_t>(count) * GF_VISION_HAND_FLOATS;
                for (NSUInteger j = 0; j < GF_VISION_HAND_JOINTS; ++j) {
                    VNRecognizedPoint* p = points[joints[j]];
                    out[j * 3 + 0] = p != nil ? static_cast<float>(p.location.x) : 0.0f;
                    // Vision's origin is bottom-left; image rows count down from the top.
                    out[j * 3 + 1] = p != nil ? static_cast<float>(1.0 - p.location.y) : 0.0f;
                    out[j * 3 + 2] = p != nil ? static_cast<float>(p.confidence) : 0.0f;
                }
                ++count;
            }
            *out_count = count;
            return GF_VISION_OK;
        }
    } else {
        write_error_msg(err_buf, err_buf_len, "VNDetectHumanHandPoseRequest requires macOS 11.0+");
        return GF_VISION_ERR_UNSUPPORTED;
    }
}

int32_t gf_vision_probe(
    int32_t* out_native_error,
    char* err_buf,
    int32_t err_buf_len
) {
    constexpr int32_t kProbeW = 128;
    constexpr int32_t kProbeH = 96;
    std::vector<uint8_t> rgb(static_cast<size_t>(kProbeW) * static_cast<size_t>(kProbeH) * 3u, 64);
    std::vector<float> mask(static_cast<size_t>(kProbeW) * static_cast<size_t>(kProbeH), 0.0f);
    return gf_vision_segment_rgb(
        rgb.data(),
        kProbeW,
        kProbeH,
        GF_VISION_QUALITY_FAST,
        mask.data(),
        out_native_error,
        err_buf,
        err_buf_len
    );
}

}  // extern "C"

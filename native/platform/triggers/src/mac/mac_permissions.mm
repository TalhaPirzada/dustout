#include "gf_triggers.h"

#import <AVFoundation/AVFoundation.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Carbon/Carbon.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>

namespace {

int32_t map_av_auth_status(AVAuthorizationStatus status) {
    switch (status) {
        case AVAuthorizationStatusNotDetermined:
            return GF_AUTH_NOT_DETERMINED;
        case AVAuthorizationStatusRestricted:
            return GF_AUTH_RESTRICTED;
        case AVAuthorizationStatusDenied:
            return GF_AUTH_DENIED;
        case AVAuthorizationStatusAuthorized:
            return GF_AUTH_AUTHORIZED;
        default:
            return GF_AUTH_UNKNOWN;
    }
}

int32_t check_default_mic_available() {
    AudioDeviceID default_dev = kAudioObjectUnknown;
    UInt32 size = sizeof(default_dev);
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDefaultInputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    OSStatus st = AudioObjectGetPropertyData(
        kAudioObjectSystemObject, &addr, 0, nullptr, &size, &default_dev
    );
    if (st != noErr || default_dev == kAudioObjectUnknown) {
        return 0;
    }

    AudioObjectPropertyAddress streams_addr = {
        kAudioDevicePropertyStreams,
        kAudioObjectPropertyScopeInput,
        kAudioObjectPropertyElementMain
    };
    UInt32 streams_size = 0;
    st = AudioObjectGetPropertyDataSize(
        default_dev, &streams_addr, 0, nullptr, &streams_size
    );
    if (st != noErr || streams_size == 0) {
        return 0;
    }
    return 1;
}

int32_t check_camera_device_available() {
    @autoreleasepool {
        NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
        if (@available(macOS 14.0, *)) {
            [types addObject:AVCaptureDeviceTypeExternal];
        }
        AVCaptureDeviceDiscoverySession* session = [AVCaptureDeviceDiscoverySession
            discoverySessionWithDeviceTypes:types
                                  mediaType:AVMediaTypeVideo
                                   position:AVCaptureDevicePositionUnspecified];
        return (session.devices.count > 0) ? 1 : 0;
    }
}

int32_t check_carbon_hotkeys_supported() {
    CFDictionaryRef session_dict = CGSessionCopyCurrentDictionary();
    const bool has_gui_session = (session_dict != nullptr);
    if (session_dict != nullptr) {
        CFRelease(session_dict);
    }
    if (!has_gui_session) {
        return 0;
    }
    return (GetEventDispatcherTarget() != nullptr) ? 1 : 0;
}

}  // namespace

extern "C" {

int32_t gf_triggers_probe_permissions(gf_permission_probe_t* out_probe) {
    if (out_probe == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }

    @autoreleasepool {
        AVAuthorizationStatus mic_st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        AVAuthorizationStatus cam_st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];

        out_probe->mic_auth_status = map_av_auth_status(mic_st);
        out_probe->mic_device_available = check_default_mic_available();
        out_probe->cam_auth_status = map_av_auth_status(cam_st);
        out_probe->cam_device_available = check_camera_device_available();
        out_probe->listen_event_access = CGPreflightListenEventAccess() ? 1 : 0;
        out_probe->accessibility_trusted = AXIsProcessTrusted() ? 1 : 0;
        out_probe->carbon_hotkeys_supported = check_carbon_hotkeys_supported();
        out_probe->reserved = 0;
    }

    return GF_TRIGGERS_OK;
}

}  // extern "C"

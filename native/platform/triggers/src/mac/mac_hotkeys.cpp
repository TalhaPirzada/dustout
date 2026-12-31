#include "gf_triggers.h"

#include <Carbon/Carbon.h>

#include <atomic>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>

namespace {

constexpr OSType kDustoutHotKeySignature = 0x4746484B;  // 'GFHK'

UInt32 map_modifiers_to_carbon(uint32_t gf_mods) {
    UInt32 out = 0;
    if ((gf_mods & GF_MOD_CTRL) != 0u) {
        out |= controlKey;
    }
    if ((gf_mods & GF_MOD_ALT) != 0u) {
        out |= optionKey;
    }
    if ((gf_mods & GF_MOD_SHIFT) != 0u) {
        out |= shiftKey;
    }
    if ((gf_mods & GF_MOD_CMD_OR_WIN) != 0u) {
        out |= cmdKey;
    }
    return out;
}

}  // namespace

struct gf_hotkey_ctx {
    gf_hotkey_cb callback = nullptr;
    void* user_data = nullptr;

    std::mutex mutex;
    std::unordered_map<int32_t, EventHotKeyRef> registered;
    EventHandlerRef handler_ref = nullptr;
    std::atomic<bool> running{false};
    std::thread worker;
};

namespace {

OSStatus carbon_hotkey_handler(
    EventHandlerCallRef /*next_handler*/,
    EventRef event,
    void* user_data
) {
    auto* ctx = static_cast<gf_hotkey_ctx_t*>(user_data);
    if (ctx == nullptr || event == nullptr) {
        return eventNotHandledErr;
    }

    EventHotKeyID hk_id{};
    const OSStatus st = GetEventParameter(
        event,
        kEventParamDirectObject,
        typeEventHotKeyID,
        nullptr,
        sizeof(hk_id),
        nullptr,
        &hk_id
    );
    if (st != noErr || hk_id.signature != kDustoutHotKeySignature) {
        return eventNotHandledErr;
    }

    if (ctx->callback != nullptr) {
        const uint64_t now_ns = gf_triggers_monotonic_now_ns();
        ctx->callback(static_cast<int32_t>(hk_id.id), now_ns, ctx->user_data);
    }
    return noErr;
}

void hotkey_event_loop(gf_hotkey_ctx_t* ctx) {
    while (ctx->running.load(std::memory_order_acquire)) {
        EventRef evt = nullptr;
        const OSStatus st = ReceiveNextEvent(
            0,
            nullptr,
            kEventDurationMillisecond * 50,
            true,
            &evt
        );
        if (st == noErr && evt != nullptr) {
            SendEventToEventTarget(evt, GetEventDispatcherTarget());
            ReleaseEvent(evt);
        }
    }
}

}  // namespace

extern "C" {

gf_hotkey_ctx_t* gf_hotkey_create(gf_hotkey_cb cb, void* user_data) {
    auto* ctx = new (std::nothrow) gf_hotkey_ctx();
    if (ctx == nullptr) {
        return nullptr;
    }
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
    if (ctx == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    if (hotkey_id < 0) {
        return GF_TRIGGERS_ERR_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto existing = ctx->registered.find(hotkey_id);
    if (existing != ctx->registered.end()) {
        UnregisterEventHotKey(existing->second);
        ctx->registered.erase(existing);
    }

    EventTargetRef target = GetEventDispatcherTarget();
    if (target == nullptr) {
        return GF_TRIGGERS_ERR_NOT_SUPPORTED;
    }

    EventHotKeyID hk_id{};
    hk_id.signature = kDustoutHotKeySignature;
    hk_id.id = static_cast<UInt32>(hotkey_id);

    EventHotKeyRef hk_ref = nullptr;
    const UInt32 carbon_mods = map_modifiers_to_carbon(modifiers);
    const OSStatus st = RegisterEventHotKey(
        static_cast<UInt32>(key_code),
        carbon_mods,
        hk_id,
        target,
        0,
        &hk_ref
    );
    if (st != noErr || hk_ref == nullptr) {
        return GF_TRIGGERS_ERR_REGISTRATION_FAILED;
    }

    ctx->registered[hotkey_id] = hk_ref;
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_unregister(gf_hotkey_ctx_t* ctx, int32_t hotkey_id) {
    if (ctx == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto it = ctx->registered.find(hotkey_id);
    if (it == ctx->registered.end()) {
        return GF_TRIGGERS_ERR_INVALID_ARGUMENT;
    }
    UnregisterEventHotKey(it->second);
    ctx->registered.erase(it);
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_unregister_all(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    for (auto& kv : ctx->registered) {
        if (kv.second != nullptr) {
            UnregisterEventHotKey(kv.second);
        }
    }
    ctx->registered.clear();
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_start(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->running.load(std::memory_order_acquire)) {
        return GF_TRIGGERS_ERR_ALREADY_RUNNING;
    }

    EventTargetRef target = GetEventDispatcherTarget();
    if (target == nullptr) {
        return GF_TRIGGERS_ERR_NOT_SUPPORTED;
    }

    EventTypeSpec spec{};
    spec.eventClass = kEventClassKeyboard;
    spec.eventKind = kEventHotKeyPressed;

    const OSStatus st = InstallEventHandler(
        target,
        NewEventHandlerUPP(carbon_hotkey_handler),
        1,
        &spec,
        ctx,
        &ctx->handler_ref
    );
    if (st != noErr || ctx->handler_ref == nullptr) {
        ctx->handler_ref = nullptr;
        return GF_TRIGGERS_ERR_INTERNAL;
    }

    ctx->running.store(true, std::memory_order_release);
    try {
        ctx->worker = std::thread(hotkey_event_loop, ctx);
    } catch (...) {
        ctx->running.store(false, std::memory_order_release);
        RemoveEventHandler(ctx->handler_ref);
        ctx->handler_ref = nullptr;
        return GF_TRIGGERS_ERR_INTERNAL;
    }
    return GF_TRIGGERS_OK;
}

int32_t gf_hotkey_stop(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) {
        return GF_TRIGGERS_ERR_NULL_POINTER;
    }

    std::thread to_join;
    EventHandlerRef handler_to_remove = nullptr;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        ctx->running.store(false, std::memory_order_release);
        if (ctx->worker.joinable()) {
            to_join = std::move(ctx->worker);
        }
        handler_to_remove = ctx->handler_ref;
        ctx->handler_ref = nullptr;
    }

    if (to_join.joinable()) {
        to_join.join();
    }
    if (handler_to_remove != nullptr) {
        RemoveEventHandler(handler_to_remove);
    }
    return GF_TRIGGERS_OK;
}

void gf_hotkey_destroy(gf_hotkey_ctx_t* ctx) {
    if (ctx == nullptr) {
        return;
    }
    gf_hotkey_stop(ctx);
    gf_hotkey_unregister_all(ctx);
    delete ctx;
}

}  // extern "C"

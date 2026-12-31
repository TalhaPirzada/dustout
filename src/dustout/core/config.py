"""Validated EffectConfig, style presets, and parameter bounds for Mode 3."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any

from dustout.core.types import DisintegrationStyle

_UNSET = object()

CONTROL_BOUNDS: dict[str, tuple[float, float]] = {
    "effect_duration": (0.5, 8.0),
    "particle_density": (0.1, 1.0),
    "particle_size": (1.0, 12.0),
    "wind_direction": (0.0, 360.0),
    "wind_intensity": (0.0, 2.0),
    "turbulence": (0.0, 2.0),
    "disintegration_spread": (0.1, 1.0),
    "fade_duration": (0.3, 5.0),
    "snap_sensitivity": (0.0, 1.0),
}

PRESET_FIELDS: frozenset[str] = frozenset(
    {
        "wind_direction",
        "wind_intensity",
        "turbulence",
        "disintegration_spread",
        "fade_duration",
    }
)

ALL_CONTROL_FIELDS: frozenset[str] = frozenset(CONTROL_BOUNDS.keys()) | {
    "snap_enabled",
    "gesture_enabled",
}

STYLE_PRESETS: dict[DisintegrationStyle, dict[str, float]] = {
    DisintegrationStyle.SLOW_CINEMATIC_DRIFT: {
        "wind_direction": 340.0,
        "wind_intensity": 0.6,
        "turbulence": 0.5,
        "disintegration_spread": 0.5,
        "fade_duration": 1.5,
    },
    DisintegrationStyle.WIND_RIGHT: {
        "wind_direction": 0.0,
        "wind_intensity": 1.2,
        "turbulence": 0.45,
        "disintegration_spread": 0.6,
        "fade_duration": 1.4,
    },
    DisintegrationStyle.WIND_LEFT: {
        "wind_direction": 180.0,
        "wind_intensity": 1.2,
        "turbulence": 0.45,
        "disintegration_spread": 0.6,
        "fade_duration": 1.4,
    },
    DisintegrationStyle.RISING_UPWARD: {
        "wind_direction": 270.0,
        "wind_intensity": 1.0,
        "turbulence": 0.6,
        "disintegration_spread": 0.55,
        "fade_duration": 1.6,
    },
    DisintegrationStyle.OUTWARD_EXPLOSION: {
        "wind_direction": 0.0,
        "wind_intensity": 0.3,
        "turbulence": 0.9,
        "disintegration_spread": 0.85,
        "fade_duration": 1.2,
    },
}

DEFAULT_NON_PRESET_CONTROLS: dict[str, Any] = {
    "effect_duration": 2.5,
    "particle_density": 0.65,
    "particle_size": 3.5,
    "snap_sensitivity": 0.5,
    "snap_enabled": True,
    "gesture_enabled": True,
}


def _validate_style(value: Any) -> DisintegrationStyle:
    if isinstance(value, DisintegrationStyle):
        return value
    if isinstance(value, str):
        try:
            return DisintegrationStyle(value)
        except ValueError as exc:
            valid = ", ".join(s.value for s in DisintegrationStyle)
            raise ValueError(f"Invalid style {value!r}; expected one of: {valid}") from exc
    raise TypeError(f"style must be DisintegrationStyle or str, got {type(value).__name__}")


def _validate_float_control(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    min_v, max_v = CONTROL_BOUNDS[name]
    if val < min_v or val > max_v:
        raise ValueError(f"{name}={val} out of allowed range [{min_v}, {max_v}]")
    return val


SWITCH_FIELDS: tuple[str, ...] = ("snap_enabled", "gesture_enabled")


def _validate_switch(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")
    return value


@dataclass(init=False, slots=True)
class EffectConfig:
    """Validated Mode 3 effect and trigger configuration with style presets."""

    style: DisintegrationStyle
    effect_duration: float
    particle_density: float
    particle_size: float
    wind_direction: float
    wind_intensity: float
    turbulence: float
    disintegration_spread: float
    fade_duration: float
    snap_sensitivity: float
    snap_enabled: bool
    gesture_enabled: bool
    overridden_fields: set[str] = field(default_factory=set)

    def __init__(
        self,
        style: DisintegrationStyle | str = DisintegrationStyle.SLOW_CINEMATIC_DRIFT,
        effect_duration: float = DEFAULT_NON_PRESET_CONTROLS["effect_duration"],
        particle_density: float = DEFAULT_NON_PRESET_CONTROLS["particle_density"],
        particle_size: float = DEFAULT_NON_PRESET_CONTROLS["particle_size"],
        wind_direction: Any = _UNSET,
        wind_intensity: Any = _UNSET,
        turbulence: Any = _UNSET,
        disintegration_spread: Any = _UNSET,
        fade_duration: Any = _UNSET,
        snap_sensitivity: float = DEFAULT_NON_PRESET_CONTROLS["snap_sensitivity"],
        snap_enabled: bool = DEFAULT_NON_PRESET_CONTROLS["snap_enabled"],
        overridden_fields: Iterable[str] | None = None,
        gesture_enabled: bool = DEFAULT_NON_PRESET_CONTROLS["gesture_enabled"],
    ) -> None:
        validated_style = _validate_style(style)
        preset = STYLE_PRESETS[validated_style]

        overrides: set[str] = set()
        if overridden_fields is not None:
            for item in overridden_fields:
                if item not in PRESET_FIELDS:
                    raise ValueError(
                        f"Unknown preset override field {item!r}; allowed: {sorted(PRESET_FIELDS)}"
                    )
                overrides.add(item)

        preset_inputs = {
            "wind_direction": wind_direction,
            "wind_intensity": wind_intensity,
            "turbulence": turbulence,
            "disintegration_spread": disintegration_spread,
            "fade_duration": fade_duration,
        }

        resolved_preset: dict[str, float] = {}
        for key, raw_val in preset_inputs.items():
            if raw_val is _UNSET:
                resolved_preset[key] = preset[key]
            else:
                resolved_preset[key] = _validate_float_control(key, raw_val)
                overrides.add(key)

        object.__setattr__(self, "style", validated_style)
        object.__setattr__(
            self, "effect_duration", _validate_float_control("effect_duration", effect_duration)
        )
        object.__setattr__(
            self, "particle_density", _validate_float_control("particle_density", particle_density)
        )
        object.__setattr__(
            self, "particle_size", _validate_float_control("particle_size", particle_size)
        )
        object.__setattr__(self, "wind_direction", resolved_preset["wind_direction"])
        object.__setattr__(self, "wind_intensity", resolved_preset["wind_intensity"])
        object.__setattr__(self, "turbulence", resolved_preset["turbulence"])
        object.__setattr__(self, "disintegration_spread", resolved_preset["disintegration_spread"])
        object.__setattr__(self, "fade_duration", resolved_preset["fade_duration"])
        object.__setattr__(
            self, "snap_sensitivity", _validate_float_control("snap_sensitivity", snap_sensitivity)
        )
        object.__setattr__(self, "snap_enabled", _validate_switch("snap_enabled", snap_enabled))
        object.__setattr__(
            self, "gesture_enabled", _validate_switch("gesture_enabled", gesture_enabled)
        )
        object.__setattr__(self, "overridden_fields", overrides)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "style":
            new_style = _validate_style(value)
            preset = STYLE_PRESETS[new_style]
            object.__setattr__(self, "style", new_style)
            for key, preset_val in preset.items():
                if key not in self.overridden_fields:
                    object.__setattr__(self, key, preset_val)
            return

        if name in CONTROL_BOUNDS:
            validated = _validate_float_control(name, value)
            object.__setattr__(self, name, validated)
            if name in PRESET_FIELDS:
                self.overridden_fields.add(name)
            return

        if name in SWITCH_FIELDS:
            object.__setattr__(self, name, _validate_switch(name, value))
            return

        if name == "overridden_fields":
            validated_set = set()
            for item in value:
                if item not in PRESET_FIELDS:
                    raise ValueError(f"Unknown preset override field {item!r}")
                validated_set.add(item)
            object.__setattr__(self, "overridden_fields", validated_set)
            return

        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def _compute_updated_state(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        allowed = {"style", *ALL_CONTROL_FIELDS}
        unknown = set(updates.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown EffectConfig field(s): {sorted(unknown)}")

        next_style = _validate_style(updates["style"]) if "style" in updates else self.style
        style_changed = next_style != self.style
        preset = STYLE_PRESETS[next_style]

        next_overrides = set(self.overridden_fields)
        next_values: dict[str, Any] = {
            "style": next_style,
            "effect_duration": self.effect_duration,
            "particle_density": self.particle_density,
            "particle_size": self.particle_size,
            "wind_direction": self.wind_direction,
            "wind_intensity": self.wind_intensity,
            "turbulence": self.turbulence,
            "disintegration_spread": self.disintegration_spread,
            "fade_duration": self.fade_duration,
            "snap_sensitivity": self.snap_sensitivity,
            "snap_enabled": self.snap_enabled,
            "gesture_enabled": self.gesture_enabled,
        }

        if style_changed:
            for key in PRESET_FIELDS:
                if key not in next_overrides and key not in updates:
                    next_values[key] = preset[key]

        for key, raw_val in updates.items():
            if key == "style":
                continue
            if key in SWITCH_FIELDS:
                next_values[key] = _validate_switch(key, raw_val)
            else:
                next_values[key] = _validate_float_control(key, raw_val)
                if key in PRESET_FIELDS:
                    next_overrides.add(key)

        next_values["overridden_fields"] = next_overrides
        return next_values

    @classmethod
    def _from_validated_state(cls, state: Mapping[str, Any]) -> EffectConfig:
        instance = cls.__new__(cls)
        for key, val in state.items():
            object.__setattr__(instance, key, val)
        return instance

    def with_updates(self, **kwargs: Any) -> EffectConfig:
        """Return a validated copy of this config with ``kwargs`` applied."""
        next_state = self._compute_updated_state(kwargs)
        return self._from_validated_state(next_state)

    def update(self, **kwargs: Any) -> EffectConfig:
        """Atomically validate and apply ``kwargs`` to this config in place."""
        next_state = self._compute_updated_state(kwargs)
        for key, val in next_state.items():
            object.__setattr__(self, key, val)
        return self

    def reset_style_overrides(self) -> EffectConfig:
        """Clear preset overrides and return a config with active style defaults restored."""
        return EffectConfig(
            style=self.style,
            effect_duration=self.effect_duration,
            particle_density=self.particle_density,
            particle_size=self.particle_size,
            snap_sensitivity=self.snap_sensitivity,
            snap_enabled=self.snap_enabled,
            gesture_enabled=self.gesture_enabled,
        )

    def to_dict(self, include_overrides: bool = False) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "style": self.style.value,
            "effect_duration": self.effect_duration,
            "particle_density": self.particle_density,
            "particle_size": self.particle_size,
            "wind_direction": self.wind_direction,
            "wind_intensity": self.wind_intensity,
            "turbulence": self.turbulence,
            "disintegration_spread": self.disintegration_spread,
            "fade_duration": self.fade_duration,
            "snap_sensitivity": self.snap_sensitivity,
            "snap_enabled": self.snap_enabled,
            "gesture_enabled": self.gesture_enabled,
        }
        if include_overrides:
            data["overridden_fields"] = sorted(self.overridden_fields)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EffectConfig:
        """Deserialize and validate configuration from a mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(f"EffectConfig.from_dict expects a mapping, got {type(data).__name__}")
        allowed = {"style", *ALL_CONTROL_FIELDS, "overridden_fields"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown EffectConfig keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = dict(data)

        style = _validate_style(kwargs.get("style", DisintegrationStyle.SLOW_CINEMATIC_DRIFT))
        preset = STYLE_PRESETS[style]

        if "overridden_fields" in kwargs and kwargs["overridden_fields"] is not None:
            explicit_overrides: set[str] = set()
            for item in kwargs["overridden_fields"]:
                if item not in PRESET_FIELDS:
                    raise ValueError(
                        f"Unknown preset override field {item!r}; allowed: {sorted(PRESET_FIELDS)}"
                    )
                explicit_overrides.add(item)
        else:
            explicit_overrides = set()
            for key in PRESET_FIELDS:
                if key in kwargs:
                    val = _validate_float_control(key, kwargs[key])
                    if not math.isclose(val, preset[key], rel_tol=0.0, abs_tol=1e-9):
                        explicit_overrides.add(key)

        state: dict[str, Any] = {
            "style": style,
            "effect_duration": _validate_float_control(
                "effect_duration",
                kwargs.get("effect_duration", DEFAULT_NON_PRESET_CONTROLS["effect_duration"]),
            ),
            "particle_density": _validate_float_control(
                "particle_density",
                kwargs.get("particle_density", DEFAULT_NON_PRESET_CONTROLS["particle_density"]),
            ),
            "particle_size": _validate_float_control(
                "particle_size",
                kwargs.get("particle_size", DEFAULT_NON_PRESET_CONTROLS["particle_size"]),
            ),
            "snap_sensitivity": _validate_float_control(
                "snap_sensitivity",
                kwargs.get("snap_sensitivity", DEFAULT_NON_PRESET_CONTROLS["snap_sensitivity"]),
            ),
            **{
                name: _validate_switch(name, kwargs.get(name, DEFAULT_NON_PRESET_CONTROLS[name]))
                for name in SWITCH_FIELDS
            },
            "overridden_fields": explicit_overrides,
        }
        for key in PRESET_FIELDS:
            raw_val = kwargs[key] if key in kwargs else preset[key]
            state[key] = _validate_float_control(key, raw_val)

        return cls._from_validated_state(state)


__all__ = [
    "ALL_CONTROL_FIELDS",
    "CONTROL_BOUNDS",
    "DEFAULT_NON_PRESET_CONTROLS",
    "EffectConfig",
    "PRESET_FIELDS",
    "STYLE_PRESETS",
]

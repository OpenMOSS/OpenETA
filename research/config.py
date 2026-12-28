"""Versioned configuration schema and SHA-256 provenance for --mode research-v2."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

RESEARCH_CONFIG_SCHEMA = "research-v2-config-v1"
ROUTING_MODES = frozenset({"always_direct", "selective_fast_path", "always_upper"})
RESCUE_MODES = frozenset({"off", "detect_only", "hint_only", "hint_and_reset"})
EXPERIENCE_MODES = frozenset({"off", "text_only", "one_keyframe"})
EXPERIENCE_SPLIT_POLICIES = frozenset({"cross_task", "cross_family"})
UPPER_PROTOCOLS = frozenset({"xml", "json"})
EXECUTOR_PROTOCOLS = frozenset({"json", "xml_action"})
CONTEXT_LAYOUTS = frozenset({"legacy", "prefix_stable", "stage_compact"})
ALLOWED_FIELDS = frozenset(
    {
        "schema_version",
        "arm_name",
        "routing_mode",
        "upper_protocol",
        "executor_protocol",
        "context_layout",
        "stage_stride",
        "include_init_image",
        "clarify",
        "rewrite",
        "max_clarification_turns",
        "rescue_mode",
        "max_rescues",
        "stall_failures",
        "stall_plateau",
        "stall_tracking_mm",
        "stall_tracking_count",
        "stall_heartbeat_interval",
        "experience_mode",
        "experience_split_policy",
        "experience_library",
        "total_wall_seconds",
        "total_max_actions",
        "total_max_calls",
        "upper_wall_seconds",
        "max_upper_calls",
        "max_sessions",
        "post_placement_retract_diagnostic",
    }
)


@dataclass(frozen=True)
class ResearchConfig:
    schema_version: str = RESEARCH_CONFIG_SCHEMA
    arm_name: str = "research_v2"
    routing_mode: str = "selective_fast_path"
    upper_protocol: str = "xml"
    executor_protocol: str = "json"
    context_layout: str = "legacy"
    stage_stride: int = 6
    include_init_image: bool = False
    clarify: bool = True
    rewrite: bool = True
    max_clarification_turns: int = 2
    rescue_mode: str = "hint_and_reset"
    max_rescues: int = 2
    stall_failures: int = 3
    stall_plateau: int = 8
    stall_tracking_mm: int = 30
    stall_tracking_count: int = 3
    stall_heartbeat_interval: int = 0
    experience_mode: str = "off"
    experience_split_policy: str = "cross_family"
    experience_library: str | None = None
    total_wall_seconds: float = 2700.0
    total_max_actions: int = 120
    total_max_calls: int = 360
    upper_wall_seconds: float = 900.0
    max_upper_calls: int = 8
    max_sessions: int = 3
    config_sha256: str = ""
    post_placement_retract_diagnostic: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != RESEARCH_CONFIG_SCHEMA:
            raise ValueError(f"unsupported research config schema: {self.schema_version}")
        if self.routing_mode not in ROUTING_MODES:
            raise ValueError(f"unsupported routing_mode: {self.routing_mode}")
        if self.upper_protocol not in UPPER_PROTOCOLS:
            raise ValueError(f"unsupported upper_protocol: {self.upper_protocol}")
        if self.executor_protocol not in EXECUTOR_PROTOCOLS:
            raise ValueError(f"unsupported executor_protocol: {self.executor_protocol}")
        if self.context_layout not in CONTEXT_LAYOUTS:
            raise ValueError(f"unsupported context_layout: {self.context_layout}")
        if type(self.stage_stride) is not int or self.stage_stride < 1:
            raise ValueError("stage_stride must be a positive integer")
        if self.rescue_mode not in RESCUE_MODES:
            raise ValueError(f"unsupported rescue_mode: {self.rescue_mode}")
        if self.experience_mode not in EXPERIENCE_MODES:
            raise ValueError(f"unsupported experience_mode: {self.experience_mode}")
        if self.experience_split_policy not in EXPERIENCE_SPLIT_POLICIES:
            raise ValueError(f"unsupported experience_split_policy: {self.experience_split_policy}")
        if self.experience_mode != "off" and not self.experience_library:
            raise ValueError("experience_library is required when experience_mode != 'off'")
        if self.max_clarification_turns < 0 or self.max_clarification_turns > 4:
            raise ValueError("max_clarification_turns must be in [0, 4]")
        if self.max_rescues < 0 or self.max_rescues > 6:
            raise ValueError("max_rescues must be in [0, 6]")
        if self.max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if type(self.post_placement_retract_diagnostic) is not bool:
            raise ValueError("post_placement_retract_diagnostic must be a boolean")
        for field_name in (
            "stall_failures",
            "stall_plateau",
            "stall_tracking_mm",
            "stall_tracking_count",
            "total_max_actions",
            "total_max_calls",
            "max_upper_calls",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be >= 1")
        if type(self.stall_heartbeat_interval) is not int or self.stall_heartbeat_interval < 0:
            raise ValueError("stall_heartbeat_interval must be a non-negative integer")
        if self.total_wall_seconds <= 0 or self.upper_wall_seconds < 0:
            raise ValueError("invalid wall-clock budget")

    def to_record(self) -> dict:
        data = dataclasses.asdict(self)
        if not self.post_placement_retract_diagnostic:
            # Keep existing config records and their canonical digests stable.
            del data["post_placement_retract_diagnostic"]
        if not data["config_sha256"]:
            canonical = json.dumps(
                {k: v for k, v in data.items() if k != "config_sha256"},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
            data["config_sha256"] = hashlib.sha256(canonical).hexdigest()
        return data


def load_research_config(path: str | Path) -> ResearchConfig:
    config_path = Path(path).expanduser().resolve()
    raw = config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("research config must be a JSON object")
    unknown = set(payload) - ALLOWED_FIELDS
    if unknown:
        raise ValueError(f"unsupported research config fields: {sorted(unknown)}")
    if payload.get("experience_library"):
        exp_path = Path(payload["experience_library"]).expanduser()
        if not exp_path.is_absolute():
            exp_path = (config_path.parent / exp_path).resolve()
        payload = dict(payload, experience_library=str(exp_path))
    return ResearchConfig(**payload, config_sha256=digest)

"""Isolated dual-system v2 research harness, LIBERO-Pragmatics benchmark, and experience cards.

Strictly separated from the released v1 request_harness so existing CLI modes and
185 release regression tests remain 100% unchanged.
"""

from research.config import RESEARCH_CONFIG_SCHEMA, ResearchConfig, load_research_config
from research.controller import classify_route, parse_xml_tool_call, run_research_request
from research.experience import DistilledExperienceLibrary, extract_gripper_transitions
from research.pragmatics import PragmaticsManifest, SlotOracle, load_pragmatics_manifest
from research.xml_tools import (
    XmlProtocolFormatter,
    XmlQueryBackend,
    feedback_xml,
    parse_xml_action,
    write_xml_observation,
)

__all__ = [
    "DistilledExperienceLibrary",
    "PragmaticsManifest",
    "RESEARCH_CONFIG_SCHEMA",
    "ResearchConfig",
    "SlotOracle",
    "XmlProtocolFormatter",
    "XmlQueryBackend",
    "classify_route",
    "extract_gripper_transitions",
    "feedback_xml",
    "load_pragmatics_manifest",
    "load_research_config",
    "parse_xml_action",
    "parse_xml_tool_call",
    "run_research_request",
    "write_xml_observation",
]

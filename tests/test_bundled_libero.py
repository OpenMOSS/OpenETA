"""Compatibility checks for the pinned LIBERO runtime and native query contract."""

import copy
import hashlib
import importlib
import json
import subprocess
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from eta0.libero_bench.packs import PackError, load_pack
from eta0.libero_semantics import PACK_SHA256


def protocol_trace(namespace, root):
    """Replay the same synthetic native calls against reference and bundled code."""
    packs = importlib.import_module(namespace + ".packs")
    adapters = importlib.import_module(namespace + ".adapters.libero")
    tools = importlib.import_module(namespace + ".tools")
    pack = packs.load_pack("libero")
    task = next(row for row in pack.document["tasks"] if len(row["native_goals"]) == 2)
    goals = [row["predicate"] for row in task["native_goals"]]

    class Native:
        bddl_file_name = str(pack.source_path(root, task["binding"]["task_source"]))

        def __init__(self):
            self.parsed_problem = {"goal_state": copy.deepcopy(goals)}
            self.values = [np.bool_(True), np.bool_(False)]
            self.checks = 0

        def _eval_predicate(self, predicate):
            return self.values[self.parsed_problem["goal_state"].index(predicate)]

        def _check_success(self):
            self.checks += 1
            return all(self._eval_predicate(goal) for goal in self.parsed_problem["goal_state"])

        def step(self):
            return self._check_success()

        def reward(self):
            return self._check_success()

    native = Native()
    # Only source attestation is replaced for this explicit non-physics double.
    with (
        patch.object(packs.TaskPack, "verify_sources", lambda *args: None),
        patch.object(adapters, "require_method_source", lambda *args: None),
    ):
        provider = adapters.LiberoAdapter(pack, task["task_id"], native, root)
    provider.begin_episode("protocol-parity")
    tool = tools.CompletionTool(provider, profile="native_goal_conditions_v1")
    request = {"episode_id": "protocol-parity", "action_index": 0}
    trace = {"definition": tool.definition(), "pending": tool(request)}
    for index, (label, values) in enumerate(
        [
            ("partial", [True, False]),
            ("short_circuit", [False, True]),
            ("unknown_leaf", [True, None]),
            ("success", [True, True]),
        ],
        1,
    ):
        native.values = [np.bool_(value) if value is not None else None for value in values]
        with provider.observe_transition(index):
            native.step()
        request["action_index"] = index
        trace[label] = tool(request)
    checks = native.checks
    receipt = tool(request)
    trace["repeat"] = copy.deepcopy(receipt)
    receipt["feedback"]["conditions"][0]["description"] = "caller mutation"
    trace["after_caller_mutation"] = tool(request)
    trace["stale"] = tool({**request, "action_index": 1})
    trace["wrong_episode"] = tool({**request, "episode_id": "other"})
    trace["invalid_request"] = tool({**request, "action_index": True})
    trace["disabled"] = tools.CompletionTool(provider, enabled=False)(request)
    with pytest.raises(RuntimeError), provider.observe_transition(5):
        raise RuntimeError("native transition interrupted")
    trace["interrupted"] = tool({**request, "action_index": 5})
    trace["native_checks_before_queries"] = checks
    trace["native_checks_after_queries"] = native.checks
    return trace


def test_task_pack_and_schemas_match_upstream_bytes():
    root = files("eta0.libero_bench")
    manifest = json.loads(root.joinpath("UPSTREAM.json").read_text())
    for entry in manifest["files"]:
        if entry["path"].endswith(".json"):
            raw = root.joinpath(entry["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == entry["upstream_sha256"]
    pack = load_pack("libero")
    assert pack.sha256 == PACK_SHA256 == manifest["semantic_pack_sha256"]
    assert pack.version == "0.3.2" and len(pack.document["tasks"]) == 130


def test_native_protocol_matches_pinned_reference(tmp_path):
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/libero_wire_reference.json").read_text()
    )
    assert fixture["upstream_revision"] == "c39883cd94c3b413c19e048ab82317fc6e024fa1"
    expected = fixture["trace"]
    observed = protocol_trace("eta0.libero_bench", tmp_path)
    assert observed == expected
    assert observed["native_checks_before_queries"] == observed["native_checks_after_queries"] == 4
    assert [
        c["satisfied_in_last_evaluation"] for c in observed["partial"]["feedback"]["conditions"]
    ] == [True, False]
    assert [
        c["satisfied_in_last_evaluation"]
        for c in observed["short_circuit"]["feedback"]["conditions"]
    ] == [None, None]


def test_source_attestation_still_rejects_wrong_revision(tmp_path):
    pack = load_pack("libero")
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "wrong\n", "")):
        with pytest.raises(PackError, match="source_revision_mismatch"):
            pack.verify_sources(tmp_path, pack.document["tasks"][0]["task_id"])


def test_source_attestation_still_checks_file_bytes(tmp_path):
    pack = load_pack("libero")
    task = pack.document["tasks"][0]
    for ref in task["source_refs"]:
        path = pack.source_path(tmp_path, ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("different source bytes")
    revision = pack.document["upstream"]["revision"]
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, revision, "")):
        with pytest.raises(PackError, match="source_hash_mismatch"):
            pack.verify_sources(tmp_path, task["task_id"])


def test_runtime_source_method_guard_is_retained(tmp_path):
    from eta0.libero_bench.adapters.libero import require_method_source

    with pytest.raises(PackError, match="runtime_source_mismatch"):
        require_method_source(test_runtime_source_method_guard_is_retained, tmp_path / "other.py")


def test_frozen_runner_import_alias_can_load_bundled_resources(tmp_path):
    import sys

    package = Path(importlib.import_module("eta0.libero_bench").__file__).parent
    (tmp_path / "openeta_bench").symlink_to(package, target_is_directory=True)
    command = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from openeta_bench.packs import load_pack; "
        f"assert load_pack('libero').sha256 == {PACK_SHA256!r}"
    )
    subprocess.run([sys.executable, "-I", "-c", command, str(tmp_path)], check=True)

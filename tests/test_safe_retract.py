"""Opt-in post-release retract diagnostic and research config compatibility tests."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_physical_release_audit import _make_fake_adapter

from eta0.physical_release_audit import (
    AUDIT_SCHEMA,
    CONTACT_FAILURE,
    run_mujoco_release_audit,
    run_physical_release_audit,
    run_post_release_retract_diagnostic,
)
from research.config import ResearchConfig, load_research_config


def _retractable_adapter(
    monkeypatch,
    *,
    frame="site",
    predicate_drops=False,
    grazing=True,
    moving_before=False,
    moving_after=False,
    max_joint_travel=1.0,
    lift_scale=0.4,
):
    adapter, sim = _make_fake_adapter()
    sim.model.jnt_limited = np.ones(sim.model.njnt, dtype=bool)
    sim.model.jnt_range = np.array([[-3.0, 3.0]] * sim.model.njnt)
    q_start = sim.data.qpos[:7].copy()
    sim.model.jnt_range[0, 1] = q_start[0] + max_joint_travel
    adapter.env.robots[0].eef_site_id = 0
    sim.data.site_xpos = np.zeros((1, 3))
    sim.data.xpos = np.zeros((sim.model.nbody, 3))
    sim.joint_targets = []
    sim.gripper_commands = []
    sim.jacobian_calls = 0
    fake_step = sim.step

    def position(q):
        dq = q - q_start
        return np.array([dq[1] + dq[2], dq[3], 0.5 + lift_scale * dq[0]])

    def separation():
        return sim.data.site_xpos[0, 2] - 0.5

    def forward():
        wrist = position(sim.data.qpos[:7])
        sim.data.site_xpos[0] = wrist
        sim.data.xpos[3] = wrist
        in_contact = grazing and sim.steps > 0 and separation() < 0.012
        sim.data.contact = [SimpleNamespace(geom1=1, geom2=2)] if in_contact else []
        sim.data.ncon = len(sim.data.contact)
        moving = moving_after if separation() >= 0.012 else moving_before
        sim.data.qvel[12] = 0.08 if moving else 0.0

    def step():
        q = sim.data.qpos[:7]
        qvel = sim.data.qvel[:7]
        torque = sim.data.ctrl[:7] - sim.data.qfrc_bias[:7]
        sim.joint_targets.append(q + (torque + 30.0 * qvel) / 300.0)
        sim.gripper_commands.append(sim.data.ctrl[7:9].copy())
        qvel += torque * 0.002
        q += qvel * 0.002
        fake_step()

    def jacobian(model, data, translational, rotational, frame_id):
        assert model is sim.model and data is sim.data
        assert frame_id == (0 if frame == "site" else 3)
        sim.jacobian_calls += 1
        epsilon = 1e-6
        for i, dq in enumerate(epsilon * np.eye(7)):
            q = data.qpos[:7]
            translational[:, i] = (position(q + dq) - position(q - dq)) / (2 * epsilon)
        rotational[0, 4] = 1.0

    api_name = "mj_jacSite" if frame == "site" else "mj_jacBody"
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(**{api_name: jacobian}))
    sim.forward = forward
    sim.step = step
    adapter.env.check_success = lambda: not (predicate_drops and separation() >= 0.012)
    return adapter, sim


def test_default_audit_preserves_v1_schema_and_state(monkeypatch):
    old_adapter, old_sim = _retractable_adapter(monkeypatch)
    legacy = run_mujoco_release_audit(old_adapter)
    adapter, sim = _retractable_adapter(monkeypatch)
    explicit_off = run_physical_release_audit(
        adapter, enable_retract_diagnostic=False, retract_z_m=0.03
    )
    expected = {
        "schema_version": AUDIT_SCHEMA,
        "status": "audited",
        "strict_release_pass": False,
        "hold_seconds": 1.5,
        "substeps": 750,
        "timestep_s": 0.002,
        "kp": 300.0,
        "kd": 30.0,
        "open_target_m": 0.04,
        "predicate_before": True,
        "predicate_after": True,
        "openness_before": 0.25,
        "openness_after": 1.0,
        "gripper_width_before_mm": 20.0,
        "gripper_width_after_mm": 80.0,
        "contact_before": 0,
        "contact_after": 1,
        "contact_pairs_after": [
            {
                "robot_geom": "gripper0_left_finger",
                "robot_body": "gripper0_eef",
                "target_geom": "bowl_1_geom",
                "target_body": "bowl_1_main",
            }
        ],
        "max_lin_vel_mps": 0.0,
        "max_ang_vel_radps": 0.0,
        "fastest_target_body": None,
        "failure_reasons": [CONTACT_FAILURE],
    }
    assert legacy == explicit_off == expected
    assert sim.steps == old_sim.steps == 750
    assert sim.jacobian_calls == 0
    np.testing.assert_array_equal(sim.data.qpos, old_sim.data.qpos)
    np.testing.assert_array_equal(sim.data.ctrl, old_sim.data.ctrl)


@pytest.mark.parametrize("frame", ["site", "body"])
def test_pure_grazing_recovery_preserves_standard_result(monkeypatch, frame):
    adapter, sim = _retractable_adapter(monkeypatch, frame=frame)
    audit = run_physical_release_audit(adapter)
    original = deepcopy(audit)
    diagnostic = run_post_release_retract_diagnostic(adapter, audit)
    assert audit == original
    assert audit["strict_release_pass"] is False
    assert diagnostic == {
        "status": "audited",
        "retract_z_m": 0.03,
        "achieved_retract_z_m": pytest.approx(0.03, abs=0.0001),
        "retract_achieved": True,
        "predicate_maintained_during_retract": True,
        "disturbed_during_retract": False,
        "retract_substeps": 250,
        "settle_substeps": 250,
        "openness_after_retract": 1.0,
        "contact_before_retract": 1,
        "contact_after_retract": 0,
        "max_lin_vel_after_retract": 0.0,
        "max_ang_vel_after_retract": 0.0,
        "predicate_after_retract": True,
        "retract_release_pass": True,
        "recovered_from_grazing": True,
    }
    assert sim.steps == 1250 and sim.jacobian_calls == 250
    np.testing.assert_array_equal(sim.gripper_commands, np.tile([0.04, -0.04], (1250, 1)))


@pytest.mark.parametrize(
    "scenario, passed, predicate, angular_velocity",
    [
        ({"predicate_drops": True}, False, False, 0.0),
        ({"moving_after": True}, False, True, 0.08),
        ({"moving_before": True}, True, True, 0.0),
    ],
)
def test_retract_does_not_count_instability_as_grazing_recovery(
    monkeypatch, scenario, passed, predicate, angular_velocity
):
    adapter, _ = _retractable_adapter(monkeypatch, **scenario)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    assert audit["predicate_after"] is True and audit["contact_after"] == 1
    diagnostic = audit["retract_diagnostic"]
    assert diagnostic["contact_after_retract"] == 0
    assert diagnostic["predicate_after_retract"] is predicate
    assert diagnostic["max_ang_vel_after_retract"] == angular_velocity
    assert diagnostic["retract_release_pass"] is passed
    assert diagnostic["recovered_from_grazing"] is False


def test_passing_audit_never_runs_the_retract(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch, grazing=False)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is True
    assert audit["retract_diagnostic"] == {"status": "skipped_already_passed"}
    assert sim.steps == 750 and sim.jacobian_calls == 0


def test_predicate_drop_at_standard_endpoint_never_runs_the_retract():
    adapter, sim = _make_fake_adapter(contacts_after=[(1, 2)], predicate_after=False)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    assert audit["retract_diagnostic"] == {"status": "skipped_ineligible_failure"}
    assert sim.steps == 750


@pytest.mark.parametrize("mujoco_module", [None, SimpleNamespace()])
def test_retract_skips_cleanly_when_jacobian_is_unavailable(monkeypatch, mujoco_module):
    monkeypatch.setitem(sys.modules, "mujoco", mujoco_module)
    adapter, sim = _make_fake_adapter(contacts_after=[(1, 2)])
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    diagnostic = audit["retract_diagnostic"]
    assert diagnostic["status"] == "skipped_no_jacobian"
    assert diagnostic["retract_substeps"] == diagnostic["settle_substeps"] == 0
    assert diagnostic["retract_release_pass"] is None
    assert sim.steps == 750


def test_jacobian_error_leaves_standard_audit_intact(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch)

    def bad_jacobian(model, data, jacp, jacr, frame_id):
        jacp[2, 0] = np.nan

    monkeypatch.setattr(sys.modules["mujoco"], "mj_jacSite", bad_jacobian)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["status"] == "audited" and audit["strict_release_pass"] is False
    assert audit["retract_diagnostic"]["status"] == "error"
    assert audit["retract_diagnostic"]["retract_substeps"] == 0
    assert sim.steps == 750


def test_retract_diagnostic_rejects_negative_gain_without_advancing_physics(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch)
    audit = run_physical_release_audit(adapter)
    assert audit["failure_reasons"] == [CONTACT_FAILURE]

    diagnostic = run_post_release_retract_diagnostic(adapter, audit, kd=-30.0)

    assert diagnostic["status"] == "error"
    assert diagnostic["error_type"] == "ValueError"
    assert "non-negative" in diagnostic["error"]
    assert diagnostic["retract_substeps"] == 0
    assert sim.steps == 750
    assert sim.jacobian_calls == 0


def test_retract_ramp_has_smooth_endpoints_and_constant_settle_target(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch)
    initial = sim.data.qpos[:7].copy()
    run_physical_release_audit(adapter, enable_retract_diagnostic=True, retract_z_m=0.02)
    targets = np.array(sim.joint_targets[750:])
    ramp = np.vstack((initial, targets[:250]))
    deltas = np.diff(ramp, axis=0)
    assert np.all(deltas[:, 0] > 0)
    assert np.abs(deltas).max() <= 0.002
    assert deltas[[0, -1], 0].max() < 0.001 * deltas[:, 0].max()
    assert ramp[-1, 0] - initial[0] == pytest.approx(0.02 / 0.4, abs=0.0001)
    np.testing.assert_allclose(targets[250:], np.tile(ramp[-1], (250, 1)), atol=1e-12)
    np.testing.assert_allclose(ramp[:, 1:], np.tile(initial[1:], (251, 1)))


def test_retract_clamps_joint_limit_and_maximum_increment(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch, max_joint_travel=0.2, lift_scale=0.04)
    initial = sim.data.qpos[:7].copy()
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    targets = np.vstack((initial, sim.joint_targets[750:]))
    max_delta = np.abs(np.diff(targets, axis=0)).max()
    assert max_delta == pytest.approx(0.002)
    assert targets[:, 0].max() <= sim.model.jnt_range[0, 1] + 1e-12
    assert targets[-1, 0] == pytest.approx(sim.model.jnt_range[0, 1])
    assert audit["retract_diagnostic"]["contact_after_retract"] == 1
    assert audit["retract_diagnostic"]["recovered_from_grazing"] is False


def test_research_config_loads_legacy_json_and_requires_boolean_opt_in(tmp_path):
    path = tmp_path / "research.json"
    legacy = b'{"arm_name":"archived","routing_mode":"always_direct","rescue_mode":"off"}'
    path.write_bytes(legacy)
    config = load_research_config(path)
    assert config.post_placement_retract_diagnostic is False
    assert config.to_record()["config_sha256"] == hashlib.sha256(legacy).hexdigest()
    assert "post_placement_retract_diagnostic" not in ResearchConfig().to_record()
    path.write_text('{"post_placement_retract_diagnostic":true}')
    assert load_research_config(path).to_record()["post_placement_retract_diagnostic"] is True
    path.write_text('{"post_placement_retract_diagnostic":"false"}')
    with pytest.raises(ValueError, match="must be a boolean"):
        load_research_config(path)


@pytest.mark.parametrize("enabled", [False, True])
def test_research_cli_writes_retract_only_with_config_opt_in(tmp_path, monkeypatch, enabled):
    from eta0 import run as eta0_run
    from examples.dry_run import FakeRobot, fake_policy

    adapter, sim = _retractable_adapter(monkeypatch)

    class Robot(FakeRobot):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.instruction = "Place the bowl"
            self.meta = {}
            self.env, self.p = adapter.env, adapter.p

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "eta0.rollout_libero_minimal",
        SimpleNamespace(ACTION_PROMPT="Use fake_step.", LiberoAdapter=Robot),
    )
    monkeypatch.setattr(eta0_run.ChatEndpoint, "count", lambda *a: 100)
    monkeypatch.setattr(
        eta0_run.ChatEndpoint, "post", lambda self, url, payload: fake_policy(payload["messages"])
    )
    monkeypatch.delenv("ETA0_LIBERO_ROOT", raising=False)
    client = tmp_path / "client.json"
    client.write_text('{"base_url":"unused","model":"27b","api_key":""}')
    config_path = tmp_path / "research.json"
    config = {"routing_mode": "always_direct", "rescue_mode": "off"}
    if enabled:
        config["post_placement_retract_diagnostic"] = True
    config_path.write_text(json.dumps(config))
    output = tmp_path / "episode"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eta0-run",
            "--mode",
            "research-v2",
            "--research-config",
            str(config_path),
            "--task",
            "0",
            "--initial-index",
            "0",
            "--executor-client",
            str(client),
            "--output",
            str(output),
            "--instruction-mode",
            "original",
            "--no-completion-query",
        ],
    )

    eta0_run.main()
    result = json.loads((output / "rollout/RESULT.json").read_text())
    assert result["success"] is True and result["actions"] == 1
    audit = result["release_audit"]
    assert audit["strict_release_pass"] is False
    assert ("retract_diagnostic" in audit) is enabled
    if enabled:
        assert audit["retract_diagnostic"]["recovered_from_grazing"] is True
    assert sim.steps == (1250 if enabled else 750)


def test_zero_achieved_lift_never_counts_as_grazing_recovery(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch, lift_scale=0.0)
    orig_forward = sim.forward

    def passive_clear():
        orig_forward()
        # Contact clears passively during settle even though wrist never lifted.
        if sim.steps > 900:
            sim.data.contact = []
            sim.data.ncon = 0

    sim.forward = passive_clear
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    diag = audit["retract_diagnostic"]
    assert diag["status"] == "audited"
    assert diag["achieved_retract_z_m"] == 0.0
    assert diag["contact_after_retract"] == 0
    assert diag["retract_achieved"] is False
    assert diag["retract_release_pass"] is False
    assert diag["recovered_from_grazing"] is False
    json.dumps(audit, allow_nan=False)


def test_non_finite_state_and_bias_rejected_before_stepping(monkeypatch):
    # 1. NaN target qpos before retract must error with 0 retract substeps.
    adapter1, sim1 = _retractable_adapter(monkeypatch)
    audit1 = run_physical_release_audit(adapter1)
    sim1.data.qpos[9] = np.nan
    diag1 = run_post_release_retract_diagnostic(adapter1, audit1)
    assert diag1["status"] == "error"
    assert diag1["retract_substeps"] == 0
    assert diag1["recovered_from_grazing"] is False
    assert sim1.steps == 750

    # 2. NaN arm bias before retract must error before calling step().
    adapter2, sim2 = _retractable_adapter(monkeypatch)
    audit2 = run_physical_release_audit(adapter2)
    sim2.data.qfrc_bias[0] = np.nan
    diag2 = run_post_release_retract_diagnostic(adapter2, audit2)
    assert diag2["status"] == "error"
    assert diag2["retract_substeps"] == 0
    assert sim2.steps == 750


def test_transient_predicate_drop_and_velocity_spike_reject_grazing_recovery(monkeypatch):
    # 1. Transient predicate drop during retract that recovers by endpoint.
    adapter1, sim1 = _retractable_adapter(monkeypatch)
    adapter1.env.check_success = lambda: not (850 <= sim1.steps <= 860)
    audit1 = run_physical_release_audit(adapter1, enable_retract_diagnostic=True)
    diag1 = audit1["retract_diagnostic"]
    assert diag1["predicate_after_retract"] is True
    assert diag1["predicate_maintained_during_retract"] is False
    assert diag1["retract_release_pass"] is False
    assert diag1["recovered_from_grazing"] is False

    # 2. Transient angular velocity spike during retract that settles by endpoint.
    adapter2, sim2 = _retractable_adapter(monkeypatch)
    orig_forward = sim2.forward

    def transient_spike():
        orig_forward()
        if 850 <= sim2.steps <= 860:
            sim2.data.qvel[12] = 1.0

    sim2.forward = transient_spike
    audit2 = run_physical_release_audit(adapter2, enable_retract_diagnostic=True)
    diag2 = audit2["retract_diagnostic"]
    assert diag2["max_ang_vel_after_retract"] == 0.0
    assert diag2["disturbed_during_retract"] is True
    assert diag2["recovered_from_grazing"] is False


def test_numpy_scalar_thresholds_and_velocity_overflow_are_strict_json_safe(monkeypatch):
    # 1. numpy.float64 threshold must still emit Python bool (not numpy.bool_).
    adapter1, _ = _retractable_adapter(monkeypatch, moving_after=True)
    audit1 = run_physical_release_audit(
        adapter1,
        enable_retract_diagnostic=True,
        max_ang_vel_radps=np.float64(0.05),
    )
    diag1 = audit1["retract_diagnostic"]
    assert type(diag1["retract_release_pass"]) is bool
    assert type(diag1["recovered_from_grazing"]) is bool
    json.dumps(audit1, allow_nan=False)

    # 2. Extreme finite velocity causing norm overflow at standard audit endpoint stays JSON-safe.
    adapter2, sim2 = _retractable_adapter(monkeypatch)
    orig_forward = sim2.forward

    def huge_vel():
        orig_forward()
        if sim2.steps >= 750:
            sim2.data.qvel[12] = 1e300

    sim2.forward = huge_vel
    audit2 = run_physical_release_audit(adapter2, enable_retract_diagnostic=True)
    assert audit2["status"] == "audited"
    assert audit2["max_ang_vel_radps"] is None
    assert "target_angular_velocity_exceeded" in audit2["failure_reasons"]
    assert audit2["retract_diagnostic"]["status"] == "error"
    assert audit2["retract_diagnostic"]["retract_substeps"] == 0
    json.dumps(audit2, allow_nan=False)


def test_non_finite_controls_blocked_before_stepping_and_settle_refreshes_forward(monkeypatch):
    # 1. kp=np.nan must error BEFORE advancing a single retract substep.
    adapter1, sim1 = _retractable_adapter(monkeypatch)
    audit1 = run_physical_release_audit(adapter1)
    diag1 = run_post_release_retract_diagnostic(adapter1, audit1, kp=np.nan)
    assert diag1["status"] == "error"
    assert diag1["retract_substeps"] == 0
    assert sim1.steps == 750

    # 2. Infinite gripper control injected during settle must trigger error.
    adapter2, sim2 = _retractable_adapter(monkeypatch)
    orig_step = sim2.step

    def inject_inf_gripper():
        orig_step()
        if sim2.steps == 1050:
            sim2.data.ctrl[7] = np.inf

    sim2.step = inject_inf_gripper
    audit2 = run_physical_release_audit(adapter2, enable_retract_diagnostic=True)
    assert audit2["retract_diagnostic"]["status"] == "error"
    assert audit2["retract_diagnostic"]["recovered_from_grazing"] is False

    # 3. Settle loop calls forward() before check_success(), catching stale-kinematics drops.
    adapter3, sim3 = _retractable_adapter(monkeypatch)
    forward_steps: list[int] = []
    orig_fwd3 = sim3.forward

    def track_fwd():
        forward_steps.append(sim3.steps)
        orig_fwd3()

    sim3.forward = track_fwd
    audit3 = run_physical_release_audit(adapter3, enable_retract_diagnostic=True)
    assert audit3["retract_diagnostic"]["recovered_from_grazing"] is True
    # Forward must have been called during the settle phase (steps 1001..1250).
    assert any(1001 <= s <= 1250 for s in forward_steps)


def test_nan_target_velocity_and_non_finite_standard_params_rejected(monkeypatch):
    # 1. NaN target linear & angular velocity must fail standard audit cleanly (not become 0.0).
    adapter1, sim1 = _retractable_adapter(monkeypatch, grazing=False)
    orig_fwd1 = sim1.forward

    def inject_nan_vel():
        orig_fwd1()
        if sim1.steps >= 750:
            sim1.data.qvel[9] = np.nan
            sim1.data.qvel[12] = np.nan

    sim1.forward = inject_nan_vel
    audit1 = run_physical_release_audit(adapter1, enable_retract_diagnostic=True)
    assert audit1["status"] == "audited"
    assert audit1["strict_release_pass"] is False
    assert audit1["max_lin_vel_mps"] is None
    assert audit1["max_ang_vel_radps"] is None
    assert "target_linear_velocity_exceeded" in audit1["failure_reasons"]
    assert "target_angular_velocity_exceeded" in audit1["failure_reasons"]
    json.dumps(audit1, allow_nan=False)

    # 2. Non-finite kp on standard audit must error before stepping and stay JSON-safe.
    adapter2, sim2 = _retractable_adapter(monkeypatch)
    audit2 = run_physical_release_audit(adapter2, kp=np.nan, enable_retract_diagnostic=True)
    assert audit2["status"] == "error"
    assert audit2["strict_release_pass"] is None
    assert sim2.steps == 0
    json.dumps(audit2, allow_nan=False)

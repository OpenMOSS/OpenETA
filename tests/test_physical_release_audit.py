"""Unit tests for 1.5s MuJoCo physical release audit and pilot reporting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eta0.physical_release_audit import AUDIT_SCHEMA, run_mujoco_release_audit
from research.run_pilot import render_markdown, summarize_pilot

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = REPO_ROOT / "research/manifests/pilot_libero20_v1.json"
ARM0_CFG = REPO_ROOT / "research/configs/arm0_base_1204_xml.json"


class _FakeModel:
    def __init__(self, *, dt: float = 0.002):
        self.opt = SimpleNamespace(timestep=dt)
        # Bodies: 0=world, 1=table, 2=robot0_base, 3=gripper0_eef, 4=bowl_1_main
        self._body_names = ["world", "table", "robot0_base", "gripper0_eef", "bowl_1_main"]
        self.nbody = len(self._body_names)
        self.body_parentid = np.array([0, 0, 0, 2, 0], dtype=int)

        # Geoms: 0=table_top, 1=gripper0_left_finger, 2=bowl_1_geom
        self._geom_names = ["table_top", "gripper0_left_finger", "bowl_1_geom"]
        self.geom_bodyid = np.array([1, 3, 4], dtype=int)

        # Joints: 0..6 arm hinge, 7..8 finger slide, 9 bowl free joint (6 dof)
        self._joint_names = (
            [f"robot0_joint{i}" for i in range(1, 8)]
            + ["gripper0_finger_joint1", "gripper0_finger_joint2"]
            + ["bowl_1_joint0"]
        )
        self.njnt = len(self._joint_names)
        self.jnt_bodyid = np.array([2] * 7 + [3, 3, 4], dtype=int)
        self.jnt_type = np.array([3] * 7 + [2, 2, 0], dtype=int)
        self.jnt_qposadr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int)
        self.jnt_dofadr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int)

        # Actuators: 0..6 arm torque motors, 7..8 finger position servos
        self._act_names = [f"robot0_torq_j{i}" for i in range(1, 8)] + [
            "gripper0_finger_joint1",
            "gripper0_finger_joint2",
        ]
        self.actuator_ctrlrange = np.array(
            [[-87.0, 87.0]] * 7 + [[0.0, 0.04], [-0.04, 0.0]], dtype=float
        )
        self.actuator_ctrllimited = np.ones(9, dtype=int)

    def body_id2name(self, idx: int) -> str:
        return self._body_names[idx]

    def geom_id2name(self, idx: int) -> str:
        return self._geom_names[idx]

    def joint_id2name(self, idx: int) -> str:
        return self._joint_names[idx]

    def actuator_name2id(self, name: str) -> int:
        return self._act_names.index(name)


class _FakeSim:
    def __init__(
        self,
        *,
        dt: float = 0.002,
        jam_gripper_m: float | None = None,
        contacts_after: list[tuple[int, int]] | None = None,
        obj_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        obj_ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        self.model = _FakeModel(dt=dt)
        self.data = SimpleNamespace(
            qpos=np.array(
                [0.1, -0.2, 0.0, -1.5, 0.0, 1.2, 0.5, 0.01, -0.01, 0, 0, 0, 1, 0, 0, 0],
                dtype=float,
            ),
            qvel=np.zeros(15, dtype=float),
            qfrc_bias=np.array([1.0, -2.0, 0.5, 3.0, 0.0, -1.0, 0.2] + [0.0] * 8, dtype=float),
            ctrl=np.zeros(9, dtype=float),
            ncon=0,
            contact=[],
        )
        self.jam_gripper_m = jam_gripper_m
        self.contacts_after = contacts_after or []
        self.obj_lin_vel = obj_lin_vel
        self.obj_ang_vel = obj_ang_vel
        self.steps = 0
        self.recorded_first_arm_ctrl: np.ndarray | None = None

    def forward(self) -> None:
        if self.steps > 0:
            self.data.contact = [
                SimpleNamespace(geom1=g1, geom2=g2) for g1, g2 in self.contacts_after
            ]
            self.data.ncon = len(self.data.contact)
            self.data.qvel[9:12] = np.asarray(self.obj_lin_vel, dtype=float)
            self.data.qvel[12:15] = np.asarray(self.obj_ang_vel, dtype=float)

    def step(self) -> None:
        if self.recorded_first_arm_ctrl is None:
            self.recorded_first_arm_ctrl = self.data.ctrl[:7].copy()
        self.steps += 1
        # Simulate gripper servo opening toward ctrl[7:9] unless jammed.
        if self.jam_gripper_m is not None:
            half = self.jam_gripper_m / 2.0
            self.data.qpos[7] = half
            self.data.qpos[8] = -half
        else:
            self.data.qpos[7] += 0.05 * (self.data.ctrl[7] - self.data.qpos[7])
            self.data.qpos[8] += 0.05 * (self.data.ctrl[8] - self.data.qpos[8])


def _make_fake_adapter(
    *,
    jam_gripper_m: float | None = None,
    contacts_after: list[tuple[int, int]] | None = None,
    obj_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    obj_ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    predicate_after: bool = True,
):
    sim = _FakeSim(
        jam_gripper_m=jam_gripper_m,
        contacts_after=contacts_after,
        obj_lin_vel=obj_lin_vel,
        obj_ang_vel=obj_ang_vel,
    )
    robot = SimpleNamespace(
        _ref_joint_pos_indexes=list(range(7)),
        _ref_joint_vel_indexes=list(range(7)),
        _ref_joint_actuator_indexes=list(range(7)),
        gripper=SimpleNamespace(actuators=["gripper0_finger_joint1", "gripper0_finger_joint2"]),
    )
    env = SimpleNamespace(
        sim=sim,
        robots=[robot],
        check_success=lambda: True if sim.steps == 0 else predicate_after,
    )
    provider = SimpleNamespace(
        gripper_open_width_m=lambda: abs(float(sim.data.qpos[7])) + abs(float(sim.data.qpos[8]))
    )
    return SimpleNamespace(env=env, p=provider), sim


def test_release_audit_skips_cleanly_without_mujoco_sim():
    res = run_mujoco_release_audit(SimpleNamespace(success=lambda: True))
    assert res["schema_version"] == AUDIT_SCHEMA
    assert res["status"] == "skipped"
    assert res["strict_release_pass"] is None


def test_release_audit_strict_pass_and_pd_gravity_compensation():
    # Include a robot-table contact (geom 1 vs geom 0): must NOT count as target contact.
    adapter, sim = _make_fake_adapter(contacts_after=[(1, 0)])
    # Wrap inside an outer adapter (simulating SemanticEpisode).
    wrapped = SimpleNamespace(adapter=adapter)
    audit = run_mujoco_release_audit(wrapped)

    assert audit["status"] == "audited"
    assert audit["strict_release_pass"] is True
    assert audit["substeps"] == 750
    assert audit["hold_seconds"] == 1.5
    assert audit["openness_after"] >= 0.99
    assert audit["contact_after"] == 0
    assert audit["predicate_before"] is True
    assert audit["predicate_after"] is True
    assert audit["failure_reasons"] == []
    # At step 0, q == q_term and qd == 0 -> arm torque equals gravity compensation qfrc_bias.
    assert np.allclose(sim.recorded_first_arm_ctrl, sim.data.qfrc_bias[:7])


def test_release_audit_rejects_negative_damping_before_stepping():
    adapter, sim = _make_fake_adapter()
    sim.data.qvel[0] = 0.1

    result = run_mujoco_release_audit(adapter, kd=-30.0)

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "non-negative gains" in result["error"]
    assert sim.steps == 0
    assert sim.recorded_first_arm_ctrl is None


def test_release_audit_detects_all_four_failure_modes():
    # 1. Jammed gripper + persistent robot-target contact (geom 1 vs geom 2).
    a1, _ = _make_fake_adapter(jam_gripper_m=0.03, contacts_after=[(1, 2)])
    r1 = run_mujoco_release_audit(a1)
    assert r1["strict_release_pass"] is False
    assert "gripper_not_fully_open" in r1["failure_reasons"]
    assert "robot_target_contact_persists" in r1["failure_reasons"]
    assert r1["contact_after"] == 1
    assert r1["contact_pairs_after"][0]["target_body"] == "bowl_1_main"

    # 2. Target linear & angular velocity exceed thresholds.
    a2, _ = _make_fake_adapter(obj_lin_vel=(0.02, 0.0, 0.0), obj_ang_vel=(0.0, 0.08, 0.0))
    r2 = run_mujoco_release_audit(a2)
    assert r2["strict_release_pass"] is False
    assert "target_linear_velocity_exceeded" in r2["failure_reasons"]
    assert "target_angular_velocity_exceeded" in r2["failure_reasons"]
    assert r2["fastest_target_body"] == "bowl_1_main"

    # 3. Native predicate drops after gripper opens.
    a3, _ = _make_fake_adapter(predicate_after=False)
    r3 = run_mujoco_release_audit(a3)
    assert r3["strict_release_pass"] is False
    assert r3["failure_reasons"] == ["native_predicate_failed_after_release"]


def test_pilot_summary_reports_strict_release_without_mutating_native_success(tmp_path):
    arm_name = "arm0_1204_xml_only"
    cases_data = [
        (
            "amb-spatial-01",
            {
                "success": True,
                "actions": 12,
                "elapsed_s": 100.0,
                "upper_calls": 0,
                "rescues_used": 0,
                "release_audit": {"status": "audited", "strict_release_pass": True},
            },
        ),
        (
            "ctrl-spatial-01",
            {
                "success": True,
                "actions": 14,
                "elapsed_s": 120.0,
                "upper_calls": 0,
                "rescues_used": 0,
                "release_audit": {"status": "audited", "strict_release_pass": False},
            },
        ),
        (
            "amb-spatial-06",
            {
                "success": False,
                "actions": 30,
                "elapsed_s": 250.0,
                "upper_calls": 0,
                "rescues_used": 0,
                "release_audit": None,
            },
        ),
    ]
    for cid, payload in cases_data:
        rdir = tmp_path / cid / arm_name / "rollout"
        rdir.mkdir(parents=True)
        (rdir / "RESULT.json").write_text(json.dumps(payload))

    rep = summarize_pilot(tmp_path, PILOT_MANIFEST, [ARM0_CFG])
    s = rep["summary"][arm_name]
    assert s["completed"] == 3
    assert s["successes"] == 2  # Native success unchanged!
    assert s["strict_release_audited"] == 2
    assert s["strict_release_passes"] == 1
    assert s["strict_release_rate"] == round(1 / 3, 4)
    md = render_markdown(rep)
    assert "严格释放" in md
    assert "| 1/2 |" in md

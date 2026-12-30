"""1.5s MuJoCo physical release audit for native-positive LIBERO episodes.

Implements the strict post-terminal physical release protocol (Section 6 & Appendix E):
- Runs ONLY on native positives (``success == True``) before closing the simulator.
- NEVER modifies or regrades native ``success``; reports ``strict_release_pass`` separately.
- Holds the 7 Panda arm joints at terminal ``q_term`` with gravity-compensated PD torque
  (``tau = qfrc_bias + Kp * (q_term - q) - Kd * qd``, ``Kp=300``, ``Kd=30``) while commanding
  the gripper actuators to full open (``0.04 m/finger``) for ``1.5 s`` (750 MuJoCo substeps
  at ``dt = 2 ms``).
- Evaluates four strict physical criteria at ``t_term + 1.5 s``:
  1. ``openness >= 0.95`` (normalized ``gripper_width_m / (2 * open_target_m)``)
  2. ``robot_target_contacts == 0`` (no active robot contact with movable/articulated objects)
  3. ``max_lin_vel_mps < 0.01`` and ``max_ang_vel_radps < 0.05`` across movable/articulated objects
  4. ``predicate_after is True`` (native ``env.check_success()`` remains satisfied)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

AUDIT_SCHEMA = "eta0-physical-release-audit-v1"
DEFAULT_HOLD_SECONDS = 1.5
DEFAULT_KP = 300.0
DEFAULT_KD = 30.0
DEFAULT_OPEN_TARGET_M = 0.04
DEFAULT_MIN_OPENNESS = 0.95
DEFAULT_MAX_LIN_VEL_MPS = 0.01
DEFAULT_MAX_ANG_VEL_RADPS = 0.05
DEFAULT_RETRACT_Z_M = 0.03

_RETRACT_SECONDS = 0.5
_SETTLE_SECONDS = 0.5
_MAX_RETRACT_JOINT_STEP_RAD = 0.002
_JACOBIAN_DAMPING = 0.01
_MIN_RETRACT_ACHIEVED_FRACTION = 0.5
CONTACT_FAILURE = "robot_target_contact_persists"

_ROBOT_PREFIXES = ("robot0_", "gripper0_")
_STATIC_EXCLUSIONS = ("world", "floor", "table", "wall", "mount", "arena")


def _raw_model_data(sim: Any) -> tuple[Any, Any]:
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    return model, data


def _obj_name(sim: Any, model: Any, kind: str, obj_id: int) -> str:
    """Resolve MuJoCo object name via robosuite sim.model wrapper or raw mujoco."""
    fn = getattr(sim.model, f"{kind}_id2name", None)
    if callable(fn):
        try:
            name = fn(obj_id)
            return str(name) if name is not None else ""
        except Exception:
            pass
    try:
        import mujoco

        obj_enum = {
            "body": mujoco.mjtObj.mjOBJ_BODY,
            "geom": mujoco.mjtObj.mjOBJ_GEOM,
            "joint": mujoco.mjtObj.mjOBJ_JOINT,
            "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
        }[kind]
        name = mujoco.mj_id2name(model, obj_enum, int(obj_id))
        return str(name) if name is not None else ""
    except Exception:
        return ""


def _actuator_id(sim: Any, model: Any, name: str) -> int:
    fn = getattr(sim.model, "actuator_name2id", None)
    if callable(fn):
        return int(fn(name))
    import mujoco

    aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
    if aid < 0:
        raise ValueError(f"missing actuator: {name}")
    return aid


def _is_robot_name(name: str) -> bool:
    low = (name or "").lower()
    return any(low.startswith(prefix) for prefix in _ROBOT_PREFIXES)


def _is_static_arena_name(name: str) -> bool:
    low = (name or "").lower()
    if not low:
        return True
    return any(low == tok or low.startswith(tok + "_") for tok in _STATIC_EXCLUSIONS)


def _classify_bodies(sim: Any, model: Any) -> tuple[set[int], set[int]]:
    """Return (robot_body_ids, movable_or_articulated_target_body_ids)."""
    nbody = int(model.nbody)
    body_names = {bid: _obj_name(sim, model, "body", bid) for bid in range(nbody)}
    robot_bodies: set[int] = set()
    parent_ids = getattr(model, "body_parentid", None)

    for bid, name in body_names.items():
        if _is_robot_name(name):
            robot_bodies.add(bid)

    # Propagate robot membership down the kinematic tree (covers unnamed sub-links).
    if parent_ids is not None:
        changed = True
        while changed:
            changed = False
            for bid in range(1, nbody):
                if bid not in robot_bodies and int(parent_ids[bid]) in robot_bodies:
                    robot_bodies.add(bid)
                    changed = True

    # Any non-robot body with >=1 joint (free object OR articulated drawer/door/knob) is tracked.
    target_bodies: set[int] = set()
    njnt = int(model.njnt)
    jnt_bodyid = getattr(model, "jnt_bodyid", None)
    if jnt_bodyid is not None:
        for jid in range(njnt):
            bid = int(jnt_bodyid[jid])
            if bid <= 0 or bid in robot_bodies:
                continue
            if _is_static_arena_name(body_names.get(bid, "")):
                continue
            target_bodies.add(bid)

    # Propagate target membership to rigid child sub-bodies (e.g., handles/lids on objects).
    if parent_ids is not None:
        changed = True
        while changed:
            changed = False
            for bid in range(1, nbody):
                if bid not in target_bodies and bid not in robot_bodies:
                    if int(parent_ids[bid]) in target_bodies:
                        target_bodies.add(bid)
                        changed = True

    return robot_bodies, target_bodies


def _active_robot_target_contacts(
    sim: Any,
    model: Any,
    data: Any,
    robot_bodies: set[int],
    target_bodies: set[int],
) -> list[dict[str, str]]:
    """List active MuJoCo contacts between robot geoms and movable/articulated target geoms."""
    ncon = int(data.ncon)
    geom_bodyid = model.geom_bodyid
    pairs: list[dict[str, str]] = []
    for idx in range(ncon):
        contact = data.contact[idx]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if g1 < 0 or g2 < 0:
            continue
        b1, b2 = int(geom_bodyid[g1]), int(geom_bodyid[g2])
        is_pair = (b1 in robot_bodies and b2 in target_bodies) or (
            b2 in robot_bodies and b1 in target_bodies
        )
        if not is_pair:
            continue
        r_geom, t_geom = (g1, g2) if b1 in robot_bodies else (g2, g1)
        r_body, t_body = (b1, b2) if b1 in robot_bodies else (b2, b1)
        pairs.append(
            {
                "robot_geom": _obj_name(sim, model, "geom", r_geom) or f"geom:{r_geom}",
                "robot_body": _obj_name(sim, model, "body", r_body) or f"body:{r_body}",
                "target_geom": _obj_name(sim, model, "geom", t_geom) or f"geom:{t_geom}",
                "target_body": _obj_name(sim, model, "body", t_body) or f"body:{t_body}",
            }
        )
    return pairs


def _max_target_velocities(
    sim: Any,
    model: Any,
    data: Any,
    robot_bodies: set[int],
) -> tuple[float, float, str | None]:
    """Compute max linear (m/s) and angular (rad/s) speeds across all non-robot joints."""
    max_lin = 0.0
    max_ang = 0.0
    fastest_body: str | None = None
    njnt = int(model.njnt)
    jnt_type = model.jnt_type
    jnt_bodyid = model.jnt_bodyid
    jnt_dofadr = model.jnt_dofadr
    qvel = np.asarray(data.qvel, dtype=float)

    for jid in range(njnt):
        bid = int(jnt_bodyid[jid])
        if bid <= 0 or bid in robot_bodies:
            continue
        bname = _obj_name(sim, model, "body", bid)
        if _is_static_arena_name(bname):
            continue
        jtype = int(jnt_type[jid])
        vadr = int(jnt_dofadr[jid])
        lin = 0.0
        ang = 0.0
        # MuJoCo mjtJoint: 0=mjJNT_FREE (6 dof: 3 lin + 3 ang), 1=mjJNT_BALL (3 ang),
        # 2=mjJNT_SLIDE (1 lin), 3=mjJNT_HINGE (1 ang).
        if jtype == 0:
            lin = float(np.linalg.norm(qvel[vadr : vadr + 3]))
            ang = float(np.linalg.norm(qvel[vadr + 3 : vadr + 6]))
        elif jtype == 1:
            ang = float(np.linalg.norm(qvel[vadr : vadr + 3]))
        elif jtype == 2:
            lin = abs(float(qvel[vadr]))
        elif jtype == 3:
            ang = abs(float(qvel[vadr]))
        if not math.isfinite(lin) or (math.isfinite(max_lin) and lin > max_lin):
            max_lin = lin
            fastest_body = bname or f"body:{bid}"
        if not math.isfinite(ang) or (math.isfinite(max_ang) and ang > max_ang):
            max_ang = ang
            if fastest_body is None or not math.isfinite(max_lin) or lin >= max_lin:
                fastest_body = bname or f"body:{bid}"

    return max_lin, max_ang, fastest_body


def _gripper_width_m(sim: Any, model: Any, data: Any, provider: Any) -> float:
    if provider is not None and callable(getattr(provider, "gripper_open_width_m", None)):
        return float(provider.gripper_open_width_m())
    widths = []
    for jid in range(int(model.njnt)):
        name = _obj_name(sim, model, "joint", jid)
        if name and "finger" in name and "joint" in name:
            qadr = int(model.jnt_qposadr[jid])
            widths.append(abs(float(data.qpos[qadr])))
    return float(sum(widths)) if widths else float("nan")


def _open_gripper_targets(
    model: Any, gripper_act_idx: list[int], open_target_m: float
) -> np.ndarray:
    targets = []
    ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=float)
    for aid in gripper_act_idx:
        lo, hi = float(ctrlrange[aid, 0]), float(ctrlrange[aid, 1])
        # Panda fingers open symmetrically: e.g., [0, +0.04] -> +0.04 and [-0.04, 0] -> -0.04.
        endpoint = hi if abs(hi) >= abs(lo) else lo
        mag = min(float(open_target_m), abs(endpoint)) if endpoint != 0.0 else float(open_target_m)
        targets.append(math.copysign(mag, endpoint) if endpoint != 0.0 else mag)
    return np.asarray(targets, dtype=float)


def _step_substep(sim: Any, model: Any, data: Any) -> None:
    if callable(getattr(sim, "step", None)):
        sim.step()
    else:
        import mujoco

        mujoco.mj_step(model, data)


def _forward_sim(sim: Any, model: Any, data: Any) -> None:
    if callable(getattr(sim, "forward", None)):
        sim.forward()
    else:
        import mujoco

        mujoco.mj_forward(model, data)


def _release_stepper(
    sim,
    model,
    data,
    arm_qpos_idx,
    arm_qvel_idx,
    arm_act_idx,
    gripper_act_idx,
    *,
    kp,
    kd,
    open_target_m,
    validate_finite: bool = False,
):
    ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=float)
    ctrllimited = getattr(model, "actuator_ctrllimited", None)
    open_targets = _open_gripper_targets(model, gripper_act_idx, open_target_m)

    def step(q_target):
        q = np.asarray(data.qpos[arm_qpos_idx], dtype=float)
        qd = np.asarray(data.qvel[arm_qvel_idx], dtype=float)
        bias = np.asarray(data.qfrc_bias[arm_qvel_idx], dtype=float)
        tau = bias + float(kp) * (q_target - q) - float(kd) * qd
        arm_vals: list[tuple[int, float]] = []
        for idx_pos, aid in enumerate(arm_act_idx):
            val = float(tau[idx_pos])
            lo, hi = float(ctrlrange[aid, 0]), float(ctrlrange[aid, 1])
            limited = True if ctrllimited is None else bool(ctrllimited[aid])
            if limited and hi > lo:
                val = float(np.clip(val, lo, hi))
            if validate_finite and not math.isfinite(val):
                raise ValueError("non-finite arm control torque before step")
            arm_vals.append((aid, val))
        grip_vals: list[tuple[int, float]] = []
        for idx_pos, aid in enumerate(gripper_act_idx):
            gval = float(open_targets[idx_pos])
            if validate_finite and not math.isfinite(gval):
                raise ValueError("non-finite gripper control target before step")
            grip_vals.append((aid, gval))
        for aid, val in arm_vals:
            data.ctrl[aid] = val
        for aid, gval in grip_vals:
            data.ctrl[aid] = gval
        if validate_finite and not np.isfinite(data.ctrl).all():
            raise ValueError("non-finite actuator control before step")
        _step_substep(sim, model, data)

    return step


def _timestep(model):
    dt = float(getattr(getattr(model, "opt", None), "timestep", 0.002))
    return dt if math.isfinite(dt) and dt > 0 else 0.002


def _retract_kinematics(sim, model, data, robot):
    """Return a raw Jacobian function, frame ID and world positions for the gripper."""
    try:
        import mujoco
    except ImportError:
        return None

    jac_site = getattr(mujoco, "mj_jacSite", None)
    if callable(jac_site) and hasattr(data, "site_xpos"):
        site_id = getattr(robot, "eef_site_id", None)
        if site_id is None:
            from eta0_sim.observation import EEF_SITE

            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EEF_SITE)
        if 0 <= site_id < len(data.site_xpos):
            return jac_site, int(site_id), data.site_xpos

    jac_body = getattr(mujoco, "mj_jacBody", None)
    if callable(jac_body) and hasattr(data, "xpos"):
        for body_id in range(int(model.nbody)):
            if _obj_name(sim, model, "body", body_id) in {"gripper0_eef", "robot0_right_hand"}:
                return jac_body, body_id, data.xpos
    return None


def _arm_joint_limits(model, arm_qpos_idx, arm_qvel_idx):
    joint_by_qpos = {int(qpos_idx): joint_id for joint_id, qpos_idx in enumerate(model.jnt_qposadr)}
    joint_ids = [joint_by_qpos[i] for i in arm_qpos_idx]
    if any(
        int(model.jnt_type[joint_id]) != 3 or int(model.jnt_dofadr[joint_id]) != dof_idx
        for joint_id, dof_idx in zip(joint_ids, arm_qvel_idx, strict=True)
    ):
        raise ValueError("retract requires scalar arm hinge joints")
    limits = np.asarray(model.jnt_range[joint_ids], dtype=float)
    limited = np.asarray(model.jnt_limited[joint_ids], dtype=bool)
    if not np.isfinite(limits[limited]).all() or np.any(limits[limited, 0] > limits[limited, 1]):
        raise ValueError("invalid arm joint limits")
    return np.where(limited, limits[:, 0], -np.inf), np.where(limited, limits[:, 1], np.inf)


def run_post_release_retract_diagnostic(
    adapter: Any,
    audit: dict[str, Any],
    *,
    retract_z_m: float = DEFAULT_RETRACT_Z_M,
    kp: float = DEFAULT_KP,
    kd: float = DEFAULT_KD,
    open_target_m: float = DEFAULT_OPEN_TARGET_M,
    min_openness: float = DEFAULT_MIN_OPENNESS,
    max_lin_vel_mps: float = DEFAULT_MAX_LIN_VEL_MPS,
    max_ang_vel_radps: float = DEFAULT_MAX_ANG_VEL_RADPS,
) -> dict[str, Any]:
    """Measure a vertical retract from the live simulator's post-audit state.

    The caller must supply the audit just performed on this simulator. The follow-up advances
    physics only for eligible contact failures and leaves the supplied audit unchanged.
    """
    if audit.get("strict_release_pass") is True:
        return {"status": "skipped_already_passed"}
    if audit.get("strict_release_pass") is not False:
        return {"status": "skipped_no_standard_audit"}
    reasons = audit.get("failure_reasons", [])
    if CONTACT_FAILURE not in reasons or audit.get("predicate_after") is not True:
        return {"status": "skipped_ineligible_failure"}

    result: dict[str, Any] = {
        "retract_z_m": None,
        "retract_substeps": 0,
        "settle_substeps": 0,
        "retract_achieved": None,
        "predicate_maintained_during_retract": None,
        "disturbed_during_retract": None,
        "contact_before_retract": audit.get("contact_after"),
        "contact_after_retract": None,
        "max_lin_vel_after_retract": None,
        "max_ang_vel_after_retract": None,
        "predicate_after_retract": None,
        "retract_release_pass": None,
        "recovered_from_grazing": False,
    }
    try:
        retract_z_m = float(retract_z_m)
        kp_f = float(kp)
        kd_f = float(kd)
        min_openness_f = float(min_openness)
        max_lin_f = float(max_lin_vel_mps)
        max_ang_f = float(max_ang_vel_radps)
        open_target_f = float(open_target_m)
        result["retract_z_m"] = retract_z_m if math.isfinite(retract_z_m) else None
        if not math.isfinite(retract_z_m) or retract_z_m <= 0:
            raise ValueError("retract_z_m must be finite and positive")
        if not all(
            math.isfinite(v)
            for v in (kp_f, kd_f, min_openness_f, max_lin_f, max_ang_f, open_target_f)
        ):
            raise ValueError("retract diagnostic parameters must be finite")
        if kp_f < 0 or kd_f < 0:
            raise ValueError("retract diagnostic gains must be non-negative")
        for key in ("max_lin_vel_mps", "max_ang_vel_radps"):
            if key in audit:
                prior_v = audit.get(key)
                if prior_v is None or not math.isfinite(float(prior_v)):
                    raise ValueError(f"non-finite standard audit {key}")
        inner = getattr(adapter, "adapter", adapter)
        env = inner.env
        sim = env.sim
        robot = env.robots[0]
        model, data = _raw_model_data(sim)
        kinematics = _retract_kinematics(sim, model, data, robot)
        if kinematics is None:
            return {**result, "status": "skipped_no_jacobian"}
        jacobian, frame_id, positions = kinematics

        arm_qpos_idx = [int(i) for i in robot._ref_joint_pos_indexes]
        arm_qvel_idx = [int(i) for i in robot._ref_joint_vel_indexes]
        arm_act_idx = [int(i) for i in robot._ref_joint_actuator_indexes]
        gripper_act_idx = [_actuator_id(sim, model, n) for n in robot.gripper.actuators]
        lower, upper = _arm_joint_limits(model, arm_qpos_idx, arm_qvel_idx)

        def _validate_finite_state(stage: str) -> None:
            if not np.isfinite(data.qpos).all():
                raise ValueError(f"non-finite qpos {stage}")
            if not np.isfinite(data.qvel).all():
                raise ValueError(f"non-finite qvel {stage}")
            if not np.isfinite(data.qfrc_bias[arm_qvel_idx]).all():
                raise ValueError(f"non-finite arm bias force {stage}")
            if not np.isfinite(data.ctrl).all():
                raise ValueError(f"non-finite ctrl {stage}")

        _validate_finite_state("before retract")
        q_target = np.asarray(data.qpos[arm_qpos_idx], dtype=float).copy()
        step_limit = _MAX_RETRACT_JOINT_STEP_RAD
        if np.any(np.abs(np.clip(q_target, lower, upper) - q_target) > step_limit):
            raise ValueError("arm starts too far outside joint limits")
        step = _release_stepper(
            sim,
            model,
            data,
            arm_qpos_idx,
            arm_qvel_idx,
            arm_act_idx,
            gripper_act_idx,
            kp=kp_f,
            kd=kd_f,
            open_target_m=open_target_f,
            validate_finite=True,
        )
        dt = _timestep(model)
        retract_steps = max(1, round(_RETRACT_SECONDS / dt))
        settle_steps = max(1, round(_SETTLE_SECONDS / dt))
        jacp = np.zeros((3, len(data.qvel)), dtype=float)
        jacr = np.zeros_like(jacp)
        damping = _JACOBIAN_DAMPING**2 * np.eye(6)
        twist = np.zeros(6, dtype=float)

        _forward_sim(sim, model, data)
        _validate_finite_state("after initial forward")
        robot_bodies, target_bodies = _classify_bodies(sim, model)
        z_before = float(positions[frame_id, 2])
        if not math.isfinite(z_before):
            raise ValueError("non-finite initial wrist Z position")
        predicate_dropped = False
        disturbed = False
        previous_blend = 0.0
        for i in range(1, retract_steps + 1):
            _validate_finite_state("during retract")
            # Quintic interpolation starts and ends at zero Cartesian velocity and acceleration.
            t = i / retract_steps
            blend = t**3 * (10 + t * (-15 + 6 * t))
            twist[2] = retract_z_m * (blend - previous_blend)
            previous_blend = blend
            jacobian(model, data, jacp, jacr, frame_id)
            # Request world +Z motion while minimizing horizontal drift and wrist rotation.
            jac = np.vstack((jacp[:, arm_qvel_idx], jacr[:, arm_qvel_idx]))
            if not np.isfinite(jac).all():
                raise ValueError("non-finite wrist Jacobian")
            delta_q = jac.T @ np.linalg.solve(jac @ jac.T + damping, twist)
            if not np.isfinite(delta_q).all():
                raise ValueError("non-finite wrist motion")
            delta_q *= step_limit / max(step_limit, float(np.max(np.abs(delta_q))))
            q_target = np.clip(q_target + delta_q, lower, upper)
            step(q_target)
            if not np.isfinite(data.ctrl[arm_act_idx]).all():
                raise ValueError("non-finite arm control torque during retract")
            result["retract_substeps"] = i
            # mj_step leaves derived Cartesian kinematics at the pre-integration state.
            _forward_sim(sim, model, data)
            _validate_finite_state("after retract substep")
            if not bool(env.check_success()):
                predicate_dropped = True
            lin_now, ang_now, _ = _max_target_velocities(sim, model, data, robot_bodies)
            if not (math.isfinite(lin_now) and math.isfinite(ang_now)):
                raise ValueError("non-finite target velocity during retract")
            if lin_now >= max_lin_f or ang_now >= max_ang_f:
                disturbed = True

        for i in range(1, settle_steps + 1):
            _validate_finite_state("during settle")
            step(q_target)
            result["settle_substeps"] = i
            _forward_sim(sim, model, data)
            _validate_finite_state("after settle substep")
            if not bool(env.check_success()):
                predicate_dropped = True
            lin_now, ang_now, _ = _max_target_velocities(sim, model, data, robot_bodies)
            if not (math.isfinite(lin_now) and math.isfinite(ang_now)):
                raise ValueError("non-finite target velocity during settle")
            if lin_now >= max_lin_f or ang_now >= max_ang_f:
                disturbed = True

        _forward_sim(sim, model, data)
        _validate_finite_state("after retract")
        achieved_z = float(positions[frame_id, 2]) - z_before
        if not math.isfinite(achieved_z):
            raise ValueError("non-finite wrist Z after retract")
        contacts = _active_robot_target_contacts(sim, model, data, robot_bodies, target_bodies)
        max_lin, max_ang, _ = _max_target_velocities(sim, model, data, robot_bodies)
        if not (math.isfinite(max_lin) and math.isfinite(max_ang)):
            raise ValueError("non-finite target velocity after retract")
        width = _gripper_width_m(sim, model, data, getattr(inner, "p", None))
        openness = float(width) / (2.0 * open_target_f)
        predicate = bool(env.check_success())
        retract_achieved = bool(achieved_z >= _MIN_RETRACT_ACHIEVED_FRACTION * retract_z_m)
        predicate_maintained = bool(not predicate_dropped)
        passed = bool(
            retract_achieved
            and predicate_maintained
            and math.isfinite(openness)
            and openness >= min_openness_f
            and not contacts
            and max_lin < max_lin_f
            and max_ang < max_ang_f
            and predicate
        )
        recovered = bool(passed and reasons == [CONTACT_FAILURE] and not disturbed)
        return {
            **result,
            "status": "audited",
            "achieved_retract_z_m": round(float(achieved_z), 6),
            "retract_achieved": retract_achieved,
            "predicate_maintained_during_retract": predicate_maintained,
            "disturbed_during_retract": bool(disturbed),
            "openness_after_retract": round(float(openness), 4)
            if math.isfinite(openness)
            else None,
            "contact_after_retract": len(contacts),
            "max_lin_vel_after_retract": round(float(max_lin), 6),
            "max_ang_vel_after_retract": round(float(max_ang), 6),
            "predicate_after_retract": predicate,
            "retract_release_pass": passed,
            "recovered_from_grazing": recovered,
        }
    except Exception as exc:
        return {**result, "status": "error", "error_type": type(exc).__name__, "error": str(exc)}


def run_physical_release_audit(
    adapter: Any,
    *,
    hold_seconds: float = DEFAULT_HOLD_SECONDS,
    kp: float = DEFAULT_KP,
    kd: float = DEFAULT_KD,
    open_target_m: float = DEFAULT_OPEN_TARGET_M,
    min_openness: float = DEFAULT_MIN_OPENNESS,
    max_lin_vel_mps: float = DEFAULT_MAX_LIN_VEL_MPS,
    max_ang_vel_radps: float = DEFAULT_MAX_ANG_VEL_RADPS,
    retract_z_m: float = 0.0,
    enable_retract_diagnostic: bool = False,
) -> dict[str, Any]:
    """Execute the 1.5s gravity-compensated PD release audit on a live MuJoCo LIBERO adapter.

    Always returns a JSON-serializable audit dictionary and never mutates the episode's native
    success label. Returns ``status='skipped'`` when no live MuJoCo simulator is attached.
    The opt-in follow-up uses a 3 cm lift when ``retract_z_m`` is left at zero.
    """
    inner = getattr(adapter, "adapter", adapter)
    env = getattr(inner, "env", None)
    sim = getattr(env, "sim", None)
    robots = getattr(env, "robots", None)
    provider = getattr(inner, "p", None)

    if env is None or sim is None or not robots:
        return {
            "schema_version": AUDIT_SCHEMA,
            "status": "skipped",
            "reason": "no_mujoco_sim",
            "strict_release_pass": None,
        }

    try:
        hold_s = float(hold_seconds)
        kp_f = float(kp)
        kd_f = float(kd)
        open_target_f = float(open_target_m)
        min_openness_f = float(min_openness)
        max_lin_f = float(max_lin_vel_mps)
        max_ang_f = float(max_ang_vel_radps)
        if (
            not all(
                math.isfinite(v)
                for v in (
                    hold_s,
                    kp_f,
                    kd_f,
                    open_target_f,
                    min_openness_f,
                    max_lin_f,
                    max_ang_f,
                )
            )
            or hold_s <= 0
            or open_target_f <= 0
            or kp_f < 0
            or kd_f < 0
        ):
            raise ValueError(
                "release audit parameters must be finite with positive hold/open and "
                "non-negative gains"
            )
        model, data = _raw_model_data(sim)
        robot = robots[0]
        arm_qpos_idx = [int(i) for i in robot._ref_joint_pos_indexes]
        arm_qvel_idx = [int(i) for i in robot._ref_joint_vel_indexes]
        arm_act_idx = [int(i) for i in robot._ref_joint_actuator_indexes]
        gripper_act_idx = [_actuator_id(sim, model, n) for n in robot.gripper.actuators]

        dt = _timestep(model)
        n_substeps = max(1, int(round(hold_s / dt)))
        max_width_m = 2.0 * open_target_f

        _forward_sim(sim, model, data)
        robot_bodies, target_bodies = _classify_bodies(sim, model)

        width_before = _gripper_width_m(sim, model, data, provider)
        openness_before = (
            width_before / max_width_m if math.isfinite(width_before) and max_width_m > 0 else 0.0
        )
        contacts_before = _active_robot_target_contacts(
            sim, model, data, robot_bodies, target_bodies
        )
        predicate_before = bool(env.check_success())

        q_term = np.asarray(data.qpos[arm_qpos_idx], dtype=float).copy()
        step = _release_stepper(
            sim,
            model,
            data,
            arm_qpos_idx,
            arm_qvel_idx,
            arm_act_idx,
            gripper_act_idx,
            kp=kp,
            kd=kd,
            open_target_m=open_target_m,
        )

        for _ in range(n_substeps):
            step(q_term)

        _forward_sim(sim, model, data)

        width_after = _gripper_width_m(sim, model, data, provider)
        openness_after = (
            width_after / max_width_m if math.isfinite(width_after) and max_width_m > 0 else 0.0
        )
        contacts_after = _active_robot_target_contacts(
            sim, model, data, robot_bodies, target_bodies
        )
        max_lin, max_ang, fastest_body = _max_target_velocities(sim, model, data, robot_bodies)
        predicate_after = bool(env.check_success())

        failure_reasons: list[str] = []
        if not (math.isfinite(openness_after) and openness_after >= float(min_openness)):
            failure_reasons.append("gripper_not_fully_open")
        if len(contacts_after) > 0:
            failure_reasons.append(CONTACT_FAILURE)
        if not (math.isfinite(max_lin) and max_lin < float(max_lin_vel_mps)):
            failure_reasons.append("target_linear_velocity_exceeded")
        if not (math.isfinite(max_ang) and max_ang < float(max_ang_vel_radps)):
            failure_reasons.append("target_angular_velocity_exceeded")
        if not predicate_after:
            failure_reasons.append("native_predicate_failed_after_release")

        audit = {
            "schema_version": AUDIT_SCHEMA,
            "status": "audited",
            "strict_release_pass": len(failure_reasons) == 0,
            "hold_seconds": round(n_substeps * dt, 4),
            "substeps": n_substeps,
            "timestep_s": dt,
            "kp": float(kp),
            "kd": float(kd),
            "open_target_m": float(open_target_m),
            "predicate_before": predicate_before,
            "predicate_after": predicate_after,
            "openness_before": round(float(openness_before), 4),
            "openness_after": round(float(openness_after), 4),
            "gripper_width_before_mm": round(float(width_before) * 1000.0, 2)
            if math.isfinite(width_before)
            else None,
            "gripper_width_after_mm": round(float(width_after) * 1000.0, 2)
            if math.isfinite(width_after)
            else None,
            "contact_before": len(contacts_before),
            "contact_after": len(contacts_after),
            "contact_pairs_after": contacts_after[:8],
            "max_lin_vel_mps": round(float(max_lin), 6) if math.isfinite(max_lin) else None,
            "max_ang_vel_radps": round(float(max_ang), 6) if math.isfinite(max_ang) else None,
            "fastest_target_body": fastest_body,
            "failure_reasons": failure_reasons,
        }
    except Exception as exc:
        return {
            "schema_version": AUDIT_SCHEMA,
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "strict_release_pass": None,
        }

    if enable_retract_diagnostic:
        audit["retract_diagnostic"] = run_post_release_retract_diagnostic(
            adapter,
            audit,
            retract_z_m=DEFAULT_RETRACT_Z_M if retract_z_m == 0.0 else retract_z_m,
            kp=kp,
            kd=kd,
            open_target_m=open_target_m,
            min_openness=min_openness,
            max_lin_vel_mps=max_lin_vel_mps,
            max_ang_vel_radps=max_ang_vel_radps,
        )
    return audit


run_mujoco_release_audit = run_physical_release_audit

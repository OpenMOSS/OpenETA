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
        if lin > max_lin:
            max_lin = lin
            fastest_body = bname or f"body:{bid}"
        if ang > max_ang:
            max_ang = ang
            if fastest_body is None or lin >= max_lin:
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


def run_mujoco_release_audit(
    adapter: Any,
    *,
    hold_seconds: float = DEFAULT_HOLD_SECONDS,
    kp: float = DEFAULT_KP,
    kd: float = DEFAULT_KD,
    open_target_m: float = DEFAULT_OPEN_TARGET_M,
    min_openness: float = DEFAULT_MIN_OPENNESS,
    max_lin_vel_mps: float = DEFAULT_MAX_LIN_VEL_MPS,
    max_ang_vel_radps: float = DEFAULT_MAX_ANG_VEL_RADPS,
) -> dict[str, Any]:
    """Execute the 1.5s gravity-compensated PD release audit on a live MuJoCo LIBERO adapter.

    Always returns a JSON-serializable audit dictionary and never mutates the episode's native
    success label. Returns ``status='skipped'`` when no live MuJoCo simulator is attached.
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
        model, data = _raw_model_data(sim)
        robot = robots[0]
        arm_qpos_idx = [int(i) for i in robot._ref_joint_pos_indexes]
        arm_qvel_idx = [int(i) for i in robot._ref_joint_vel_indexes]
        arm_act_idx = [int(i) for i in robot._ref_joint_actuator_indexes]
        gripper_act_idx = [_actuator_id(sim, model, n) for n in robot.gripper.actuators]

        dt = float(getattr(getattr(model, "opt", None), "timestep", 0.002))
        if not math.isfinite(dt) or dt <= 0:
            dt = 0.002
        n_substeps = max(1, int(round(float(hold_seconds) / dt)))
        max_width_m = 2.0 * float(open_target_m)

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
        ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=float)
        ctrllimited = getattr(model, "actuator_ctrllimited", None)
        open_targets = _open_gripper_targets(model, gripper_act_idx, open_target_m)

        for _ in range(n_substeps):
            q = np.asarray(data.qpos[arm_qpos_idx], dtype=float)
            qd = np.asarray(data.qvel[arm_qvel_idx], dtype=float)
            bias = np.asarray(data.qfrc_bias[arm_qvel_idx], dtype=float)
            tau = bias + float(kp) * (q_term - q) - float(kd) * qd
            for idx_pos, aid in enumerate(arm_act_idx):
                val = float(tau[idx_pos])
                lo, hi = float(ctrlrange[aid, 0]), float(ctrlrange[aid, 1])
                limited = True if ctrllimited is None else bool(ctrllimited[aid])
                if limited and hi > lo:
                    val = float(np.clip(val, lo, hi))
                data.ctrl[aid] = val
            for idx_pos, aid in enumerate(gripper_act_idx):
                data.ctrl[aid] = float(open_targets[idx_pos])
            _step_substep(sim, model, data)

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
            failure_reasons.append("robot_target_contact_persists")
        if not (math.isfinite(max_lin) and max_lin < float(max_lin_vel_mps)):
            failure_reasons.append("target_linear_velocity_exceeded")
        if not (math.isfinite(max_ang) and max_ang < float(max_ang_vel_radps)):
            failure_reasons.append("target_angular_velocity_exceeded")
        if not predicate_after:
            failure_reasons.append("native_predicate_failed_after_release")

        return {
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
            "max_lin_vel_mps": round(float(max_lin), 6),
            "max_ang_vel_radps": round(float(max_ang), 6),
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

"""Paired Pilot runner & audit reporter for --mode research-v2 on frozen LIBERO manifests.

Supports:
- `--dry-run`: inspect exact paired schedule and commands without launching simulation.
- Execution across multiple TP2 executor client replicas (strict replica pairing per case).
- `--report`: aggregate RESULT.json + run.json into paired routing, clarification, rescue,
  and native-success tables.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.config import load_research_config
from research.pragmatics import load_pragmatics_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sim_python() -> str:
    plan_path = os.environ.get("ETA0_RUNTIME_PLAN")
    if plan_path and Path(plan_path).is_file():
        return json.loads(Path(plan_path).read_text())["stages"]["libero"]["python"]
    return os.environ.get("ETA0_SIM_PYTHON") or sys.executable


def build_command(
    *,
    sim_python: str,
    case,
    manifest_path: Path,
    config_path: Path,
    client_path: Path,
    boyue_config: Path | None,
    libero_root: Path | None,
    output_dir: Path,
    seed: int,
    context_layout: str | None = None,
    stage_stride: int | None = None,
    include_init_image: bool | None = None,
) -> list[str]:
    cmd = [
        sim_python,
        str(REPO_ROOT / "scripts/eta0_run.py"),
        "--mode",
        "research-v2",
        "--research-config",
        str(config_path),
        "--pragmatics-manifest",
        str(manifest_path),
        "--pragmatics-case",
        case.case_id,
        "--suite",
        case.suite,
        "--task",
        str(case.task_id),
        "--initial-index",
        str(case.initial_index),
        "--seed",
        str(seed),
        "--executor-client",
        str(client_path),
        "--output",
        str(output_dir),
    ]
    if boyue_config is not None:
        cmd.extend(["--boyue-config", str(boyue_config)])
    if libero_root is not None:
        cmd.extend(["--libero-source-root", str(libero_root)])
    if context_layout is not None:
        cmd.extend(["--context-layout", context_layout])
    if stage_stride is not None:
        cmd.extend(["--stage-stride", str(stage_stride)])
    if include_init_image is True:
        cmd.append("--include-init-image")
    elif include_init_image is False:
        cmd.append("--no-include-init-image")
    return cmd


def summarize_pilot(output_root: Path, manifest_path: Path, arm_configs: list[Path]) -> dict:
    manifest = load_pragmatics_manifest(manifest_path)
    arms = [load_research_config(p).arm_name for p in arm_configs]
    rows = []
    for case in manifest.cases.values():
        entry = {"case_id": case.case_id, "category": case.category, "arms": {}}
        for arm in arms:
            res_path = output_root / case.case_id / arm / "rollout/RESULT.json"
            if res_path.is_file():
                entry["arms"][arm] = json.loads(res_path.read_text())
            else:
                entry["arms"][arm] = {"status": "pending"}
        rows.append(entry)

    by_arm = {}
    for arm in arms:
        scored = [r["arms"][arm] for r in rows if isinstance(r["arms"][arm].get("success"), bool)]
        over_clar = sum(
            1
            for r in rows
            if r["category"] == "unambiguous_control"
            and isinstance(r["arms"][arm].get("oracle_summary"), dict)
            and r["arms"][arm]["oracle_summary"].get("over_clarification")
        )
        amb_resolved = sum(
            1
            for r in rows
            if r["category"] == "ambiguous"
            and isinstance(r["arms"][arm].get("oracle_summary"), dict)
            and r["arms"][arm]["oracle_summary"].get("all_required_resolved")
        )
        strict_audited = sum(
            1
            for s in scored
            if isinstance(s.get("release_audit"), dict)
            and s["release_audit"].get("status") == "audited"
        )
        strict_passes = sum(
            1
            for s in scored
            if s["success"]
            and isinstance(s.get("release_audit"), dict)
            and s["release_audit"].get("strict_release_pass") is True
        )
        by_arm[arm] = {
            "completed": len(scored),
            "total_cases": len(rows),
            "successes": sum(1 for s in scored if s["success"]),
            "success_rate": (
                round(sum(1 for s in scored if s["success"]) / len(scored), 4) if scored else None
            ),
            "strict_release_audited": strict_audited,
            "strict_release_passes": strict_passes,
            "strict_release_rate": (
                round(strict_passes / len(scored), 4) if (scored and strict_audited > 0) else None
            ),
            "mean_actions": round(mean(s["actions"] for s in scored), 2) if scored else None,
            "mean_elapsed_s": round(mean(s["elapsed_s"] for s in scored), 1) if scored else None,
            "total_upper_calls": sum(int(s.get("upper_calls", 0)) for s in scored),
            "total_rescues": sum(int(s.get("rescues_used", 0)) for s in scored),
            "ambiguous_slots_resolved": amb_resolved,
            "unambiguous_over_clarifications": over_clar,
        }
    return {
        "manifest_sha256": manifest.digest,
        "arms": arms,
        "summary": by_arm,
        "cases": rows,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Research-v2 Pilot 配对汇总",
        "",
        f"- Manifest SHA-256: `{report['manifest_sha256'][:16]}`",
        "",
        (
            "| Arm | 已完成 | 原生成功 | 成功率 | 严格释放 | 平均动作 | 平均总秒数 | "
            "上层总调用 | 救援次数 | 歧义槽解析 | 无歧义误问 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in report["arms"]:
        s = report["summary"][arm]
        sr = f"{s['success_rate'] * 100:.1f}%" if s["success_rate"] is not None else "—"
        strict_cell = (
            f"{s['strict_release_passes']}/{s['strict_release_audited']}"
            if s.get("strict_release_audited", 0) > 0
            else "—"
        )
        acts = f"{s['mean_actions']:.1f}" if s["mean_actions"] is not None else "—"
        sec = f"{s['mean_elapsed_s']:.1f}" if s["mean_elapsed_s"] is not None else "—"
        lines.append(
            f"| {arm} | {s['completed']}/{s['total_cases']} | {s['successes']} | {sr} | "
            f"{strict_cell} | {acts} | {sec} | {s['total_upper_calls']} | {s['total_rescues']} | "
            f"{s['ambiguous_slots_resolved']} | {s['unambiguous_over_clarifications']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "research/manifests/pilot_libero20_v1.json",
    )
    p.add_argument(
        "--arm-config",
        type=Path,
        action="append",
        required=True,
        help="repeatable versioned research-v2 JSON config",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--remote-client", type=Path, action="append", default=[])
    p.add_argument("--boyue-config", type=Path)
    p.add_argument("--libero-source-root", type=Path, default=os.environ.get("ETA0_LIBERO_ROOT"))
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--context-layout",
        choices=["legacy", "prefix_stable", "stage_compact"],
        default=None,
    )
    p.add_argument("--stage-stride", type=int, default=None)
    p.add_argument(
        "--include-init-image",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()

    if args.report:
        rep = summarize_pilot(args.output, args.manifest, args.arm_config)
        (args.output / "pilot-report.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
        )
        md = render_markdown(rep)
        (args.output / "pilot-report.md").write_text(md)
        print(md)
        return

    if not args.remote_client:
        p.error("at least one --remote-client is required unless --report is set")

    manifest = load_pragmatics_manifest(args.manifest)
    configs = [(path.resolve(), load_research_config(path)) for path in args.arm_config]
    sim_py = _sim_python()
    cases = list(manifest.cases.values())
    replicas = [c.resolve() for c in args.remote_client]

    # Strict replica pairing: every arm for a given case runs on the exact same replica.
    schedule = []
    for idx, case in enumerate(cases):
        replica = replicas[idx % len(replicas)]
        for cfg_path, cfg in configs:
            out_dir = args.output / case.case_id / cfg.arm_name
            cmd = build_command(
                sim_python=sim_py,
                case=case,
                manifest_path=args.manifest.resolve(),
                config_path=cfg_path,
                client_path=replica,
                boyue_config=args.boyue_config.resolve() if args.boyue_config else None,
                libero_root=args.libero_source_root.resolve() if args.libero_source_root else None,
                output_dir=out_dir,
                seed=args.seed,
                context_layout=args.context_layout,
                stage_stride=args.stage_stride,
                include_init_image=args.include_init_image,
            )
            schedule.append((idx % len(replicas), case.case_id, cfg.arm_name, out_dir, cmd))

    if args.dry_run:
        print(f"Pilot schedule: {len(cases)} cases x {len(configs)} arms = {len(schedule)} runs")
        for rep_idx, cid, arm, out_dir, _cmd in schedule[:8]:
            print(f"  [replica-{rep_idx}] {cid} / {arm} -> {out_dir}")
        if len(schedule) > 8:
            print(f"  ... ({len(schedule) - 8} more runs)")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    by_replica: dict[int, list] = {i: [] for i in range(len(replicas))}
    for item in schedule:
        by_replica[item[0]].append(item)

    def run_replica_queue(items: list) -> None:
        for _, _cid, _arm, out_dir, cmd in items:
            if (out_dir / "rollout/RESULT.json").is_file():
                continue
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(cmd, check=False)

    with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
        list(pool.map(run_replica_queue, by_replica.values()))

    rep = summarize_pilot(args.output, args.manifest, args.arm_config)
    (args.output / "pilot-report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
    )
    md = render_markdown(rep)
    (args.output / "pilot-report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

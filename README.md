# OpenETA

<p align="center">
  <img src="docs/assets/openeta-header-libero-merged.png" alt="OpenETA — Embodied Task Agent" width="100%">
</p>

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

[📄 Paper (η₀)](https://arxiv.org/abs/2612.40976) ·
[📄 Paper (ETA)](https://arxiv.org/abs/2608.03924) ·
[🌐 Project Page](https://openmoss.ai/OpenETA/) ·
[🤗 Models (HuggingFace)](https://huggingface.co/collections/OpenMOSS-Team/openeta) ·
[💻 GitHub](https://github.com/OpenMOSS/OpenETA)

[![Papers with Code: LIBERO-Pro](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge.svg?eval=53288&live=1)](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge-link?eval=53288)

> **A new agentic paradigm for moving intelligence from the digital world into the physical world.**

Physical intelligence is fundamentally about closing a causal loop with the world: understanding the
current state, acting to change it, observing the real consequence, updating the underlying belief,
and accumulating experience through continued interaction. Frontier agentic models have already
begun to exhibit this capability in the digital domain, where they reason over goals, invoke tools,
inspect execution results, and complete long-horizon tasks through feedback. What they still lack is
a reliable way to extend that loop into the physical world.

OpenETA explores this transition from Digital Agent to Physical Agent as a new paradigm. Instead of
reducing embodied intelligence to a single observation-to-action model, it places the Agent inside
the world's causal chain so that perception, action, verification, and learning become one continuous
process. Intelligence moves beyond processing digital information and begins to understand and
change reality.

Building on this paradigm, the current `main` branch ships **ETA0 System** — the lightweight
request-level workbench and inference runtime built around our open-weights **ETA0-27B** embodied
model. ETA0-27B receives a complete user goal and autonomously observes, plans, queries native
environment progress (`check_task_completion`), and executes continuous actions within an attempt.
An optional upper multimodal model operates strictly at attempt boundaries to clarify genuine
ambiguity, ground instructions, select a verified demonstration or read-only skill card, and revise
handoffs after budget exhaustion. The previous Stage 2 multi-tool harness is preserved on the
[`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) branch.

[27B Serving Guide (vLLM / DFlash2)](docs/serving.md) · [Request Harness & Paired Evaluation](docs/request-harness.md) · [Progress Query Ablation](docs/progress-query-ablation.md) · [Legacy Supervision Strategy](docs/executor-led.md) · [Base Harness Guide](docs/base-harness.md)

## What's New

- **2026-12-25** — **[OpenETA-RL](https://github.com/OpenMOSS/OpenETA-RL):** Released our standalone embodied agent RLVR training, evaluation, and real-robot control framework built around **Default-Transparent, Denylist-Only** workspaces, a **Clean MCP** interface with kernel-level Landlock + UID isolation, and **5 open-source coding harnesses** (`pi`, `codex`, `kimi_code`, `opencode`, `deepseek_harness`). It pairs a compute-agnostic RLVR core (PEAR Top-K Score Centering, token-level TIS, mean-only GRPO, equal-episode `episode_token_mean`, and Signed Rebalance) with multi-benchmark simulation (LIBERO / LIBERO-Pro / RoboSuite / RoboCasa / RoboTwin 2.0 / VLABench) and a 1 kHz real-robot Franka FR3 runtime.

- **2026-12-08** — **Dual-System v2 & Clean `eta0/` Package Layout (`main`):** Reorganized the core runtime into the `eta0/` package and `scripts/` utilities, and merged the dual-system v2 harness (`research/`) featuring selective fast-path routing, pragmatic clarification & grounding, stall-triggered visual diagnosis/handoff, 4-block prefix-stable stage compaction, 1.5s MuJoCo physical release auditing, and native XML action alignment for [`OpenMOSS-Team/ETA0-preview-27B-1204`](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204).

- **2026-11-30** — **ETA0-27B & ETA0 System (New `main`):** We open-source **ETA0-27B** and its
  companion **DFlash2** speculative decoding draft weights (supporting fast local single-GPU
  **RTX 5090** deployment) alongside the streamlined request-boundary workbench: portable
  `deploy/serve_vllm.py` (standard vLLM & DFlash2), adaptive context compaction, an interactive
  browser **GUI Gate** with live dual-camera monitoring and safe stop, declarative task profiles
  with SHA-256 read-only skill cards, and hardware-agnostic one-prompt deployment for coding agents.
  The previous Stage 2 multi-tool harness is archived on
  [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness).

- **2026-10-16** — **RoboDojo + human-assisted harness RSI:** The
  [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) branch
  adds a Codex CLI harness for RoboDojo, versioned task clarifications,
  coarse native completion feedback, and measured finger collision geometry.
  Across 42 tasks with **GPT-6 Astra / high**, interim cumulative coverage grows
  from **54.8% Pass@1 → 64.3% RSI Pass@2 → 66.7% RSI Pass@3**.
  These are cross-version, human-assisted results; unfinished/unfilled attempts
  count as no success in this provisional curve, not final fixed-version pass@k.
  [Setup](https://github.com/OpenMOSS/OpenETA/blob/release/2026-10-16-robodojo-v112-rsi/docs/robodojo-v112.md)
  · [Protocol and per-task results](https://github.com/OpenMOSS/OpenETA/blob/release/2026-09-06-stage2-mcp-harness/docs/robodojo-rsi-results.md)

  ![RoboDojo interim RSI cumulative success coverage](docs/assets/robodojo-rsi-progress-20261016.png)

- **2026-09-06** — **Stage 2 Agent Harness:** Published the Stage 2 closed-loop embodiment harness
  (now archived on [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness)),
  adding 35 verified tool contracts, bounded multimodal context with durable rollouts, a universal
  evaluation entry point, reachability- and collision-aware motion, and a Human VLM operator
  console.

- **2026-08-03** — **OpenETA for Codex:** Released the
  [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) branch,
  connecting the Codex TUI to LIBERO through six typed tools and a versioned Operator context. With
  `gpt-5.6-sol` at medium reasoning effort, Codex + OpenETA reaches **70.8% Pass@1** and
  **90.0% Pass@5** across all 130 LIBERO tasks.

- **2026-07-27** — **Real-Robot Deployment:** Released the
  [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack)
  branch with the real-robot deployment stack, hardware interfaces, and physical-agent tooling.

- **2026-07-25** — **Physical Hello World:** OpenETA's first public release, extending the agentic
  loop from the digital domain into the physical world.

## Key Results ([Technical Report, arXiv:2612.40976](https://arxiv.org/abs/2612.40976))

### Simulation Benchmarks (1,640 Trials)

| Model | LIBERO (400) | LIBERO-Pro (1,000) | RoboCasa Cosmos (240) | LIBERO-10 (100) | LIBERO-Pro-10 (250) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B Base | 18.0% | 17.2% | 25.0% | 10.0% | 9.6% |
| Kimi K3.1 Pro (Teacher†) | 64.0% | 62.3% | 28.5% | 45.0% | 39.6% |
| PEAR (27B RL) | 72.0% | 61.5% | 33.8% | 47.0% | 34.8% |
| Stage 1 (3.92M Embodied Pre-training) | 68.3% | 64.3% | 35.0% | 42.0% | 39.2% |
| Stage 2 only (2,083 LIBERO eps, no S1) | 85.5% | 79.9% | 50.4% | 63.0% | 51.2% |
| **η₀ / ETA0-27B (Full, S1+S2)** | **88.5%** | **82.0%** | **53.3%** | **69.0%** | **51.6%** |

- **Perturbation Robustness (LIBERO-Pro):** η₀ reaches **82.0%** overall (vs. 44.0%–53.0% for VLAs $\pi_0$ / OpenVLA / $\pi_{0.5}$ and 45.6%–51.4% for WAMs Cosmos Policy / Fast-WAM), achieving **81.0%** on task changes (vs. 0.0%–0.8% for VLAs) and **82.0%** on position shifts (vs. 0.0%–20.8%). Within 10 minutes per trial, η₀ already solves **668 / 1,000** (66.8%) LIBERO-Pro trials (mean 7.48 min / median 4.02 min across all 820 successes).
- **Zero-Shot Physical Transfer & One-Shot Skill Transfer:** Without real-robot fine-tuning, η₀ completes **29 / 30** Franka trials (**10/10** blocks, **10/10** food vs. 1/20 for Qwen Base, **4/5** multi-object rule sorting, **5/5** mid-reach displaced-block recovery—also 5/5 for Stage 2 only), coordinates both arms zero-shot on an unseen **Piper** dual-arm platform (long-horizon cooking task), and exhibits **one-shot skill transfer** (arranging a bare-stem sunflower and writing **ETA** on a whiteboard after seeing only the digit `2` once).

## Model Weights & Inference Serving ([HuggingFace Collection](https://huggingface.co/collections/OpenMOSS-Team/openeta))

| Artifact | Type / Precision | Purpose | HuggingFace Repository |
|---|---|---|---|
| **ETA0-27B** | Model · BF16 (27.8B) | **Official release** (Stage 1 + Stage 2 JSON Step 2279, Qwen3.8-27B derivative; primary checkpoint evaluated in `arXiv:2612.40976`) | [OpenMOSS-Team/ETA0-27B](https://huggingface.co/OpenMOSS-Team/ETA0-27B) |
| **ETA0-preview-27B-1204** | Model · BF16 (27.4B) | Continued-training XML tool-call preview checkpoint (+1,575 steps from step6000; aligned with dual-system v2 `xml_action` protocol) | [OpenMOSS-Team/ETA0-preview-27B-1204](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204) |
| **ETA0-preview-27B-1204-NVFP4** | Model · NVFP4 / FP8 (~22.9 GB) | Mixed-precision quantized `1204` checkpoint (NVIDIA Model Optimizer 0.48.0; **single-GPU RTX 5090 local deployment**) | [OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4) |
| **ETA0-preview-27B-1204-DFlash2** | Draft · BF16 (~1.92B / 3.85 GB) | Adapted DFlash2 speculative decoding draft for both `ETA0-preview-27B-1204` (BF16) and `ETA0-preview-27B-1204-NVFP4` | [OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2) |
| **ETA0-preview-27B** | Model · BF16 (27.4B) | Earlier Stage-1 preview checkpoint (step6000) | [OpenMOSS-Team/ETA0-preview-27B](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B) |
| **ETA0-preview-27B-DFlash2** | Draft · BF16 (~1.92B / 3.85 GB) | Companion DFlash2 speculative decoding draft for `ETA0-preview-27B` | [OpenMOSS-Team/ETA0-preview-27B-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-DFlash2) |
| **ETA0-PostTraining-Data** | Dataset · Parquet | Simulation portions of the official ETA0 Stage 1 & Stage 2 post-training recipes (`stage1_curated_v4_sim`, `stage1_theme4_sim`, `stage2_kimi_json`, `stage2_kimi_xml`) | [OpenMOSS-Team/ETA0-PostTraining-Data](https://huggingface.co/datasets/OpenMOSS-Team/ETA0-PostTraining-Data) |

This repository ships a portable, cluster-agnostic launcher [deploy/serve_vllm.py](deploy/serve_vllm.py) that detects local NVIDIA GPUs and VRAM, selects tensor parallelism and context length automatically, verifies multimodal inference with a 512×512 visual canary, and writes a private `client.json`:

```bash
# Option 1: Official ETA0-27B BF16 via standard vLLM (auto TP and context length)
python3 deploy/serve_vllm.py --model OpenMOSS-Team/ETA0-27B

# Option 2: Single-GPU RTX 5090 local deployment (NVFP4 + DFlash2 speculative decoding)
python3 deploy/serve_vllm.py \
  --model OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4 \
  --draft OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2
```

See the [27B Serving Guide](docs/serving.md) for single-RTX-5090 / multi-GPU profiles, quantization options, `--dry-run` inspection, and remote access.

## One-Prompt Deployment for Coding Agents

Send this prompt directly to any coding agent with terminal access (Claude Code, Codex, Cursor, Antigravity, etc.):

> Clone `OpenMOSS/OpenETA` and follow the README to deploy and verify ETA0 System on my machine: first inspect my OS, GPU/VRAM, Python, and rendering environment without assuming any specific hardware or serving stack; then based on my actual 27B setup (reusing an existing OpenAI-compatible endpoint, launching 27B locally or remotely with `deploy/serve_vllm.py` using standard vLLM or DFlash2, or verifying with the offline interactive demo if no 27B server is ready yet), ask me only for the missing required configuration, complete setup, run one end-to-end request (preferring `--gate` browser handoff review when available), and report back the detected environment, deployment path, enabled features, native benchmark goal, success flag, and receipt path.

### Coding Agent Deployment Decision Matrix (Hardware-Agnostic)

After inspecting the host (`uname`, `nvidia-smi` / Apple Silicon, Python / `uv`, network access, and existing endpoints), choose the matching path:

| Scenario | Host & Prerequisites | Recommended Path |
|---|---|---|
| **A. Existing reachable 27B service** | Any Linux / macOS machine with access to a local, LAN, or cloud 27B endpoint | Point `ETA0_EXECUTOR_CLIENT` to a private `client.json` and run `python3 deploy/first_run.py --gate 8765` |
| **B. Deploy 27B on your own GPU(s) (vLLM / DFlash2)** | Single RTX 5090, single 80 GB GPU, or multi-GPU NVIDIA workstation/server | Launch [deploy/serve_vllm.py](deploy/serve_vllm.py) (see [Serving Guide](docs/serving.md)) to auto-configure GPU settings and emit `client.json`; the runner adapts to the served context length (falling back to local token estimation if `/tokenize` is absent; add `--strict-serving-profile` to enforce pinned `262144`), then follow Path A |
| **C. No 27B server yet / laptop preview** | macOS / Linux / CPU-only machine, or verifying install & GUI flow first | Run the offline interactive workflow below: `examples/request_demo.py --gate 8765` |

### First Real LIBERO Request

Requires a reachable 27B OpenAI Chat Completions endpoint (exact token accounting via vLLM `/tokenize` when available, automatic conservative local estimation otherwise), Git, and `uv`. Offscreen rendering depends on platform:
- **Headless Linux**: defaults to Mesa offscreen rendering (`MUJOCO_GL=osmesa`; on Ubuntu install `libosmesa6` and `libgl1`), or set `MUJOCO_GL=egl` on GPU hosts.
- **macOS**: uses native OpenGL; Mesa is not required.

Run from the repository root (browse the built-in 40 LIBERO tasks with `--list-tasks` or preview the resolved command with `--dry-run`; see [examples/client.example.json](examples/client.example.json) and [examples/upper.example.json](examples/upper.example.json) for config schemas, and protect private files with `chmod 600`):

```bash
# Browse built-in tasks or preview a declarative run profile
python3 deploy/first_run.py --list-tasks --suite libero_goal
python3 deploy/first_run.py --profile configs/profiles/libero_goal_drawer.json --dry-run

# Run a real LIBERO request
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/first_run.py --profile configs/profiles/libero_object_default.json --gate 8765
```

The launcher creates a cached Python 3.11 environment, caches simulation package installation by dependency fingerprint (subsequent runs start offline without reinstalling; pass `--reinstall` to refresh), and fetches the pinned LIBERO revision. First-time setup requires access to GitHub and Python package indexes (Linux automatically uses the PyTorch CPU index). Set `ETA0_SIM_PYTHON` and `ETA0_LIBERO_ROOT` to reuse existing installations, and `ETA0_CACHE` to customize the cache root. Defaults to `libero_object` task 0, initial state 5, writing to a fresh `outputs/first-request-*` directory.

| Private Configuration | Enabled Capabilities |
|---|---|
| `ETA0_EXECUTOR_CLIENT` | Autonomous 27B execution; JSON with `base_url`, `model`, `api_key`, optional `max_model_len`, `api_style` (`"vllm"` or `"openai"`) |
| Add `ETA0_UPPER_CONFIG` (or `ETA0_UPPER_BASE_URL`/`MODEL`/`API_KEY`) | Visual upper-layer clarification & goal grounding; JSON may set `allowed_returned_models` |
| Add `ETA0_DEMO_LIBRARY` | Retrieval of verified successful demonstrations; path to `library.json` |
| Optional `--profile` / `--skills-dir` / `--skill` | Declarative task profiles & SHA-256 verified read-only Markdown skill cards (see [skills/](skills/), keeping strict Tool/Skill separation) |

**Visual GUI Gate**: Run `python3 deploy/first_run.py --gate 8765` and open the full session URL (including the `#<token>` fragment) printed in the terminal. On remote hosts, forward the port first via `ssh -N -L 8765:127.0.0.1:8765 <ssh-alias>`. The console provides a 5-stage pipeline stepper, aligned dual-camera viewports with click-to-zoom lightbox, scene telemetry, clarification thread, instruction diff badge with one-click restore, demo example toggle, **live execution camera updates with a safe stop button**, and copyable verification receipts. Omit `--gate` for direct headless execution.

## Local Offline Preview

Requires Python 3.10+. The offline example pairs a scripted upper model with a two-step simulated robot (attempt 1 executes one step; attempt 2 continues from the resulting state). Inspect `RESULT.json` and `events.jsonl` in the output directory.

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/python examples/request_demo.py --output outputs/first-request
# Optional: answer clarification and review handoff in the browser GUI
.venv/bin/python examples/request_demo.py --gate 8765 --output outputs/gui-demo
.venv/bin/python -m pytest -q
```

LIBERO task semantics and passive completion feedback are bundled in `eta0.libero_bench`; no private Git access is required. See the [bundled runtime provenance](eta0/libero_bench/UPSTREAM.md).

## Repository Branches & Ecosystem

| Branch / Repo | Scope |
|---|---|
| `main` (current) | **ETA0-27B & ETA0 System (2026-11-30 / 2026-12-08)**: `eta0/` runtime, dual-system v2 (`research/`), vLLM/DFlash2 serving, GUI Gate, LIBERO evaluation, profiles & read-only skill cards |
| [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) | **2026-10-16 Release**: RoboDojo v112 Codex CLI harness and interim human-assisted RSI experiments |
| [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) | **2026-09-06 Release**: Archived Stage 2 general multi-tool Agent Harness (35 MCP tool contracts, TUI, MetaWorld/ManiSkill/RoboCasa/BEHAVIOR/Genesis) |
| [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) | **2026-08-03 Release**: OpenETA for Codex — lightweight Codex TUI integration for LIBERO |
| [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack) | **2026-07-27 Release**: Real-robot deployment stack and hardware interfaces (UR5e / RealSense) |
| [`OpenMOSS/OpenETA-RL`](https://github.com/OpenMOSS/OpenETA-RL) | Standalone embodied agent RLVR core (PEAR Top-K, TIS, GRPO, Signed Rebalance), Clean MCP evaluation across 5 coding harnesses & multi-benchmark simulators, and 1 kHz Franka FR3 real-robot runtime |
| [`OpenETA7/ETA-Harness`](https://github.com/OpenETA7/ETA-Harness) | Sibling multi-embodiment & real Franka/DROID repository (`readback → preview → execute`, PiPER, Galaxea R1 Pro); shares the pluggable `eta0/harness.py` loop |

## Advanced CLI & Multi-Mode Evaluation

To invoke the LIBERO runner directly (e.g., 27B-only `base` mode or legacy `teacher` / `judge` advisory modes), pass any private `client.json` produced by [deploy/serve_vllm.py](deploy/serve_vllm.py) or your own OpenAI-compatible 27B endpoint:

```bash
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode base --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-base
```

For upper multimodal models via environment variables, provide `ETA0_UPPER_BASE_URL` (ending in `/v1`), `ETA0_UPPER_MODEL`, and `ETA0_UPPER_API_KEY` (or pass `--boyue-config /path/to/upper.json` matching [examples/upper.example.json](examples/upper.example.json)). Transient upper-API failures (timeouts, disconnects, HTTP 408/429/5xx) retry up to 4 times on the exact same frames while the robot remains stationary:

```bash
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode teacher --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-teacher
```

Use `--planner`, `--supervisor`, `--teacher` (and `--no-*`) to compose legacy advisory roles, `--instruction` to override wording, and `--recover-length` to attempt one direct generation after truncated thinking. See [docs/executor-led.md](docs/executor-led.md), [docs/libero40.md](docs/libero40.md), and [docs/attempt-design-2026-11-24.md](docs/attempt-design-2026-11-24.md) for architecture details and paired 40-task evaluation. Other benchmarks can integrate directly via `harness.run(benchmark, policy, ...)`.

## Acknowledgements

OpenETA's initial simulator integrations were migrated and adapted from
[RLinf](https://github.com/RLinf/RLinf). The project builds on the open-source robotics and
inference ecosystems around LIBERO, MuJoCo, robosuite, MetaWorld, ManiSkill, RoboCasa, BEHAVIOR,
vLLM, DFlash2, and OpenETA-Benchmark, as well as upstream perception and manipulation tools such as
SAM 3, UniDepth, AnyGrasp, AnyPlace, Contact-GraspNet, GraspGenX, and Molmo.

## Community

<p align="center">
  <img src="https://raw.githubusercontent.com/SII-ZhangYiFei/group-qr/main/group.png" alt="OpenETA WeChat community" width="240">
</p>

Join the OpenETA community on WeChat (微信技术交流群). Scan the QR code to enter.

## Citation and License

If you find OpenETA useful in your research, please cite:

```bibtex
@misc{zhang2026eta0emergencerobotuse,
      title={$\eta_0$: On the Emergence of Robot Use Capabilities in Agentic Models},
      author={Yifei Zhang and Zezheng Huai and Jinhao Wu and Yitong Chen and Yubang Wang and Yang Wang and Changyi Li and Yuhao Xu and Haocheng Xu and Jiahao Lu and Shicheng Fang and Sixian Li and Haozhe Zhang and Xuyang Ge and Lei Xiao and Pengfang Qian and Qiming Fan and Yikang Zhou and Jingjing Gong and Yang Gao and Jing Huo and Jie Tang and Hechang Chen and Yuxin Wang and Kai Lv and Xipeng Qiu},
      year={2026},
      eprint={2612.40976},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.40976}
}

@misc{chen2026etanewagenticparadigm,
      title={ETA: A New Agentic Paradigm for Embodied Tasks},
      author={Yitong Chen and Zezheng Huai and Sixian Li and Yubang Wang and Haozhe Zhang and Yifei Zhang and Hechang Chen and Jingjing Gong and Yu-Gang Jiang and Xipeng Qiu},
      year={2026},
      eprint={2608.03924},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2608.03924}
}
```

OpenETA is licensed under the [Apache License 2.0](LICENSE). Third-party components and migrated
code remain subject to their respective upstream licenses and retained source-file notices.

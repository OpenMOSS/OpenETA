# OpenETA

<p align="center">
  <img src="docs/assets/openeta-header-libero-merged.png" alt="OpenETA — 具身任务智能体" width="100%">
</p>

[English](README.md) · **简体中文** · [日本語](README.ja.md)

[📄 论文 (η₀)](https://arxiv.org/abs/2612.40976) ·
[📄 论文 (ETA)](https://arxiv.org/abs/2608.03924) ·
[🌐 项目主页](https://openmoss.ai/OpenETA/) ·
[🤗 模型权重 (HuggingFace)](https://huggingface.co/collections/OpenMOSS-Team/openeta) ·
[💻 GitHub](https://github.com/OpenMOSS/OpenETA)

[![Papers with Code: LIBERO-Pro](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge.svg?eval=53288&live=1)](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge-link?eval=53288)

> **一种将智能从数字世界迁移到物理世界的全新智能体范式。**

物理智能的本质，是与世界形成闭合的因果循环：理解当前状态，采取行动改变它，观察真实结果，更新底层信念，并在持续交互中积累经验。前沿智能体模型已经开始在数字领域展现这种能力：它们围绕目标进行推理、调用工具、检查执行结果，并通过反馈完成长程任务。它们仍然缺少的，是一种将这一循环可靠地延伸到物理世界的方法。

OpenETA 将从数字智能体（Digital Agent）到物理智能体（Physical Agent）的转变探索为一种新范式。它不把具身智能简化为单一的观测到动作模型，而是将智能体置于世界的因果链中，使感知、行动、验证与学习成为一个连续过程。智能由此超越对数字信息的处理，开始理解并改变现实。

在这一范式下，当前 `main` 分支发布 **ETA0 System**——围绕开源 **ETA0-27B** 具身模型打造的轻量请求级工作台与推理运行时。27B 接收用户完整目标，在一轮内自主观察、规划、调用原生进度查询（`check_task_completion`）并执行连续动作；可选上层多模态模型仅在轮次边界介入，负责必要澄清、指令改写、轨迹示例或只读 Skill 卡片选择及失败轮后修订。原 Stage 2 通用多工具框架已完整归档至 [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) 分支。

[27B 模型部署（vLLM / DFlash2）](docs/serving.md) · [请求级运行与双系统对照](docs/request-harness.md) · [进度查询配对消融](docs/progress-query-ablation.md) · [旧版轮内监督策略](docs/executor-led.md) · [基座使用说明](docs/base-harness.md)

## 最新动态

- **2026-12-25** — **[OpenETA-RL](https://github.com/OpenMOSS/OpenETA-RL)：** 正式发布独立的具身智能体 RLVR 训练、标准化评测与真机控制框架，基于**默认透明、仅黑名单**工作区、**Clean MCP** 控制接口与内核级 Landlock + UID 隔离，原生支持 5 种开源 Coding Harness（`pi`、`codex`、`kimi_code`、`opencode`、`deepseek_harness`）。仓库提供算力无关的 RLVR 核心算法（PEAR Top-K Score Centering、Token 级 TIS、无方差归一化 GRPO、等权重 `episode_token_mean` 与 Signed Rebalance）、多基准仿真环境（LIBERO / LIBERO-Pro / RoboSuite / RoboCasa / RoboTwin 2.0 / VLABench）以及 1 kHz Franka FR3 真机控制运行时。

- **2026-12-08** — **双系统 v2 与 `eta0/` 包结构整理（`main`）：** 完成代码仓库结构清理（核心模块归入 `eta0/` 包、辅助脚本归入 `scripts/`），并合入最新验证通过的双系统 v2 框架（`research/`）：包含选择性快速路由、语用澄清与指令落地、停滞触发视觉诊断交接、4-Block 前缀稳定阶段压缩、1.5s MuJoCo 物理释放审计，以及针对已发布权重 [`OpenMOSS-Team/ETA0-preview-27B-1204`](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204) 的原生 XML 动作协议对齐。

- **2026-11-30** — **ETA0-27B 与 ETA0 System（新 `main`）：** 正式开源 **ETA0-27B** 主模型及配套 **DFlash2** 投机解码草稿权重（支持**单卡 RTX 5090 本地高速开箱部署**），同步发布轻量化请求级交接工作台：通用启动器 `deploy/serve_vllm.py`（支持标准 vLLM 与 DFlash2）、自适应长程上下文压缩、带实时双视角画面与安全停止按钮的浏览器 **GUI Gate**、声明式任务 Profile 与 SHA-256 只读 Skill 卡片，以及不预设硬件的一句话 Coding Agent 部署方案。原 Stage 2 多工具框架已归档至 [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) 分支。

- **2026-10-16** — **RoboDojo 测试与人类参与的 Harness RSI：** 发布
  [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) 分支，
  支持通过 Codex CLI 测试 RoboDojo，并提供版本化任务说明补充、粗粒度原生完成反馈和实际夹指碰撞几何。
  在 42 项任务上使用 **GPT-6 Astra / high**，阶段性累计成功覆盖率为
  **54.8% Pass@1 → 64.3% RSI Pass@2 → 66.7% RSI Pass@3**。
  这是人类参与、跨版本修订的累计结果；未完成及尚未补齐的尝试暂按未成功计入，
  不代表最终 RSI Pass@n 成功率或固定版本独立采样 pass@k。
  [使用指南](https://github.com/OpenMOSS/OpenETA/blob/release/2026-10-16-robodojo-v112-rsi/docs/robodojo-v112.md)
  · [统计口径与逐项结果](https://github.com/OpenMOSS/OpenETA/blob/release/2026-09-06-stage2-mcp-harness/docs/robodojo-rsi-results.md)

  ![RoboDojo 阶段性 RSI 累计成功覆盖率](docs/assets/robodojo-rsi-progress-20261016.png)

- **2026-09-06** — **Stage 2 Agent Harness：** 发布 Stage 2 闭环具身智能体 Harness（现归档于
  [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) 分支），新增 35
  个经过验证的工具契约、支持持久化 Rollout 的有界多模态上下文、统一评测入口、具备可达性与碰撞感知的运动能力，以及
  Human VLM 人工操作工作台。

- **2026-08-03** — **OpenETA for Codex：** 发布
  [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) 分支，通过六个类型化工具与版本化
  Operator 上下文将 Codex TUI 接入 LIBERO。使用 `gpt-5.6-sol`（medium reasoning effort），Codex + OpenETA
  在全部 130 个 LIBERO 任务上取得 **70.8% Pass@1** 和 **90.0% Pass@5**。

- **2026-07-27** — **真机部署：** 发布
  [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack)
  分支，其中包含真机部署栈、硬件接口和物理智能体工具。

- **2026-07-25** — **物理世界 Hello World：** OpenETA 首次公开发布，将智能体循环从数字领域延伸至物理世界。

## 核心评测结果（[技术报告 arXiv:2612.40976](https://arxiv.org/abs/2612.40976)）

### 仿真基准评测（共 1,640 次评测）

| 模型 | LIBERO (400) | LIBERO-Pro (1,000) | RoboCasa Cosmos (240) | LIBERO-10 (100) | LIBERO-Pro-10 (250) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B Base | 18.0% | 17.2% | 25.0% | 10.0% | 9.6% |
| Kimi K3.1 Pro（教师模型†） | 64.0% | 62.3% | 28.5% | 45.0% | 39.6% |
| PEAR（27B RL） | 72.0% | 61.5% | 33.8% | 47.0% | 34.8% |
| Stage 1（392 万条具身预训练） | 68.3% | 64.3% | 35.0% | 42.0% | 39.2% |
| Stage 2 only（仅 2,083 条 LIBERO 轨迹） | 85.5% | 79.9% | 50.4% | 63.0% | 51.2% |
| **η₀ / ETA0-27B（完整 S1+S2）** | **88.5%** | **82.0%** | **53.3%** | **69.0%** | **51.6%** |

- **LIBERO-Pro 五维扰动鲁棒性**：η₀ 总体达 **82.0%**（显著领先 VLA 模型 $\pi_0$ / OpenVLA / $\pi_{0.5}$ 的 44.0%–53.0% 与世界动作模型 Cosmos Policy / Fast-WAM 的 45.6%–51.4%）；在需要重规划的 **Task 目标变化** 上取得 **81.0%**（对比 VLA 的 0.0%–0.8%），在 **Position 位置偏移** 上取得 **82.0%**（对比 VLA 的 0.0%–20.8%）。单任务 10 分钟内即可解出 **668 / 1,000**（66.8%），820 次成功评测平均耗时 7.48 分钟（中位数 4.02 分钟）。
- **零样本真机迁移与单样本技能迁移**：无需任何真机微调，η₀ 在 Franka 单臂上完成 **29 / 30** 次实验（木块抓取 **10/10**、食物抓取 **10/10**，对比 Qwen Base 仅 1/20；多物体规则分类 **4/5**；抓取中途目标位移恢复 **5/5**，Stage 2 only 同样 **5/5**），零样本迁移至未见过构型的 **Piper 双臂平台** 完成长程双臂协同烹饪任务，并在无权重更新条件下展现出**单样本技能迁移**（插花任务自适应抓取裸花茎，白板仅示范一次写数字 `2` 后自主写出 **ETA**）。

## 模型权重与推理部署（[HuggingFace 合集](https://huggingface.co/collections/OpenMOSS-Team/openeta)）

| 资产 | 类型 / 精度 | 定位与说明 | HuggingFace 仓库 |
|---|---|---|---|
| **ETA0-27B** | 模型 · BF16 (27.8B) | **正式发布版本**（Stage 1 + Stage 2 JSON Step 2279，基于 Qwen3.8-27B；对应 `arXiv:2612.40976` 主评测权重） | [OpenMOSS-Team/ETA0-27B](https://huggingface.co/OpenMOSS-Team/ETA0-27B) |
| **ETA0-preview-27B-1204** | 模型 · BF16 (27.4B) | XML 工具调用续训预览权重（step6000 后续训 1,575 步，对齐双系统 v2 `xml_action` 协议） | [OpenMOSS-Team/ETA0-preview-27B-1204](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204) |
| **ETA0-preview-27B-1204-NVFP4** | 模型 · NVFP4 / FP8 (~22.9 GB) | `1204` 混合精度量化版本（NVIDIA Model Optimizer 0.48.0，**支持单卡 RTX 5090 本地高速部署**） | [OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4) |
| **ETA0-preview-27B-1204-DFlash2** | 草稿模型 · BF16 (~1.92B / 3.85 GB) | 适配 `ETA0-preview-27B-1204`（BF16）与 `1204-NVFP4` 的 DFlash2 投机解码草稿权重 | [OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2) |
| **ETA0-preview-27B** | 模型 · BF16 (27.4B) | 早期 Stage 1 具身预训练预览权重（step6000） | [OpenMOSS-Team/ETA0-preview-27B](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B) |
| **ETA0-preview-27B-DFlash2** | 草稿模型 · BF16 (~1.92B / 3.85 GB) | 配套 `ETA0-preview-27B` 的 DFlash2 投机解码草稿权重 | [OpenMOSS-Team/ETA0-preview-27B-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-DFlash2) |
| **ETA0-PostTraining-Data** | 数据集 · Parquet | ETA0 正式 Stage 1 与 Stage 2 后训练仿真配方数据（`stage1_curated_v4_sim`、`stage1_theme4_sim`、`stage2_kimi_json`、`stage2_kimi_xml`） | [OpenMOSS-Team/ETA0-PostTraining-Data](https://huggingface.co/datasets/OpenMOSS-Team/ETA0-PostTraining-Data) |

本仓库提供无内网路径硬编码的通用启动脚本 [deploy/serve_vllm.py](deploy/serve_vllm.py)，自动按本地 GPU 数量与显存配置 TP 和上下文长度、完成 512×512 视觉验收并生成 `client.json`：

```bash
# 方案 1：正式版 ETA0-27B（BF16 标准 vLLM，自动按卡数配置 TP 与上下文）
python3 deploy/serve_vllm.py --model OpenMOSS-Team/ETA0-27B

# 方案 2：单卡 RTX 5090 本地高速部署（NVFP4 量化 + DFlash2 投机解码）
python3 deploy/serve_vllm.py \
  --model OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4 \
  --draft OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2
```

更多单卡 RTX 5090 / 多卡参数、量化选项、`--dry-run` 预览与跨机访问说明见[27B 模型部署指南](docs/serving.md)。

## 给 coding agent 的部署提示词

把下面这句话直接发给任意有终端权限的 coding agent（如 Claude Code、Codex、Cursor、Antigravity 等）：

> 请克隆 OpenMOSS/OpenETA 并按 README 帮我部署和跑通 ETA0 System：先检测我当前设备的系统、GPU/显存、Python 与渲染环境，不要假定我使用哪类设备或推理框架；再根据我实际的 27B 模型条件（复用已有 OpenAI 兼容服务、使用 deploy/serve_vllm.py 在本地或远程 GPU 上以标准 vLLM 或 DFlash2 启动 27B，或暂未部署 27B 时先用离线演示验证）只向我询问缺失的必要配置，完成安装后跑通一次完整请求（优先开启 `--gate` 浏览器交接界面），最后向我汇报检测到的环境、部署路径、实际启用的功能、环境验证目标、成功标记和回执路径。

### Coding Agent 部署路径决策（不预设硬件）

Agent 读取本节后，应先执行环境探测（OS、`nvidia-smi` / Apple Silicon、Python / `uv`、网络连通性及已有端点），再按用户实际情况选择对应路径：

| 场景 | 适用设备与前提 | 推荐执行路径 |
|---|---|---|
| **A. 已有可访问的 27B 服务** | 任意 Linux / macOS 机器，能访问本机、局域网或云端 27B 端点 | 将端点写入私有 `client.json`，运行 `python3 deploy/first_run.py --gate 8765` |
| **B. 在自有 GPU 上部署 27B（标准 vLLM / DFlash2）** | 单卡 RTX 5090、单卡 80 GB 或多卡 NVIDIA GPU 工作站/云主机 | 运行 [deploy/serve_vllm.py](deploy/serve_vllm.py)（见[部署指南](docs/serving.md)），自动探测 GPU 并输出 `client.json`；执行器自动适配上下文长度（无 `/tokenize` 时回退本地估算，科研复现可加 `--strict-serving-profile`），再按路径 A 运行 |
| **C. 暂无 27B 服务 / 笔记本尝鲜** | macOS / Linux / 纯 CPU 环境，或先验证安装与 GUI 交互 | 运行下方「本地体验」中的离线工作流 `examples/request_demo.py --gate 8765` |

### 首个真实 LIBERO 请求

需要可访问的 27B OpenAI Chat Completions 服务（有 vLLM `/tokenize` 时精确计费压缩，无该接口时自动启用本地保守估算）、Git 和 `uv`。渲染依赖按平台区分：
- **Linux 无头仿真机**：默认使用 Mesa 离屏渲染（`MUJOCO_GL=osmesa`，Ubuntu 需安装 `libosmesa6`、`libgl1`）；若有可用 GPU 也可显式设置 `MUJOCO_GL=egl`。
- **macOS**：使用系统原生图形框架，无需安装 Mesa。

从仓库根目录运行（可先用 `--list-tasks` 浏览 40 个内置 LIBERO 任务，或用 `--dry-run` 预览完整命令而不启动仿真；配置格式参考 [examples/client.example.json](examples/client.example.json) 与 [examples/upper.example.json](examples/upper.example.json)，私有文件建议 `chmod 600`）：

```bash
# 查看任务列表或通过声明式 Profile 预览
python3 deploy/first_run.py --list-tasks --suite libero_goal
python3 deploy/first_run.py --profile configs/profiles/libero_goal_drawer.json --dry-run

# 执行真实 LIBERO 请求
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/first_run.py --profile configs/profiles/libero_object_default.json --gate 8765
```

启动器在用户缓存中创建 Python 3.11 环境、按依赖指纹缓存安装仿真依赖（后续运行无需重复联网，加 `--reinstall` 可强制刷新）并拉取固定版本的 LIBERO 资产。首次安装需要访问 GitHub 与 Python 包源（Linux 下自动使用 PyTorch CPU 源）。设置 `ETA0_SIM_PYTHON`、`ETA0_LIBERO_ROOT` 可复用已有的解释器和固定版本资产；缓存目录可用 `ETA0_CACHE` 指定。默认使用 LIBERO-Object 的第 0 个任务、初态 5，每次写入新的 `outputs/first-request-*`，任务未完成也会报告原因。

| 私有配置 | 启用的功能 |
|---|---|
| `ETA0_EXECUTOR_CLIENT` | 27B 自主执行；JSON 含 `base_url`、`model`、`api_key`，可选 `max_model_len`、`api_style`（`"vllm"` 或 `"openai"`） |
| 再提供 `ETA0_UPPER_CONFIG`（或 `ETA0_UPPER_BASE_URL`/`MODEL`/`API_KEY`） | 视觉上层澄清和改写；JSON 可指定 `allowed_returned_models` |
| 再提供 `ETA0_DEMO_LIBRARY` | 从成功轨迹库选择示例；值为 `library.json` 路径 |
| 可选 `--profile` / `--skills-dir` / `--skill` | 加载声明式任务配置与 SHA-256 校验的只读 Markdown Skill 操作卡（如 [skills/](skills/)，遵循 Tool/Skill 严格分离原则） |

**打开可视化 GUI Gate**：运行 `python3 deploy/first_run.py --gate 8765`，在浏览器打开终端打印的完整会话链接（含 `#` 后的会话令牌）。若在远程机器运行，先在本地电脑执行 `ssh -N -L 8765:127.0.0.1:8765 <远程机器 SSH 别名>`。界面提供 5 阶段流程进度条、等高双相机放大检视、场景遥测信息、多轮澄清对话、指令改写对比与一键恢复、轨迹示例开关、**运行期实时双相机画面与安全停止按钮**以及可一键复制的验收回执。省略 `--gate` 即可直接执行；带上层且无交互终端时，待答澄清会随回执返回。

## 本地体验

需要 Python 3.10 或以上版本。下面的离线示例使用脚本模型与两步模拟机器人。第一轮只够执行一个动作，第二轮从上次位置续做。打开输出目录的 `RESULT.json` 和 `events.jsonl` 可查看澄清、轮次、终止原因与调用数。

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/python examples/request_demo.py --output outputs/first-request
# 可选，在浏览器中回答脚本问题并审阅这次交接
.venv/bin/python examples/request_demo.py --gate 8765 --output outputs/gui-demo
.venv/bin/python -m pytest -q
```

LIBERO 任务语义和被动完成度反馈已内置于 `eta0.libero_bench`，安装无需私有 Git 权限。详见[内置运行时来源说明](eta0/libero_bench/UPSTREAM.md)。

## 仓库分支与生态导航

| 分支 / 仓库 | 定位与内容 |
|---|---|
| `main`（当前） | **ETA0-27B 与 ETA0 System（2026-11-30 / 2026-12-08）**：`eta0/` 运行时、双系统 v2（`research/`）、vLLM/DFlash2 推理启动器、GUI Gate、LIBERO 评测、声明式 Profile 与只读 Skill 卡片 |
| [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) | **2026-10-16 Release**：RoboDojo v112 Codex CLI 评测与阶段性人类参与 RSI 实验 |
| [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) | **2026-09-06 Release**：归档的 Stage 2 通用多工具框架（35 个 MCP 工具契约、TUI、MetaWorld / ManiSkill / RoboCasa / BEHAVIOR / Genesis） |
| [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) | **2026-08-03 Release**：OpenETA for Codex — 轻量 Codex TUI 接入 LIBERO |
| [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack) | **2026-07-27 Release**：真机部署栈与硬件接口（UR5e / RealSense） |
| [`OpenMOSS/OpenETA-RL`](https://github.com/OpenMOSS/OpenETA-RL) | 独立具身智能体 RLVR 核心算法（PEAR Top-K / TIS / GRPO / Signed Rebalance）、5 种 Coding Harness 与多仿真基准 Clean MCP 评测及 1 kHz Franka FR3 真机运行时 |
| [`OpenETA7/ETA-Harness`](https://github.com/OpenETA7/ETA-Harness) | 同源多机型与 Franka/DROID 真机兄弟仓库（`readback → preview → execute`、PiPER、Galaxea R1 Pro），共享可插拔 `eta0/harness.py` 主循环 |

## 进阶 CLI 与多模式评测

如需直接调用底层 LIBERO 运行入口（例如纯 27B 的 `--mode base`，或旧版 `--mode teacher` / `--mode judge` 监督模式），可传入 [deploy/serve_vllm.py](deploy/serve_vllm.py) 生成或手动准备的私有 `client.json`：

```bash
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode base --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-base
```

使用多图商用/开源上层端点时，可通过环境变量提供 `ETA0_UPPER_BASE_URL`（以 `/v1` 结尾）、`ETA0_UPPER_MODEL` 和 `ETA0_UPPER_API_KEY`（或通过 JSON 配置文件指定，格式见 [examples/upper.example.json](examples/upper.example.json)）。上层 API 遇到超时、临时断连、限流或网关故障（HTTP 408/429/5xx）时会在同一组帧上最多重试 4 次（含首次共 5 次），等待期间机器人保持静止：

```bash
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode teacher --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-teacher
```

显式选择旧版 `--mode judge` 会开启长任务规划和停滞监督。使用 `--mode base --teacher` 可单独评估停滞后的示范；`--planner`、`--supervisor`、`--teacher` 及各自的 `--no-*` 可自由组合。`--instruction` 可覆盖用户措辞，`--recover-length` 可在思考被截断后尝试一次直接生成。新版默认加载 0.3.2 revised 指令并启用原生完成度查询。仿真环境接入、40 任务配对评测方法与历史设计提案见[接入说明](docs/executor-led.md)、[配对评测说明](docs/libero40.md)与[11 月 24 日设计提案](docs/attempt-design-2026-11-24.md)。其他 benchmark 可直接通过 `harness.run(benchmark, policy, ...)` 接入。

## 致谢

OpenETA 最初的模拟器集成迁移并改编自 [RLinf](https://github.com/RLinf/RLinf)。本项目建立在 LIBERO、MuJoCo、robosuite、MetaWorld、ManiSkill、RoboCasa、BEHAVIOR、vLLM、DFlash2 和 OpenETA-Benchmark 等开源机器人与推理生态系统之上，感知与操作能力同时受益于 SAM 3、UniDepth、AnyGrasp、AnyPlace、Contact-GraspNet、GraspGenX 和 Molmo 等项目。

## 社区

<p align="center">
  <img src="https://raw.githubusercontent.com/SII-ZhangYiFei/group-qr/main/group.png" alt="OpenETA 微信交流群" width="240">
</p>

欢迎加入 OpenETA 微信技术交流群，扫描上方二维码即可入群。

## 引用与许可证

如果 OpenETA 对你的研究有帮助，请引用：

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

OpenETA 采用 [Apache License 2.0](LICENSE) 许可。第三方组件和迁移的代码仍受各自上游许可证及保留的源文件声明约束。

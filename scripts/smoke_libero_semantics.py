"""Check an installed wheel's default LIBERO path with explicit simulator/model doubles.

Run from an isolated interpreter: python -I /path/to/this/script.py.
This checks packaging, semantic binding and passive completion wiring, not physics.
"""

import importlib.metadata
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import eta0
from eta0 import run as entry
from eta0.harness import Observation
from eta0.libero_bench.adapters import libero
from eta0.libero_bench.instructions import materialize_instruction
from eta0.libero_bench.packs import TaskPack, load_pack
from eta0.libero_semantics import PACK_SHA256
from eta0.tcp_overlay import CameraCalibration, RobotGeometry


def main():
    assert importlib.util.find_spec("openeta_bench") is None
    assert Path(eta0.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    requirements = importlib.metadata.requires("minimal-robot-harness") or []
    assert all(
        "git+" not in requirement and "openeta-bench" not in requirement
        for requirement in requirements
    )
    pack = load_pack("libero")
    assert pack.sha256 == PACK_SHA256 and pack.version == "0.3.2"
    assert len(pack.document["tasks"]) == 130
    key = "put_the_wine_bottle_on_the_rack"
    goal = pack.task(key)
    instances = []
    observation_id = "wheel-smoke-observation"

    with tempfile.TemporaryDirectory(prefix="openeta-wheel-smoke-") as folder:
        root = Path(folder)

        class Native:
            bddl_file_name = str(pack.source_path(root, goal["binding"]["task_source"]))
            parsed_problem = {"goal_state": [g["predicate"] for g in goal["native_goals"]]}
            done = False
            checks = 0

            def _eval_predicate(self, predicate):
                return self.done

            def _check_success(self):
                self.checks += 1
                return all(self._eval_predicate(g) for g in self.parsed_problem["goal_state"])

            def step(self):
                return self._check_success()

            def reward(self):
                return self._check_success()

        class Adapter:
            def __init__(self, *args, suite_name, **kwargs):
                self.instruction = goal["instruction"]["original"]["text"]
                self.meta = {"task_name": key, "suite": suite_name}
                self.native = Native()
                self.env = SimpleNamespace(env=self.native)
                instances.append(self)

            def observe(self):
                image = Image.new("RGB", (512, 512), "gray")
                camera = CameraCalibration(
                    K_image_px=[[500, 0, 256], [0, 500, 256], [0, 0, 1]],
                    T_reference_from_camera_optical=[
                        [1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ],
                    image_size_wh=[512, 512],
                    reference_frame="robot0_base",
                    observation_id=observation_id,
                    camera_name="wrist",
                    distortion_model="none",
                )
                robot = RobotGeometry(
                    tcp_reference_m=[0, 0, 1],
                    jaw_centers_reference_m=[[-0.01, 0, 1], [0.01, 0, 1]],
                    reference_frame="robot0_base",
                    observation_id=observation_id,
                    pose_origin="gripper0_grip_site",
                    units="m",
                )
                return Observation(image, image, camera, robot, {"note": "wheel smoke double"})

            def validate_action(self, action, observation):
                assert action == {"stage": "fake_step", "observation_id": observation_id}

            def execute(self, action):
                self.native.done = True
                self.native.step()
                return {"executed_ticks": 1}

            def success(self):
                return self.native.done

            def close(self):
                pass

        calls = 0

        def model(self, url, payload):
            nonlocal calls
            calls += 1
            stage = "check_task_completion" if calls == 1 else "fake_step"
            if calls == 2:
                receipt = json.loads(payload["messages"][-1]["content"][0]["text"])
                assert receipt["schema"] == "openeta_bench.completion.v1"
                assert receipt["status"] == "pending" and instances[0].native.checks == 0
            action = {"stage": stage, "observation_id": observation_id}
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(action),
                        },
                    }
                ]
            }

        client = root / "client.json"
        client.write_text(json.dumps({"base_url": "http://invalid.test/v1", "model": "fake"}))
        output = root / "episode"
        argv = [
            "eta0-run",
            "--mode",
            "base",
            "--suite",
            "libero_goal",
            "--task",
            "9",
            "--initial-index",
            "0",
            "--executor-client",
            str(client),
            "--output",
            str(output),
        ]
        with (
            patch.dict(
                sys.modules,
                {
                    "eta0.rollout_libero_minimal": SimpleNamespace(
                        ACTION_PROMPT="Use fake_step.", LiberoAdapter=Adapter
                    )
                },
            ),
            patch.object(TaskPack, "verify_sources", lambda *args: None),
            patch.object(libero, "require_method_source", lambda *args: None),
            patch.object(entry.ChatEndpoint, "count", lambda *args: 100),
            patch.object(entry.ChatEndpoint, "post", model),
            patch.dict("os.environ"),
            patch.object(sys, "argv", argv),
        ):
            os.environ.pop("ETA0_LIBERO_ROOT", None)
            entry.main()
        metadata = json.loads((output / "run.json").read_text())
        result = json.loads((output / "rollout/RESULT.json").read_text())
        assert metadata["pack_sha256"] == PACK_SHA256
        assert metadata["instruction_mode"] == "revised" and metadata["completion_query"]
        assert metadata["user_goal"] == materialize_instruction(pack, key, "revised")
        assert result["success"] and result["actions"] == result["completion_queries"] == 1
        assert calls == 2 and instances[0].native.checks == 1
    print(
        json.dumps(
            {
                "installed_wheel_default_libero_path": True,
                "private_benchmark_absent": True,
                "revised_instruction": True,
                "completion_query": True,
                "queries_add_native_evaluations": 0,
                "real_simulator": False,
                "real_model_requests": 0,
            }
        )
    )


if __name__ == "__main__":
    main()

import inspect
import json
import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "federated-task-baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE))

from federated_task.config import load_config, resolve_runtime_config, validate_config
from federated_task.federated_learning.client_main import main as client_main
from federated_task.federated_learning.client_manager_main import info as manager_info
from federated_task.federated_learning.server_main import main as server_main
from federated_task.local_training.data_preparation import (
    build_contract_probe,
    build_smoke_loaders,
    describe_input_features,
    load_inference_sample,
    load_partition,
)
from federated_task.local_training.model import build_model, run_model, validate_model_output
from federated_task.local_training.training import evaluate_model, train_model
from federated_task.runtime.model_release import normalize_evaluation, test_torch
from federated_task.tool_ai.tool import build_tool_smoke_payload, predict
from tools.build_release import build_manifest


class BaselineContractTest(unittest.TestCase):
    def test_generic_config_is_valid_and_has_no_mnist_contract(self):
        config = load_config()
        self.assertEqual(config["model_type"], "Pytorch")
        self.assertEqual(config["dataset"]["name"], "replace-with-dataset-name")
        self.assertEqual(config["server_evaluation"]["max_batches"], 8)
        self.assertFalse(config["server_evaluation"]["enabled"])
        self.assertNotIn("output_size", config["model"])
        config["local_training"]["batch_size"] = 0
        with self.assertRaisesRegex(ValueError, "batch_size"):
            validate_config(config)
        config = load_config()
        config["server_evaluation"]["max_batches"] = 0
        with self.assertRaisesRegex(ValueError, "server_evaluation.max_batches"):
            validate_config(config)

    def test_campaign_overlay_is_validated_and_normalized(self):
        config = load_config()
        source = {
            key: config[key]
            for key in (
                "schema_version", "random_seed", "model_type", "model", "dataset",
                "local_training", "federation", "monitoring",
            )
        }
        runtime = resolve_runtime_config(source, {
            "schemaVersion": 1,
            "rounds": 7,
            "clientsPerRound": 3,
            "strategy": {"name": "FedAvg", "parameters": {"fraction_fit": 0.8}},
        })
        self.assertEqual(runtime["num_rounds"], 7)
        self.assertEqual(runtime["clients_per_round"], 3)
        self.assertEqual(runtime["server"]["strategy"]["min_fit_clients"], 3)
        self.assertEqual(runtime["server"]["strategy"]["fraction_fit"], 0.8)
        with self.assertRaisesRegex(ValueError, "not supported"):
            resolve_runtime_config(source, {"strategy": "FedAdam"})

    def test_user_function_signatures_are_fixed(self):
        self.assertEqual(
            list(inspect.signature(build_model).parameters),
            ["config"],
        )
        self.assertEqual(
            list(inspect.signature(load_partition).parameters),
            ["dataset", "validation_split", "batch_size", "data_root", "seed", "download"],
        )
        self.assertEqual(
            list(inspect.signature(load_inference_sample).parameters),
            ["data_root", "index"],
        )
        self.assertEqual(
            list(inspect.signature(train_model).parameters),
            ["model", "loader", "epochs", "learning_rate", "device", "max_batches"],
        )
        self.assertEqual(
            list(inspect.signature(evaluate_model).parameters),
            ["model", "loader", "device", "max_batches"],
        )
        self.assertEqual(
            list(inspect.signature(predict).parameters),
            ["payload", "model_path"],
        )

    def test_blank_user_contracts_fail_explicitly(self):
        calls = [
            lambda: build_model({}),
            lambda: run_model(None, None),
            lambda: validate_model_output(None, {}),
            describe_input_features,
            lambda: load_inference_sample(".", 0),
            lambda: build_contract_probe(2),
            lambda: build_smoke_loaders(sample_count=8, batch_size=4, seed=42),
            build_tool_smoke_payload,
            lambda: predict({}),
            lambda: train_model(
                None,
                [],
                epochs=1,
                learning_rate=0.001,
                device=torch.device("cpu"),
            ),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaisesRegex(NotImplementedError, "Implement"):
                call()

    def test_evaluation_output_contract_is_generic(self):
        result = normalize_evaluation((0.5, 0.75, {"custom_score": 0.25}))
        self.assertEqual(result, (0.5, 0.75, {"custom_score": 0.25}))
        with self.assertRaisesRegex(ValueError, "metrics"):
            normalize_evaluation((0.5, 0.75, None))

    def test_release_manifest_contains_only_workspace_files(self):
        manifest = build_manifest()
        self.assertEqual(manifest["baseline"]["release_version"], "0.19.3")
        self.assertEqual(manifest["compatibility"]["agent_studio_task_schema"], 3)
        self.assertEqual(manifest["compatibility"]["fedops_participation"], "==1.1.30.20")
        paths = {entry["path"] for entry in manifest["files"]}
        by_path = {entry["path"]: entry for entry in manifest["files"]}
        self.assertIn("federated_task/task_readiness/check.py", paths)
        self.assertIn("federated_task/federated_learning/server_main.py", paths)
        self.assertIn("federated_task/federated_learning/client_main.py", paths)
        self.assertIn("federated_task/local_training/model.py", paths)
        self.assertIn("federated_task/tool_ai/manifest.json", paths)
        self.assertIn("model_release/manifest.json", paths)
        self.assertIn("federated_task/runtime/progress.py", paths)
        self.assertIn("requirements.txt", paths)
        self.assertFalse(any(path.startswith("tests/") or path.startswith("tools/") for path in paths))
        self.assertFalse(any("dist" in Path(path).parts for path in paths))
        self.assertFalse(any(any(part.startswith(".") for part in Path(path).parts) for path in paths))
        self.assertTrue(by_path["federated_task/local_training/model.py"]["editable"])
        self.assertTrue(by_path["federated_task/tool_ai/manifest.json"]["editable"])
        tool_source = (
            ROOT / "federated-task-baseline/federated_task/tool_ai/tool.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def build_tool_data_sample(data_root: str | Path, index: int = 0)", tool_source)
        self.assertIn("return load_inference_sample(data_root, index)", tool_source)
        self.assertTrue(by_path["requirements.txt"]["editable"])
        self.assertFalse(by_path["pyproject.toml"]["editable"])
        self.assertFalse(by_path["uv.lock"]["editable"])
        self.assertFalse(by_path["federated_task/federated_learning/client_main.py"]["editable"])
        self.assertFalse(by_path["federated_task/runtime/model_release.py"]["editable"])
        self.assertFalse(by_path["federated_task/runtime/progress.py"]["editable"])
        for entry in manifest["files"]:
            self.assertTrue((BASELINE / entry["path"]).is_file())

    def test_v15_runtime_uses_matching_cpu_torch_packages_without_owner_configuration(self):
        pyproject = (BASELINE / "pyproject.toml").read_text(encoding="utf-8")
        requirements = (BASELINE / "requirements.txt").read_text(encoding="utf-8")
        lockfile = (BASELINE / "uv.lock").read_text(encoding="utf-8")
        self.assertIn('name = "pytorch-cpu"', pyproject)
        self.assertIn('url = "https://download.pytorch.org/whl/cpu"', pyproject)
        self.assertIn('torch = [', pyproject)
        self.assertIn('torchvision = [', pyproject)
        self.assertIn("torch==2.8.0", requirements)
        self.assertIn("torchvision==0.23.0", requirements)
        self.assertIn("sys_platform == 'linux' or sys_platform == 'win32'", pyproject)
        self.assertIn('version = "2.8.0+cpu"', lockfile)
        self.assertIn('version = "0.23.0+cpu"', lockfile)
        self.assertIn('registry = "https://download.pytorch.org/whl/cpu"', lockfile)
        self.assertIn('default-groups = ["fedops-cpu"]', pyproject)
        for group, build in (("cuda", "cu128"), ("rocm", "rocm6.4"), ("xpu", "xpu")):
            self.assertIn(f'group = "fedops-{group}"', pyproject)
            self.assertIn(f'version = "2.8.0+{build}"', lockfile)
            self.assertIn(f'version = "0.23.0+{build}"', lockfile)

    def test_v15_runtime_remains_compatible_with_python_310(self):
        progress = (BASELINE / "federated_task/runtime/progress.py").read_text(encoding="utf-8")
        self.assertNotIn("from datetime import UTC", progress)
        self.assertIn("datetime.now(timezone.utc)", progress)

    def test_v15_server_evaluation_is_bounded_without_limiting_client_evaluation(self):
        self.assertEqual(list(inspect.signature(test_torch).parameters), ["max_batches"])
        server_main_source = (
            BASELINE / "federated_task/federated_learning/server_main.py"
        ).read_text(encoding="utf-8")
        client_main_source = (
            BASELINE / "federated_task/federated_learning/client_main.py"
        ).read_text(encoding="utf-8")
        self.assertIn("config.server_evaluation.max_batches", server_main_source)
        self.assertIn("prepare_validation_loader(config, gl_model_torch_validation)", server_main_source)
        self.assertIn("test_torch(", server_main_source)
        self.assertIn("test_torch()", client_main_source)

    def test_tool_manifest_is_valid_json_template(self):
        manifest = json.loads(
            (BASELINE / "federated_task/tool_ai/manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["features"], ["replace_with_feature_name"])
        self.assertEqual(manifest["input"]["jsonSchema"]["type"], "object")
        self.assertEqual(
            manifest["input"]["jsonSchema"]["required"],
            ["replace_with_feature_name"],
        )
        self.assertIn("description", manifest["output"])
        self.assertEqual(manifest["output"]["labels"], [])
        self.assertEqual(manifest["output"]["jsonSchema"]["type"], "object")
        self.assertEqual(manifest["output"]["jsonSchema"]["required"], ["prediction"])

    def test_fedops_client_and_server_entrypoints_are_present(self):
        self.assertTrue(callable(client_main))
        self.assertTrue(callable(server_main))

    def test_v15_manager_exposes_legacy_global_model_transport_alias(self):
        payload = manager_info()
        self.assertEqual(payload["GL_Model_V"], payload["global_model_version"])

    def test_v16_participation_keeps_task_id_server_discovery(self):
        source = (BASELINE / "federated_task/main.py").read_text(encoding="utf-8")
        self.assertIn('"FEDOPS_SERVER_MANAGER_URL": manager_url.rstrip("/")', source)
        # Read a supplied endpoint, never inject a hard-coded server address.
        self.assertNotIn('"FEDOPS_AGGREGATION_SERVER":', source)
        self.assertNotIn("FEDOPS_SERVER_HOST", source)
        self.assertNotIn('add_argument("--aggregation-server")', source)

    def test_participation_requires_explicit_destination_before_launch(self):
        from unittest.mock import patch
        from federated_task.main import _run_participation
        config = dict(task_id="test", runtime_key="test", data_root="/tmp/data",
                      server_manager_url="https://manager.example", manager_port=1111, client_port=1112)
        for server in ("", "  "):
            env = {"FEDOPS_CLIENT_PERFORMANCE_URL": "https://metrics.example",
                   "FEDOPS_AGGREGATION_SERVER": server}
            with patch.dict("os.environ", env, clear=True), patch("subprocess.Popen") as popen:
                with self.assertRaisesRegex(ValueError, "FEDOPS_AGGREGATION_HOST"):
                    _run_participation(config)
                popen.assert_not_called()

    def test_authoring_boundaries_are_visible_in_workspace_files(self):
        readme = (BASELINE / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Start here", readme)
        self.assertIn("## What can be edited", readme)
        self.assertIn("## Fixed Python contracts", readme)
        self.assertIn("requirements.txt", readme)
        self.assertIn("Open Data Folder", readme)
        self.assertIn(".local-data", readme)
        for relative in (
            "federated_task/local_training/model.py",
            "federated_task/local_training/data_preparation.py",
            "federated_task/local_training/training.py",
            "federated_task/tool_ai/tool.py",
        ):
            source = (BASELINE / relative).read_text(encoding="utf-8")
            self.assertIn("FEDOPS CONTRACT", source, relative)
        runtime_source = (BASELINE / "federated_task/runtime/model_release.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("FEDOPS RUNTIME FILE", runtime_source)
        self.assertNotIn("FEDOPS RUNTIME - DO NOT EDIT", (
            BASELINE / "federated_task/local_training/training.py"
        ).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

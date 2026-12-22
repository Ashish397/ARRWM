import hashlib
import json
from pathlib import Path

import pytest

from grids.eval import prepare_ode_step500_eval as prepare


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture(tmp_path: Path):
    context = "ego4d-test"
    runner = tmp_path / "ode_panel32_runner.py"
    runner.write_bytes(b"runner-v1")
    checkpoints = {}
    models = {}
    for model, objective in prepare.EXPECTED_OBJECTIVES.items():
        checkpoint = tmp_path / f"{model}.pt"
        checkpoint.write_bytes(f"checkpoint-{model}".encode())
        checkpoints[model] = checkpoint
        root = tmp_path / model
        root.mkdir()
        models[model] = {
            "path_template": str(root / f"{model}_{{context_id}}_{{action}}.mp4")
        }
        for action_index, action in enumerate(
            ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")
        ):
            video = root / f"{model}_{context}_{action}.mp4"
            contents = f"{model}-{context}-{action}".encode()
            video.write_bytes(contents)
            sidecar = {
                "model_id": model,
                "objective": objective,
                "context_id": context,
                "action": action,
                "panel_manifest_sha256": "panel-sha",
                "checkpoint_sha256": prepare._sha256(checkpoint),
                "student_checkpoint_embedded_step": 500,
                "runner_sha256": prepare._sha256(runner),
                "denoising_rungs": prepare.EXPECTED_DENOISING_RUNGS,
                "cache_fill": "three-real-chunk-clean-fill",
                "cache_chunks": 6,
                "generated_chunks": 40,
                "generated_pixel_frames": 480,
                "total_pixel_frames": 513,
                "first_generated_output_frame": 33,
                "output_fps": 16.0,
                "sampling_seed": 12345,
                "sampling_seed_action_invariant": True,
                "sampling_seed_model_invariant": True,
                "output_sha256": _sha(contents),
            }
            Path(str(video) + ".json").write_text(json.dumps(sidecar))
    payload = {
        "context_ids": [context],
        "panel_manifest_sha256": "panel-sha",
        "models": models,
    }
    return payload, checkpoints, runner


def test_step500_media_gate_verifies_checkpoint_and_runner_provenance(tmp_path: Path):
    payload, checkpoints, runner = _fixture(tmp_path)
    assert prepare.verify_media(
        payload, checkpoints=checkpoints, runner=runner
    ) == {"ours_kl4rung": 9, "ours_mse4rung": 9}

    sidecar = next((tmp_path / "ours_kl4rung").glob("*.mp4.json"))
    metadata = json.loads(sidecar.read_text())
    metadata["student_checkpoint_embedded_step"] = 400
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="embedded_step"):
        prepare.verify_media(payload, checkpoints=checkpoints, runner=runner)

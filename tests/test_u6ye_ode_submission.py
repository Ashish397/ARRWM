from __future__ import annotations

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SUBMITTER = ROOT / "sbatch" / "u6ye" / "submit_ode_step500_full.sh"
ACTIONS = ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")


def write_markers(root: Path, arm: str, *, omit: tuple[str, int] | None = None) -> None:
    directory = root / f"eval_step500_{arm}" / "shard_markers"
    directory.mkdir(parents=True)
    for action in ACTIONS:
        for node in range(8):
            if omit == (action, node):
                continue
            (directory / f"{action}.node{node}.COMPLETE").write_text(
                "complete\n", encoding="utf-8",
            )


def test_partial_generation_resubmits_only_missing_array_element_and_is_idempotent(
    tmp_path: Path,
) -> None:
    remote_root = tmp_path / "remote"
    code = tmp_path / "code"
    fake_bin = tmp_path / "bin"
    child = code / "sbatch" / "u6ye" / "submit_ode_step500_evaluation.sh"
    child.parent.mkdir(parents=True)
    fake_bin.mkdir()
    write_markers(remote_root, "kl", omit=("N", 7))
    write_markers(remote_root, "mse")

    child_log = tmp_path / "child.log"
    child.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        f"printf '%s|%s\\n' \"${{GEN_KL_JOB-}}\" \"${{GEN_MSE_JOB-}}\" >> {child_log!s}\n",
        encoding="utf-8",
    )
    child.chmod(0o755)

    sbatch_log = tmp_path / "sbatch.log"
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        "#!/bin/bash\n"
        f"printf '%s\\n' \"$*\" >> {sbatch_log!s}\n"
        "printf '72001\\n'\n",
        encoding="utf-8",
    )
    sbatch.chmod(0o755)
    squeue = fake_bin / "squeue"
    squeue.write_text(
        "#!/bin/bash\n"
        "case \"$*\" in *72001*) printf 'brics.u6ye|PENDING\\n';; esac\n",
        encoding="utf-8",
    )
    squeue.chmod(0o755)

    environment = os.environ.copy()
    environment.update({
        "PATH": f"{fake_bin}:{environment['PATH']}",
        "ODE_ROOT": str(remote_root),
        "ODE_CODE": str(code),
    })
    for _ in range(2):
        subprocess.run(
            ["bash", str(SUBMITTER)], cwd=ROOT, env=environment,
            text=True, capture_output=True, check=True,
        )

    calls = sbatch_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1
    assert "--array=71%48" in calls[0]
    assert "--export=ALL,ARM=local_kl" in calls[0]
    children = child_log.read_text(encoding="utf-8").splitlines()
    assert children == ["72001|", "72001|"]


def test_every_ode_compute_launcher_charges_only_u6ye() -> None:
    names = (
        "ode_step500_panel32_node_array.sbatch",
        "ode_step500_eval_setup.sbatch",
        "ode_step500_eval_metric_array.sbatch",
        "ode_step500_eval_phase1.sbatch",
        "ode_step500_direct_relocation_array.sbatch",
        "ode_step500_eval_pre_adjudication.sbatch",
        "ode_step500_eval_finalize.sbatch",
        "render_panel32_fr_reels.sbatch",
    )
    root = ROOT / "sbatch" / "u6ye"
    for name in names:
        text = (root / name).read_text(encoding="utf-8")
        accounts = [line.strip() for line in text.splitlines()
                    if line.startswith("#SBATCH --account=")]
        assert accounts == ["#SBATCH --account=brics.u6ye"], name

from __future__ import annotations

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "sbatch" / "u6ye"
RUNNER = SCRIPTS / "dmd_kl1a_2x2_run.sh"


ARMS = {
    "commit_tn": ("0.0", "false"),
    "commit_tn_internalize": ("0.25", "false"),
    "commit_tn_gan": ("0.0", "true"),
    "commit_tn_internalize_gan": ("0.25", "true"),
}


def dry_run(arm: str, phase: str = "stationary") -> str:
    environment = os.environ.copy()
    environment.update({
        "DMD_ARM": arm,
        "DMD_PHASE": phase,
        "DMD_LAUNCH_DRY_RUN": "1",
    })
    if phase == "rolling":
        environment["DMD_STATIONARY_JOB"] = "12345"
    return subprocess.run(
        ["bash", str(RUNNER)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


def test_every_arm_uses_kl1a_step500_and_paper_common_settings() -> None:
    required = (
        "run_rollkl10k1a_strict1/action_ode_step0000500.pt",
        "stat_anchor_loss_weight=1.0",
        "stat_anchor_mode=gt_window",
        "stat_anchor_M2_short_weight=0.1",
        "stat_anchor_TV_short_weight=0.1",
        "stat_anchor_M1_short_weight=6e-8",
        "stat_anchor_MEAN_short_weight=0.9",
        "reverse_noiser_dedrift_apply_to_commit=true",
        "reverse_noiser_commit_alpha=0.125",
        "reverse_noiser_commit_start_step=150",
        "reverse_noiser_commit_ramp_steps=100",
        "reverse_noiser_commit_max_relative_shift=0.015",
    )
    for arm in ARMS:
        output = dry_run(arm)
        for setting in required:
            assert setting in output, (arm, setting)


def test_only_internalisation_and_gan_change_across_arms() -> None:
    for arm, (internalisation, gan) in ARMS.items():
        output = dry_run(arm)
        assert f"reverse_noiser_internalize_weight={internalisation}" in output
        assert f"gan_enabled={gan}" in output
        if gan == "false":
            assert "surrogate_decoder_shaped_enabled=false" in output
            assert "ladd_gt_vs_fake_enabled=false" in output
        else:
            assert "surrogate_decoder_shaped_enabled=true" in output
            assert "ladd_gt_vs_fake_enabled=true" in output


def test_stationary_and_rolling_launchers_are_u6ye_only() -> None:
    for name in ("dmd_kl1a_2x2_stationary.sbatch", "dmd_kl1a_2x2_rolling.sbatch"):
        text = (SCRIPTS / name).read_text(encoding="utf-8")
        accounts = [line.strip() for line in text.splitlines()
                    if line.startswith("#SBATCH --account=")]
        assert accounts == ["#SBATCH --account=brics.u6ye"]


def test_stationary_is_200_steps_and_rolling_depends_on_its_parent() -> None:
    stationary = (
        ROOT / "sbatch" / "u6qf" /
        "run_phase3_stationary_definitive_8node.sbatch"
    ).read_text(encoding="utf-8")
    submitter = (SCRIPTS / "submit_dmd_kl1a_2x2.sh").read_text(encoding="utf-8")
    assert "BASE_COMMON=\"max_steps=200 " in stationary
    assert "MAXSTEPS=200" in stationary
    assert '--dependency="afterok:${station}"' in submitter
    for arm in ARMS:
        assert arm in submitter


def test_rolling_dry_run_keeps_the_same_treatment_matrix() -> None:
    for arm, (internalisation, gan) in ARMS.items():
        output = dry_run(arm, phase="rolling")
        assert f"reverse_noiser_internalize_weight={internalisation}" in output
        assert f"gan_enabled={gan}" in output


def test_submitter_records_exactly_four_stationary_then_four_rolling_jobs(
    tmp_path: Path,
) -> None:
    campaign = tmp_path / "campaign"
    assets = tmp_path / "assets"
    encoded = tmp_path / "encoded"
    holdout = tmp_path / "holdout"
    cache = tmp_path / "hf_cache"
    fake_bin = tmp_path / "bin"
    for directory in (campaign, assets, encoded, holdout, cache, fake_bin):
        directory.mkdir()
    files = {
        "ode": tmp_path / "ode.pt",
        "teacher": tmp_path / "teacher.pt",
        "manifest": assets / "manifest.pt",
        "bundle": assets / "bundle.pt",
        "python": tmp_path / "python",
        "activate": tmp_path / "activate",
    }
    for path in files.values():
        path.write_text("fixture\n", encoding="utf-8")

    call_log = tmp_path / "sbatch.log"
    counter = tmp_path / "counter"
    counter.write_text("0\n", encoding="utf-8")
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        f"n=$(cat {counter!s})\n"
        "n=$((n + 1))\n"
        f"printf '%s\\n' \"$n\" > {counter!s}\n"
        f"printf '%s\\n' \"$*\" >> {call_log!s}\n"
        "printf '71%03d\\n' \"$n\"\n",
        encoding="utf-8",
    )
    sbatch.chmod(0o755)
    squeue = fake_bin / "squeue"
    squeue.write_text(
        "#!/bin/bash\nprintf 'brics.u6ye|PENDING|Resources\\n'\n",
        encoding="utf-8",
    )
    squeue.chmod(0o755)

    environment = os.environ.copy()
    environment.update({
        "PATH": f"{fake_bin}:{environment['PATH']}",
        "DMD_ROOT": str(tmp_path),
        "DMD_CODE": str(ROOT),
        "DMD_CAMPAIGN": str(campaign),
        "DMD_LOG_ROOT": str(campaign / "logs"),
        "DMD_STATE": str(campaign / "submitted_jobs.env"),
        "DMD_ODE_CKPT": str(files["ode"]),
        "DMD_TEACHER_CKPT": str(files["teacher"]),
        "DMD_MANIFEST": str(files["manifest"]),
        "DMD_BUNDLE": str(files["bundle"]),
        "DMD_PY": str(files["python"]),
        "DMD_CONDA_ACTIVATE": str(files["activate"]),
        "DMD_ENCODED_ROOT": str(encoded),
        "DMD_HOLDOUT_ROOT": str(holdout),
        "DMD_HF_CACHE": str(cache),
    })
    submitter = SCRIPTS / "submit_dmd_kl1a_2x2.sh"
    for _ in range(2):
        subprocess.run(
            ["bash", str(submitter)], cwd=ROOT, env=environment,
            text=True, capture_output=True, check=True,
        )

    calls = call_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 8
    assert all("dmd_kl1a_2x2_stationary.sbatch" in call for call in calls[:4])
    assert all("dmd_kl1a_2x2_rolling.sbatch" in call for call in calls[4:])
    for offset, call in enumerate(calls[4:], start=1):
        assert f"--dependency=afterok:71{offset:03d}" in call

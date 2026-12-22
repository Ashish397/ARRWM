#!/usr/bin/env python3
"""Reproduction gate for the Dec-03 MSE-init DMD run.

Reads the gate run's log (no_gan stationary recipe from the KL checkpoint) and
compares rank-0 dmd_err and gt_dist at steps 6/11/16/21 with the August final
model's own stationary run (job 6181509, wandb xi4hg0sg). Writes GATE_PASS or
GATE_FAIL (with the numbers) into --state-dir.

Exit code: 0 pass, 1 fail (a value outside tolerance), 2 log unreadable/incomplete.
Standard library only.
"""
import argparse, os, re, sys, time

# step: (dmd_err, gt_dist, gen_loss) from the August console log, rank 0.
REFERENCE = {
    6:  (0.2330, 0.3560, 0.2243),
    11: (0.1267, 0.4195, 0.4340),
    16: (0.1331, 0.3350, 0.5153),
    21: (0.0894, 0.3066, 0.5378),
}
LINE = re.compile(
    r"\[rank 0\] INFO \[ActionForcing\] step=(\d+)/\d+ gen_loss=([-+0-9.eE]+).*?"
    r"dmd_err=([-+0-9.eE]+) gt_dist=([-+0-9.eE]+)")


def parse(path):
    """Step lines of the LAST launch attempt in the log."""
    with open(path, "r", errors="replace") as fh:
        lines = fh.read().splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("GANSIG arm=") and " ckpt=" in line:   # printed once per launch
            start = i
    found = {}
    for line in lines[start:]:
        m = LINE.search(line)
        if m:
            found[int(m.group(1))] = (float(m.group(3)), float(m.group(4)), float(m.group(2)))
    return found, len(lines), (lines[start] if lines else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--job", default="?")
    ap.add_argument("--srcmd5", default="?")
    ap.add_argument("--launcher-rc", default="?")
    a = ap.parse_args()

    out = ["date=%s job=%s srcmd5=%s launcher_rc=%s tolerance=%.4f (relative, every value)" % (
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), a.job, a.srcmd5, a.launcher_rc, a.tol),
        "log=%s" % a.log,
        "reference=August stationary no_gan run from the KL checkpoint (job 6181509, wandb xi4hg0sg)"]
    code, worst = 0, 0.0
    try:
        found, nlines, launch = parse(a.log)
    except OSError as exc:
        found, nlines, launch = {}, 0, ""
        out.append("cannot read log: %s" % exc)
    out.append("log_lines=%d last_launch_line=%s" % (nlines, launch[:160]))
    if "rollkl10k" not in launch:
        out.append("UNREADABLE: the last launch line does not name the KL checkpoint")
        code = 2
    out.append("step  metric    gate      august    rel_dev  ok")
    for step in sorted(REFERENCE):
        if step not in found:
            out.append("%-5d MISSING from log" % step)
            code = 2
            continue
        for name, got, ref in (("dmd_err", found[step][0], REFERENCE[step][0]),
                               ("gt_dist", found[step][1], REFERENCE[step][1])):
            dev = abs(got - ref) / abs(ref)
            worst = max(worst, dev)
            ok = dev <= a.tol
            if not ok and code == 0:
                code = 1
            out.append("%-5d %-8s  %.4f    %.4f    %6.2f%%  %s" % (step, name, got, ref, 100 * dev, "yes" if ok else "NO"))
        out.append("%-5d %-8s  %.4f    %.4f    (not gated)" % (step, "gen_loss", found[step][2], REFERENCE[step][2]))
    out.append("max_rel_dev=%.2f%%  (September reruns of August arms agreed within 1%%)" % (100 * worst))
    verdict = {0: "GATE_PASS", 1: "GATE_FAIL", 2: "GATE_FAIL"}[code]
    out.insert(0, verdict + (" (log unreadable or incomplete)" if code == 2 else ""))
    text = "\n".join(out) + "\n"
    os.makedirs(a.state_dir, exist_ok=True)
    for name in ("GATE_PASS", "GATE_FAIL"):
        p = os.path.join(a.state_dir, name)
        if name != verdict and os.path.exists(p):
            os.rename(p, p + ".prev_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    with open(os.path.join(a.state_dir, verdict), "w") as fh:
        fh.write(text)
    sys.stdout.write(text)
    return code


if __name__ == "__main__":
    sys.exit(main())

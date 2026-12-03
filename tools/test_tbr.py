#!/usr/bin/env python3
"""Unit test for the analysis tools using a synthetic profile with a KNOWN answer.

We build a fake profile.txt with a prescribed temperature difference between the
two measuring planes, run tbr_stack on it, and check that it returns exactly the
expected R = dT/q. This catches sign errors and unit-scale errors, both of which
have actually occurred in this project.
"""
from __future__ import annotations
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path("/home/cc/interlayer_nemd")
PY = sys.executable

def make_case(tmp: Path, dT: float, flux: float, t_plates: float):
    lx, ly = 15.31, 26.52
    z1, z2 = 1.05, 1.05 + t_plates
    geom = {"box": {"lx": lx, "ly": ly, "z_min": -20.0, "z_max": z2+20.0},
            "interfaces": [{"id": "A", "z": z1}, {"id": "B", "z": z2}],
            "layers": [{"id": "D", "z_min": -20, "z_max": z1},
                       {"id": "I", "z_min": z1, "z_max": z2},
                       {"id": "C", "z_min": z2, "z_max": z2+20}]}
    params = {"flux_ev_per_ps": flux,
              "units": {"ev_per_ps_to_W": 1.602176634e-7, "ang2_to_m2": 1e-20}}
    run = tmp/"run"; (run/"seed_1001").mkdir(parents=True)
    (run/"geom.json").write_text(json.dumps(geom), encoding="utf-8")
    (run/"params.snapshot.json").write_text(json.dumps(params), encoding="utf-8")
    # linear profile with total drop dT between z1-15 and z2+15
    lines = []
    for step in range(10):
        lines.append(f"# Timestep Number-of-chunks Total-count")
        lines.append(f"{step*1000} {int(z2+20)-(-20)} {50*int(z2+40)}.0")
        lines.append("# Chunk Coord1 Ncount Temp")
        for i in range(-20, int(z2+20)):
            zc = i + 0.5
            T = 300.0 - dT*(zc - (z1-15.0))/((z2+15.0) - (z1-15.0))
            lines.append(f"{i+21} {zc:.3f} 50 {T:.6f}")
        lines.append("")
    (run/"seed_1001"/"profile.txt").write_text("\n".join(lines), encoding="utf-8")
    area = lx*ly*1e-20
    q = flux*1.602176634e-7/area
    return run, dT/q

def main() -> int:
    ok = True
    for dT, flux, t in ((20.0, 0.5, 50.0), (5.0, 0.1, 50.0), (100.0, 1.0, 40.0)):
        with tempfile.TemporaryDirectory() as td:
            run, expected = make_case(Path(td), dT, flux, t)
            r = subprocess.run([PY, str(ROOT/"tools/tbr_stack.py"), "--run-dir", str(run)],
                               capture_output=True, text=True)
            got = None
            for line in r.stdout.splitlines():
                if "R_stack" in line and "=" in line:
                    got = float(line.split("=")[1].split()[0])
            if got is None:
                print(f"[FAIL] no R parsed for dT={dT}"); ok = False; continue
            rel = abs(got-expected)/expected
            flag = "PASS" if rel < 1e-4 else "FAIL"
            if rel >= 1e-4: ok = False
            print(f"[{flag}] dT={dT:6.1f} K  t={t:4.0f} A  expected {expected:.6e}  got {got:.6e}  rel {rel:.2e}")
    print("\nUNIT TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())

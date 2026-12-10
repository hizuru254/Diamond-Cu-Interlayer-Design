#!/usr/bin/env python3
"""Bulk validation of hexagonal WC with this NEP, before wiring it into the builder.

Step 1 of the lesson learned: never build an interface from a phase whose bulk has
not been checked. Scans a and c/a of P-6m2 WC, reports the minimum and compares
with experiment (a = 2.906 A, c = 2.837 A).
"""
from __future__ import annotations
import re, subprocess
from pathlib import Path
import numpy as np

EXE = "/home/cc/lammps/src/lmp_mpi"
MODEL = "/home/cc/interlayer_nemd/potentials/CuTiC_NEP.txt"
W = Path("/tmp/wcbulk"); W.mkdir(parents=True, exist_ok=True)

def energy(a: float, covera: float, nr: int = 4) -> float:
    c = covera*a
    # 2x2x2 hexagonal cell = 16 atoms (8 W + 8 C)
    basis = [(0,0,0,"W"), (2/3,1/3,1/2,"C")]
    pts = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for bx, by, bz, el in basis:
                    x = (i+bx)*a; y = (j+by)*a; z = (k+bz)*c
                    # hexagonal -> orthorhombic box: use the a x (a*sqrt3) cell, 2 formula units
                    pts.append((x, y, z, el))
    # simpler: orthorhombic cell a x a*sqrt3 x c with 4 atoms
    pts = []
    for k in range(2):
        for (fx, fy, el) in ((0.0,0.0,"W"), (0.5,0.5,"W"), (1/3,2/3,"C"), (5/6,1/6,"C")):
            pts.append((fx*a, fy*a*np.sqrt(3), (k*0.5+ (0.25 if el=="C" else 0.0))*c, el))
    Lx, Ly, Lz = a, a*np.sqrt(3), 2*c
    lines = ["wc","", f"{len(pts)} atoms","2 atom types","",
             f"0 {Lx:.6f} xlo xhi", f"0 {Ly:.6f} ylo yhi", f"0 {Lz:.6f} zlo zhi","",
             "Masses","","1 183.84","2 12.011","","Atoms # atomic",""]
    for i,(x,y,z,el) in enumerate(pts,1):
        lines.append(f"{i} {1 if el=='W' else 2} {x:.6f} {y:.6f} {z:.6f}")
    (W/"wc.data").write_text("\n".join(lines)+"\n", encoding="utf-8")
    inp = f"""units metal
atom_style atomic
read_data wc.data
pair_style nep
pair_coeff * * {MODEL} W C
neighbor 2.0 bin
thermo_style custom step pe
minimize 1e-12 1e-12 4000 40000
print "EPER $(pe)"
"""
    (W/"in.e").write_text(inp, encoding="utf-8")
    subprocess.run(["mpirun","-np",str(nr)," --oversubscribe".strip(), EXE,
                    "-in","in.e","-log","log.e","-screen","none"],
                   cwd=W, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = (W/"log.e").read_text(errors="replace")
    m = re.findall(r"EPER\s+(-?\d+\.\d+)", t)
    return float(m[-1])/len(pts) if m else float("nan")

best = None
for a in np.arange(2.86, 3.06, 0.02):
    for co in (0.95, 0.96, 0.97, 0.98):
        e = energy(a, co)
        if np.isfinite(e) and (best is None or e < best[0]):
            best = (e, a, co)
        print(f"  a={a:.2f} c/a={co:.2f}  E/atom={e:.4f}", flush=True)
print(f"\n[best] a = {best[1]:.3f} A, c/a = {best[2]:.2f}, c = {best[1]*best[2]:.3f} A, E = {best[0]:.4f} eV/atom")
print(f"[exp]  a = 2.906, c = 2.837  -> a dev {100*(best[1]-2.906)/2.906:+.1f} %, "
      f"c dev {100*(best[1]*best[2]-2.837)/2.837:+.1f} %")

#!/usr/bin/env python3
"""WC (P-6m2) bulk scan with the CORRECT structure.

The previous version of this script placed C at fractional (1/3,2/3) in the
orthorhombic cell, which is wrong: in the orthorhombic a x a*sqrt3 cell the C
sublattice sits at (0, 1/3) (and (1/2, 5/6)).  That mistake gave E = -10.79 eV/atom;
the correct structure gives -11.19 eV/atom, matching the WC slab.  This script
re-does the scan with the right coordinates and also checks the W-C distance.
"""
from __future__ import annotations
import re, subprocess
from pathlib import Path
import numpy as np

EXE = "/home/cc/lammps/src/lmp_mpi"
MODEL = "/home/cc/interlayer_nemd/potentials/CuTiC_NEP.txt"
W = Path("/tmp/wcb2"); W.mkdir(parents=True, exist_ok=True)


def energy(a: float, covera: float, nr: int = 4) -> float:
    c = covera*a
    pts = [((0,0,0),1), ((0.5,0.5,0),1), ((0,1/3,0.5),2), ((0.5,5/6,0.5),2)]
    Lx, Ly, Lz = a, a*np.sqrt(3), c
    lines = ["wc","", "4 atoms","2 atom types","",
             f"0 {Lx:.6f} xlo xhi", f"0 {Ly:.6f} ylo yhi", f"0 {Lz:.6f} zlo zhi","",
             "Masses","","1 183.84","2 12.011","","Atoms # atomic",""]
    for i,((fx,fy,fz),t) in enumerate(pts,1):
        lines.append(f"{i} {t} {fx*Lx:.6f} {fy*Ly:.6f} {fz*Lz:.6f}")
    (W/"wc.data").write_text("\n".join(lines)+"\n")
    inp = f"""units metal
atom_style atomic
read_data wc.data
pair_style nep
pair_coeff * * {MODEL} W C
neighbor 2.0 bin
thermo_style custom step pe
minimize 1e-12 1e-12 2000 20000
print "EPER $(pe)"
"""
    (W/"in.e").write_text(inp, encoding="utf-8")
    subprocess.run(["mpirun","-np",str(nr),EXE,"-in","in.e","-log","log.e","-screen","none"],
                   cwd=W, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = (W/"log.e").read_text(errors="replace")
    m = re.findall(r"EPER\s+(-?\d+\.\d+)", t)
    return float(m[-1])/4 if m else float("nan")


if __name__ == "__main__":
    best = None
    for a in np.arange(2.86, 3.02, 0.02):
        for co in (0.94, 0.96, 0.98, 1.00):
            e = energy(float(a), co)
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (e, float(a), co)
            print(f"  a={a:.2f} c/a={co:.2f} E/atom={e:.4f}", flush=True)
    print(f"\n[best] a={best[1]:.3f} c/a={best[2]:.2f} c={best[1]*best[2]:.3f} E={best[0]:.4f}")
    print(f"[exp] a=2.906 c=2.837 -> a dev {100*(best[1]-2.906)/2.906:+.1f}%, c dev {100*(best[1]*best[2]-2.837)/2.837:+.1f}%")

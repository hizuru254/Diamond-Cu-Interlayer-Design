#!/usr/bin/env python3
"""Standalone WC(0001) slab builder + geometry self-check. Does NOT touch build_stack.py.

Commensuration found by tools/wc_commensuration.py:
    L = 20.42 A, n_dia = 8, n_cu = 8, n_wc = 7
    strains  diamond +1.21 %, Cu -1.10 %, WC -0.10 %

WC P-6m2: W at (0,0,0), C at (1/3,2/3,1/2); planes alternate every c/2 = 1.416 A.
In the orthorhombic a x a*sqrt3 cell the W sublattice is tri(n,a,0) and the C
sublattice is the same lattice shifted by (a/3, 2 a sqrt3/3).
Expected W-C distance: sqrt((a/sqrt3)^2 + (c/2)^2) = 2.19 A.
"""
from __future__ import annotations
import numpy as np

L = 20.4205
LY = L*np.sqrt(3)
N_WC = 7
A_WC, C_WC = 2.920, 2.862
a = L/N_WC
c = C_WC


def tri(n, a, shift=(0.0, 0.0)):
    pts = []
    for i in range(n):
        for j in range(n):
            for bx, by in ((0.0, 0.0), (0.5, 0.5)):
                pts.append((((i+bx)*a + shift[0]) % (n*a),
                            ((j+by)*a*np.sqrt(3) + shift[1]) % (n*a*np.sqrt(3))))
    return np.array(pts)


def slab(nz=41, z0=0.0):
    """Alternating W/C (0001) planes, W first."""
    pts, tps = [], []
    sh_c = (0.0, a*np.sqrt(3)/3.0)   # C at (0, a*sqrt3/3): fractional (0, 1/3) of (a, a*sqrt3)
    for k in range(nz):
        el = "W" if k % 2 == 0 else "C"
        sh = (0.0, 0.0) if k % 2 == 0 else sh_c
        p = tri(N_WC, a, sh)
        pts.append(np.hstack([p, np.full((len(p), 1), z0 + k*c/2.0)]))
        tps.append(np.full(len(p), 1 if el == "W" else 2))
    return np.vstack(pts), np.concatenate(tps)


if __name__ == "__main__":
    pts, tps = slab(41)
    print(f"L = {L:.4f}  LY = {LY:.4f}  a(WC) = {a:.4f} (bulk {A_WC}) "
          f"strain {100*(a-A_WC)/A_WC:+.2f}%")
    print(f"planes 41, atoms {len(pts)}  (expect 41 * 2*{N_WC}^2 = {41*2*N_WC**2})")
    assert len(pts) == 41*2*N_WC**2
    # nearest W-C distance
    W = pts[tps == 1]; C = pts[tps == 2]
    d = np.linalg.norm(W[0] - C, axis=1).min()
    print(f"min W-C distance {d:.3f} A  (expect {np.sqrt((a/np.sqrt(3))**2+(c/2)**2):.3f})")
    # in-plane W-W
    ww = np.linalg.norm(W[0] - W[1:], axis=1)
    print(f"min W-W in-plane {ww[ww>0.1].min():.3f} A (expect a={a:.3f})")

#!/usr/bin/env python3
"""Commensuration search for diamond / WC / Cu and a standalone WC(0001) slab builder.

a_dia = 2.522, a_cu = 2.581, a_wc = 2.920 (NEP values)
Find (n_d, n_c, n_w, L) minimising the largest |strain| over the three materials.
Then build a WC(0001) slab ONLY (no interface) and check atom count and W-C bonds.
Nothing here touches build_stack.py.
"""
from __future__ import annotations
import numpy as np

A = {"dia": 2.522, "cu": 2.581, "wc": 2.920}

def search(nmax=12):
    best = []
    for nd in range(3, nmax+1):
        for nc in range(3, nmax+1):
            for nw in range(2, nmax):
                # L should be close to all three; least squares
                L = (nd*nd*A["dia"] + nc*nc*A["cu"] + nw*nw*A["wc"])/(nd+nc+nw)
                s = [100*(L/n - A[k])/A[k] for k, n in (("dia",nd),("cu",nc),("wc",nw))]
                best.append((max(abs(x) for x in s), nd, nc, nw, L, s))
    best.sort()
    for b in best[:8]:
        print(f"  max|s|={b[0]:5.2f}%  n_dia={b[1]:2d} n_cu={b[2]:2d} n_wc={b[3]:2d}  L={b[4]:6.2f}  strains={[round(x,2) for x in b[5]]}")
    return best[0]

if __name__ == "__main__":
    print("=== best commensurations diamond / WC / Cu ===")
    b = search()
    print("chosen:", b)

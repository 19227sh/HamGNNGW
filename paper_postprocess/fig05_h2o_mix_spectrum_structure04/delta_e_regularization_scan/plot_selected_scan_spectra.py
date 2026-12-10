from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = np.load(ROOT / "results" / "scan_spectra.npz")
OUT = ROOT / "results" / "selected_spectra_comparison.png"
energy = DATA["energy_ev"]
alpha_values = ("1e-04", "1e-03")
delta_values = ("1", "2", "4")

figure, axes = plt.subplots(2, 2, figsize=(8.0, 5.2), dpi=220, sharex=True)
for row, system in enumerate(("n3", "n4")):
    for col, model in enumerate(("target", "prediction")):
        axis = axes[row, col]
        for alpha in alpha_values:
            for delta in delta_values:
                key = f"{system}_{model}_d{delta}_a{alpha}"
                axis.plot(energy, DATA[key], lw=0.8, label=rf"$\Delta E={delta}$, $\alpha={alpha}$")
        axis.set_title(f"{system} {model}")
        axis.set_xlim(-35, 50)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.18)
        axis.legend(fontsize=6, ncol=2)
        if row == 1:
            axis.set_xlabel(r"$\omega-\mu$ (eV)")
        if col == 0:
            axis.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
figure.tight_layout()
figure.savefig(OUT, bbox_inches="tight")
plt.close(figure)
print(OUT)

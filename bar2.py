import matplotlib.pyplot as plt
import numpy as np

std_levels = [0.01, 0.05, 0.1, 0.2, 0.3]
methods = ["control", "grad", "ig", "itg", "sg", "shap"]

PGI = {
    0.01: [0.000027, 0.000109, 0.000110, 0.000045, 0.000109, 0.000024],
    0.05: [0.00012, 0.00053, 0.00053, 0.00022, 0.00135, 0.00010],
    0.1:  [0.00033, 0.00133, 0.00130, 0.00066, 0.00135, 0.00022],
    0.2:  [0.00120, 0.00441, 0.00409, 0.00245, 0.00443, 0.00075],
    0.3:  [0.002489, 0.010234, 0.009487, 0.006858, 0.010509, 0.003852],
}

PGU = {
    0.01: [0.000103, 0.000041, 0.000046, 0.000088, 0.000041, 0.000107],
    0.05: [0.00050, 0.00019, 0.00022, 0.00041, 0.00019, 0.00050],
    0.1:  [0.00123, 0.00039, 0.00046, 0.00091, 0.00039, 0.00125],
    0.2:  [0.00412, 0.00773, 0.00113, 0.00243, 0.00076, 0.00394],
    0.3:  [0.010164, 0.001767, 0.002525, 0.004434, 0.001726, 0.007088],
}
methods = ["control", "grad", "ig", "itg", "sg", "shap"]

PGI_03 = np.array([0.002489, 0.010234, 0.009487, 0.006858, 0.010509, 0.003852])
PGU_03 = np.array([0.010164, 0.001767, 0.002525, 0.004434, 0.001726, 0.007088])

colors = {
    "control": "#360185",
    "grad": "#8F0177",
    "ig": "#DE1A58",
    "itg": "#F4B342",
    "sg": "#6C757D",
    "shap": "#1F77B4",
}

# =========================
# Normalize (higher = better)
# =========================
PGI_norm = PGI_03 / PGI_03.max()
PGU_inv_norm = (PGU_03.max() - PGU_03) / (PGU_03.max() - PGU_03.min())

labels = ["PGI (↑ better)", "1 − PGU (↑ better)"]
angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
angles = np.concatenate([angles, angles[:1]])

# =========================
# Plot
# =========================
fig = plt.figure(figsize=(6, 6))
ax = plt.subplot(111, polar=True)

for i, m in enumerate(methods):
    values = [PGI_norm[i], PGU_inv_norm[i]]
    values += values[:1]
    ax.plot(angles, values, label=m, color=colors[m], linewidth=2)
    ax.fill(angles, values, color=colors[m], alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=11)
ax.set_yticklabels([])
ax.set_title("Faithfulness Profile at High Noise (STD = 0.3)", pad=20)

ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=False)
plt.tight_layout()
plt.savefig("supplementary_radar_faithfulness_STD_0p3.png", dpi=300)
plt.show()
# =========================
# Line plot PGI & PGU vs STD
# =========================
stds = np.array(std_levels)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)

# ---- PGI
for i, m in enumerate(methods):
    axes[0].plot(
        stds,
        [PGI[s][i] for s in stds],
        marker="o",
        label=m,
        color=colors[m]
    )

axes[0].set_title("PGI vs Noise Level")
axes[0].set_xlabel("Noise STD")
axes[0].set_ylabel("PGI (higher is better)")
axes[0].set_yscale("log")
axes[0].grid(True, linestyle="--", alpha=0.4)

# ---- PGU
for i, m in enumerate(methods):
    axes[1].plot(
        stds,
        [PGU[s][i] for s in stds],
        marker="o",
        label=m,
        color=colors[m]
    )

axes[1].set_title("PGU vs Noise Level")
axes[1].set_xlabel("Noise STD")
axes[1].set_ylabel("PGU (lower is better)")
axes[1].set_yscale("log")
axes[1].grid(True, linestyle="--", alpha=0.4)

axes[0].legend(loc="upper left", fontsize=9, frameon=False)

plt.tight_layout()
plt.savefig("appendix_pgi_pgu_trends_vs_std.png", dpi=300)
plt.show()

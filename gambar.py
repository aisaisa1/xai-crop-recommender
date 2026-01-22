import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
fig, ax1 = plt.subplots(figsize=(10, 6))

# Data from your results
methods = ['Gradient', 'IG', 'ITG', 'SG', 'SHAP']
times = [0.0007, 0.0008, 0.0067, 0.0069, 0.0550]  # seconds per sample
ris_values = [9305.37, 7.32, 7449.72, 174.23, 2.40]
colors = ['red', 'orange', 'orange', 'orange', 'green']
markers = ['o', 's', '^', 'D', 'X']
sizes = [100, 80, 80, 80, 120]

# Scatter plot
for i, (method, time, ris, color, marker, size) in enumerate(zip(methods, times, ris_values, colors, markers, sizes)):
    ax1.scatter(time, ris, s=size, color=color, marker=marker, alpha=0.8, edgecolors='black', linewidth=1.5)
    ax1.annotate(method, (time, ris), xytext=(5, 5), textcoords='offset points', fontweight='bold')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('Computation Time per Sample (seconds, log scale)')
ax1.set_ylabel('RIS (Instability Metric, log scale)')
ax1.set_title('Stability-Computation Trade-off', fontweight='bold')

# Add trade-off ratio annotations
ax1.text(0.001, 1000, 'Fast but Unstable', fontsize=10, color='red', 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7))
ax1.text(0.01, 10, 'Moderate', fontsize=10, color='orange', 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))
ax1.text(0.05, 3, 'Slow but Stable\n(Optimal for Agriculture)', fontsize=10, color='green', 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))

# Add efficiency-stability ratio lines
x_range = np.logspace(-4, -1, 100)
for ratio in [10, 100, 1000, 3875]:
    y_curve = ratio * x_range
    ax1.plot(x_range, y_curve, 'gray', linestyle='--', alpha=0.3, linewidth=0.5)
    if ratio == 3875:
        ax1.text(0.0005, 0.0005*3875, f'3875×\nOur Finding', 
                fontsize=12, fontweight='bold', color='darkred', ha='center')

ax1.grid(True, alpha=0.3, which='both')
ax1.text(0.12, 0.02, 'Lower RIS = More Stable\nLower Time = Faster', 
         transform=ax1.transAxes, fontsize=9, 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.show()
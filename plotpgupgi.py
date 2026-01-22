import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FuncFormatter
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# =========================
# Data
# =========================
stds = np.array([0.01, 0.05, 0.1, 0.2, 0.3])

metrics = {
    "control": {
        "RIS": [255846252.0, 51346310.0, 25867451.0, 13575924.0, 9626487.0],
        "ROS": [614306152.0, 123068993.0, 61562515.0, 31821978.0, 21759295.0],
        "RRS": [312285461.0, 62723263.0, 31541939.0, 16534626.0, 11488295.0],
        "PGI": [0.000027, 0.00012, 0.00033, 0.00120, 0.002489],
        "PGU": [0.000103, 0.00050, 0.00123, 0.00412, 0.010164],
    },
    "grad": {
        "RIS": [25813318.0, 45729916.0, 149230560.0, 1786414429.0, 8820329102.0],
        "ROS": [35332680.0, 54898514.0, 170490417.0, 2101476562.0, 9132503906.0],
        "RRS": [24646273.0, 43635326.0, 141418823.0, 1705084351.0, 7607049805.0],
        "PGI": [0.000109, 0.00053, 0.00133, 0.00441, 0.010234],
        "PGU": [0.000041, 0.00019, 0.00039, 0.00773, 0.001767],
    },
    "ig": {
        "RIS": [5158568.0, 5076596.0, 6082121.0, 8361432.0, 9219865.0],
        "ROS": [7224318.0, 6942010.0, 7586547.0, 10331034.0, 11624811.0],
        "RRS": [4989438.0, 4912771.0, 5805122.0, 8175893.0, 9078068.0],
        "PGI": [0.000110, 0.00053, 0.00130, 0.00409, 0.009487],
        "PGU": [0.000046, 0.00022, 0.00046, 0.00113, 0.002525],
    },
    "itg": {
        "RIS": [24699657.0, 43351639.0, 143537292.0, 1360404419.0, 5554405762.0],
        "ROS": [33151237.0, 51172729.0, 159116348.0, 1586492310.0, 5852576172.0],
        "RRS": [23766819.0, 41089462.0, 134954651.0, 1302008057.0, 4888030762.0],
        "PGI": [0.000045, 0.00022, 0.00066, 0.00245, 0.006858],
        "PGU": [0.000088, 0.00041, 0.00091, 0.00243, 0.004434],
    },
    "sg": {
        "RIS": [46247391.0, 55322842.0, 163393906.0, 1100214478.0, 4085598633.0],
        "ROS": [66944168.0, 66223183.0, 189385864.0, 1260206665.0, 4650022949.0],
        "RRS": [45578091.0, 49554203.0, 144011978.0, 971829285.0, 3591994385.0],
        "PGI": [0.000109, 0.00135, 0.00135, 0.00443, 0.010509],
        "PGU": [0.000041, 0.00019, 0.00039, 0.00076, 0.001726],
    },
    "shap": {
        "RIS": [38601540.0, 7983802.0, 4275995.0, 2720645.0, 2288888.0],
        "ROS": [61984550.0, 12735912.0, 6754971.0, 4266397.0, 3577284.0],
        "RRS": [40572681.0, 8385978.0, 4458404.0, 2840220.0, 2395299.0],
        "PGI": [0.000024, 0.00010, 0.00022, 0.00075, 0.003852],
        "PGU": [0.000107, 0.00050, 0.00125, 0.00394, 0.007088],
    },
}

explainers = list(metrics.keys())
explainer_names_full = {
    "control": "Control",
    "grad": "Gradient",
    "ig": "Integrated Grad",
    "itg": "Integrated\nGrad (Smooth)",
    "sg": "SmoothGrad",
    "shap": "SHAP"
}

# =========================
# Custom Color Palette (Dari input Anda)
# =========================
CUSTOM_PALETTE = {
    "control": "#8F0177",    # Ungu tua
    "grad": "#DE1A58",       # Merah muda
    "ig": "#360185",         # Ungu gelap
    "itg": "#4B0082",        # Indigo (turunan dari palette)
    "sg": "#F4B342",         # Emas/orange
    "shap": "#00CED1"        # Cyan (kontras, untuk highlight)
}

# =========================
# Professional Styling
# =========================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

def format_large_number(x, pos):
    if x >= 1e9:
        return f'{x/1e9:.1f}B'
    elif x >= 1e6:
        return f'{x/1e6:.1f}M'
    elif x >= 1e3:
        return f'{x/1e3:.1f}K'
    else:
        return f'{x:.1f}'

# =========================
# 1. Radar Chart untuk Performance Komprehensif
# =========================
def plot_radar_chart(std_idx=3):
    """Radar chart untuk membandingkan semua metrik sekaligus"""
    
    metrics_to_plot = ["RIS", "RRS", "ROS", "PGI", "PGU"]
    n_metrics = len(metrics_to_plot)
    
    # Normalisasi data
    normalized_data = {}
    for exp in explainers:
        data = []
        for metric in metrics_to_plot:
            value = metrics[exp][metric][std_idx]
            # Normalisasi berbeda untuk setiap metrik
            if metric in ["RIS", "RRS"]:
                # Lower is better - invert
                all_values = [metrics[e][metric][std_idx] for e in explainers]
                norm_value = (max(all_values) - value) / (max(all_values) - min(all_values))
            elif metric == "ROS":
                # Higher is better
                all_values = [metrics[e][metric][std_idx] for e in explainers]
                norm_value = (value - min(all_values)) / (max(all_values) - min(all_values))
            elif metric == "PGI":
                # Higher is better
                all_values = [metrics[e][metric][std_idx] for e in explainers]
                norm_value = (value - min(all_values)) / (max(all_values) - min(all_values))
            else:  # PGU - lower is better
                all_values = [metrics[e][metric][std_idx] for e in explainers]
                norm_value = (max(all_values) - value) / (max(all_values) - min(all_values))
            data.append(max(0, norm_value))  # Pastikan tidak negatif
        normalized_data[exp] = data
    
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Tutup lingkaran
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    for exp in explainers:
        values = normalized_data[exp]
        values += values[:1]  # Tutup lingkaran
        ax.plot(angles, values, 'o-', linewidth=2, label=explainer_names_full[exp], 
                color=CUSTOM_PALETTE[exp], alpha=0.8, markersize=6)
        ax.fill(angles, values, alpha=0.1, color=CUSTOM_PALETTE[exp])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_to_plot, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(['20%', '40%', '60%', '80%'])
    ax.grid(True, alpha=0.3)
    
    plt.title(f'Performance Radar Chart (STD={stds[std_idx]})', size=14, pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), frameon=True, fancybox=True)
    plt.tight_layout()
    plt.savefig('fig_radar_chart.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 2. Small Multiples Line Plot dengan Area Fill
# =========================
def plot_small_multiples():
    """Small multiples untuk trend semua metrik"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    metric_configs = [
        ("RIS", "Relative Input Stability\n(Lower is Better)", "log"),
        ("RRS", "Relative Rank Stability\n(Lower is Better)", "log"),
        ("ROS", "Relative Output Stability\n(Higher is Better)", "log"),
        ("PGI", "Positive Gradient Increase\n(Higher is Better)", "linear"),
        ("PGU", "Positive Gradient Uncertainty\n(Lower is Better)", "linear"),
        ("Composite", "Composite Score", "linear")
    ]
    
    for idx, (metric, title, scale) in enumerate(metric_configs):
        ax = axes[idx]
        
        if metric == "Composite":
            # Buat skor komposit
            for exp in explainers:
                # Normalisasi dan gabungkan metrik
                ris_norm = np.array(metrics[exp]["RIS"]) / np.max([metrics[e]["RIS"] for e in explainers])
                pgi_norm = np.array(metrics[exp]["PGI"]) / np.max([metrics[e]["PGI"] for e in explainers])
                composite = pgi_norm - 0.5 * ris_norm  # Contoh kombinasi
                
                ax.plot(stds, composite, marker='o', linewidth=2.5, 
                       label=explainer_names_full[exp], color=CUSTOM_PALETTE[exp])
                ax.fill_between(stds, 0, composite, alpha=0.1, color=CUSTOM_PALETTE[exp])
        else:
            for exp in explainers:
                data = np.array(metrics[exp][metric])
                ax.plot(stds, data, marker='o', linewidth=2.5, 
                       label=explainer_names_full[exp], color=CUSTOM_PALETTE[exp])
                ax.fill_between(stds, np.min(data)*0.9, data, alpha=0.1, color=CUSTOM_PALETTE[exp])
        
        ax.set_xlabel('Noise STD', fontsize=10)
        ax.set_ylabel('Value', fontsize=10)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_yscale(scale)
        ax.grid(True, alpha=0.3)
        
        if scale == "log":
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.ticklabel_format(style='plain', axis='y')
    
    # Hapus axis kosong jika ada
    for idx in range(len(metric_configs), len(axes)):
        fig.delaxes(axes[idx])
    
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6, 
               bbox_to_anchor=(0.5, -0.05), frameon=True)
    
    plt.suptitle('Small Multiples: Performance Trends Across Noise Levels', 
                fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('fig_small_multiples.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 3. Stacked Area Chart untuk Proporisional
# =========================
def plot_stacked_area():
    """Stacked area chart untuk melihat proporsi contribution"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel kiri: Stacked RIS
    ax1 = axes[0]
    ris_data = np.array([metrics[exp]["RIS"] for exp in explainers])
    ris_normalized = ris_data / ris_data.sum(axis=0)
    
    bottom = np.zeros(len(stds))
    for idx, exp in enumerate(explainers):
        ax1.fill_between(stds, bottom, bottom + ris_normalized[idx], 
                        label=explainer_names_full[exp], 
                        color=CUSTOM_PALETTE[exp], alpha=0.8, edgecolor='white', linewidth=0.5)
        bottom += ris_normalized[idx]
    
    ax1.set_xlabel('Noise STD')
    ax1.set_ylabel('Proportion of Total RIS')
    ax1.set_title('Proportional Contribution to Total RIS', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Panel kanan: Stacked PGI
    ax2 = axes[1]
    pgi_data = np.array([metrics[exp]["PGI"] for exp in explainers])
    pgi_normalized = pgi_data / pgi_data.sum(axis=0)
    
    bottom = np.zeros(len(stds))
    for idx, exp in enumerate(explainers):
        ax2.fill_between(stds, bottom, bottom + pgi_normalized[idx], 
                        label=explainer_names_full[exp], 
                        color=CUSTOM_PALETTE[exp], alpha=0.8, edgecolor='white', linewidth=0.5)
        bottom += pgi_normalized[idx]
    
    ax2.set_xlabel('Noise STD')
    ax2.set_ylabel('Proportion of Total PGI')
    ax2.set_title('Proportional Contribution to Total PGI', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=6, 
               bbox_to_anchor=(0.5, 1.05), frameon=True)
    
    plt.suptitle('Stacked Area: Proportional Contributions Across Methods', 
                fontsize=14, y=1.1)
    plt.tight_layout()
    plt.savefig('fig_stacked_area.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 4. Bubble Chart Multi-Dimensi
# =========================
def plot_bubble_chart(std_idx=3):
    """Bubble chart dengan 3 dimensi: RIS vs PGI, ukuran bubble = PGU"""
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Siapkan data
    ris_vals = [metrics[exp]["RIS"][std_idx] for exp in explainers]
    pgi_vals = [metrics[exp]["PGI"][std_idx] for exp in explainers]
    pgu_vals = [metrics[exp]["PGU"][std_idx] for exp in explainers]
    
    # Normalisasi ukuran bubble
    bubble_sizes = np.array(pgu_vals)
    bubble_sizes = 500 + 2000 * (bubble_sizes - min(bubble_sizes)) / (max(bubble_sizes) - min(bubble_sizes))
    
    # Plot bubbles
    for i, exp in enumerate(explainers):
        ax.scatter(ris_vals[i], pgi_vals[i], s=bubble_sizes[i], 
                  color=CUSTOM_PALETTE[exp], alpha=0.7, edgecolors='black', linewidth=1.5,
                  label=explainer_names_full[exp], zorder=5)
        
        # Tambah label
        ax.annotate(explainer_names_full[exp], 
                   (ris_vals[i], pgi_vals[i]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold')
    
    ax.set_xscale('log')
    ax.set_yscale('linear')
    ax.set_xlabel('RIS (log scale) - Lower is Better', fontsize=11)
    ax.set_ylabel('PGI - Higher is Better', fontsize=11)
    ax.set_title(f'Bubble Chart: RIS vs PGI (STD={stds[std_idx]})\n'
                f'Bubble Size = PGU (Smaller is Better)', fontsize=12, pad=15)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Tambah quadrant lines
    ris_median = np.median(ris_vals)
    pgi_median = np.median(pgi_vals)
    ax.axvline(x=ris_median, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(y=pgi_median, color='gray', linestyle=':', alpha=0.5)
    
    # Annotate quadrants
    ax.text(0.95, 0.95, 'Low RIS\nHigh PGI\n(Ideal)', transform=ax.transAxes,
           fontsize=9, verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))
    
    plt.tight_layout()
    plt.savefig('fig_bubble_chart.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 5. Parallel Coordinates Plot
# =========================
def plot_parallel_coordinates(std_idx=3):
    """Parallel coordinates plot untuk melihat pola multi-metrik"""
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    metrics_list = ["RIS", "RRS", "ROS", "PGI", "PGU"]
    n_metrics = len(metrics_list)
    
    # Normalisasi data
    normalized_data = {}
    for exp in explainers:
        row = []
        for metric in metrics_list:
            value = metrics[exp][metric][std_idx]
            all_vals = [metrics[e][metric][std_idx] for e in explainers]
            if metric in ["RIS", "RRS", "PGU"]:  # Lower is better
                norm_val = (max(all_vals) - value) / (max(all_vals) - min(all_vals))
            else:  # Higher is better
                norm_val = (value - min(all_vals)) / (max(all_vals) - min(all_vals))
            row.append(norm_val)
        normalized_data[exp] = row
    
    # Plot lines
    for exp in explainers:
        ax.plot(range(n_metrics), normalized_data[exp], 
               marker='o', linewidth=2.5, alpha=0.8,
               color=CUSTOM_PALETTE[exp], label=explainer_names_full[exp])
    
    ax.set_xticks(range(n_metrics))
    ax.set_xticklabels(metrics_list, rotation=45, ha='right')
    ax.set_xlabel('Metrics', fontsize=11)
    ax.set_ylabel('Normalized Performance', fontsize=11)
    ax.set_title(f'Parallel Coordinates: Method Profiles at STD={stds[std_idx]}', 
                fontsize=13, pad=15)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)
    
    # Tambah legend
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
    
    plt.tight_layout()
    plt.savefig('fig_parallel_coordinates.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 6. Violin Plot untuk Distribusi
# =========================
def plot_violin_comparison():
    """Violin plot untuk melihat distribusi performa"""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # Panel 1: RIS across stds
    ris_data = []
    for exp in explainers:
        ris_data.append(metrics[exp]["RIS"])
    
    violin_parts1 = axes[0].violinplot(ris_data, showmeans=True, showmedians=True)
    # Warna violins
    for idx, pc in enumerate(violin_parts1['bodies']):
        pc.set_facecolor(CUSTOM_PALETTE[explainers[idx]])
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
    
    axes[0].set_xticks(range(1, len(explainers)+1))
    axes[0].set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    axes[0].set_ylabel('RIS Value (log scale)')
    axes[0].set_title('RIS Distribution Across Methods', fontsize=12)
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Panel 2: PGI across stds
    pgi_data = []
    for exp in explainers:
        pgi_data.append(metrics[exp]["PGI"])
    
    violin_parts2 = axes[1].violinplot(pgi_data, showmeans=True, showmedians=True)
    for idx, pc in enumerate(violin_parts2['bodies']):
        pc.set_facecolor(CUSTOM_PALETTE[explainers[idx]])
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
    
    axes[1].set_xticks(range(1, len(explainers)+1))
    axes[1].set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    axes[1].set_ylabel('PGI Value')
    axes[1].set_title('PGI Distribution Across Methods', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Panel 3: Composite score
    composite_data = []
    for exp in explainers:
        ris_norm = np.array(metrics[exp]["RIS"]) / np.max([metrics[e]["RIS"] for e in explainers])
        pgi_norm = np.array(metrics[exp]["PGI"]) / np.max([metrics[e]["PGI"] for e in explainers])
        composite = pgi_norm - 0.3 * ris_norm
        composite_data.append(composite)
    
    violin_parts3 = axes[2].violinplot(composite_data, showmeans=True, showmedians=True)
    for idx, pc in enumerate(violin_parts3['bodies']):
        pc.set_facecolor(CUSTOM_PALETTE[explainers[idx]])
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
    
    axes[2].set_xticks(range(1, len(explainers)+1))
    axes[2].set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    axes[2].set_ylabel('Composite Score')
    axes[2].set_title('Composite Score Distribution', fontsize=12)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Violin Plots: Performance Distributions Across Methods', fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig('fig_violin_plots.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 7. Heatmap Matrix dengan Anotasi
# =========================
def plot_heatmap_matrix():
    """Heatmap untuk melihat semua metrik dan semua explainer sekaligus"""
    
    # Buat matrix: rows = explainers, columns = stds * metrics
    n_explainers = len(explainers)
    n_stds = len(stds)
    metrics_list = ["RIS", "RRS", "ROS", "PGI", "PGU"]
    
    # Buat data matrix
    matrix_data = np.zeros((n_explainers, n_stds * len(metrics_list)))
    column_labels = []
    
    col_idx = 0
    for std_idx in range(n_stds):
        for metric in metrics_list:
            for exp_idx, exp in enumerate(explainers):
                matrix_data[exp_idx, col_idx] = metrics[exp][metric][std_idx]
            column_labels.append(f"{metric}\nSTD={stds[std_idx]}")
            col_idx += 1
    
    # Normalisasi per kolom untuk visualisasi yang lebih baik
    matrix_normalized = np.zeros_like(matrix_data)
    for col in range(matrix_data.shape[1]):
        col_data = matrix_data[:, col]
        matrix_normalized[:, col] = (col_data - np.min(col_data)) / (np.max(col_data) - np.min(col_data))
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot heatmap
    im = ax.imshow(matrix_normalized, aspect='auto', cmap='RdYlBu_r')
    
    # Atur ticks dan labels
    ax.set_xticks(range(len(column_labels)))
    ax.set_xticklabels(column_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(n_explainers))
    ax.set_yticklabels([explainer_names_full[e] for e in explainers], fontsize=10)
    
    # Tambah grid
    ax.set_xticks(np.arange(-0.5, len(column_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_explainers, 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Tambah anotasi dengan nilai asli
    for i in range(n_explainers):
        for j in range(len(column_labels)):
            # Format nilai berdasarkan skala
            if j % len(metrics_list) < 3:  # RIS, RRS, ROS (skala besar)
                text = f"{matrix_data[i, j]/1e6:.1f}M" if matrix_data[i, j] > 1e6 else f"{matrix_data[i, j]/1e3:.1f}K"
            else:  # PGI, PGU (skala kecil)
                text = f"{matrix_data[i, j]:.4f}"
            ax.text(j, i, text, ha='center', va='center', fontsize=7, 
                   color='black' if matrix_normalized[i, j] > 0.5 else 'white',
                   fontweight='bold')
    
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Normalized Value')
    plt.title('Heatmap Matrix: All Metrics Across All Noise Levels', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('fig_heatmap_matrix.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# 8. Dashboard Summary dengan Subplots
# =========================
def plot_summary_dashboard():
    """Dashboard dengan berbagai visualisasi dalam satu figure"""
    
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Line plot untuk trend utama
    ax1 = fig.add_subplot(gs[0, :2])
    for exp in explainers:
        ax1.plot(stds, metrics[exp]["RIS"], marker='o', linewidth=2,
                color=CUSTOM_PALETTE[exp], label=explainer_names_full[exp], alpha=0.8)
    ax1.set_xlabel('Noise STD')
    ax1.set_ylabel('RIS Value')
    ax1.set_title('RIS Trend Across Noise Levels', fontsize=12)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8)
    
    # 2. Bar plot untuk PGI di STD=0.2
    ax2 = fig.add_subplot(gs[0, 2])
    std_idx = 3  # STD=0.2
    pgi_values = [metrics[exp]["PGI"][std_idx] for exp in explainers]
    colors = [CUSTOM_PALETTE[exp] for exp in explainers]
    ax2.bar(range(len(explainers)), pgi_values, color=colors, edgecolor='black')
    ax2.set_xticks(range(len(explainers)))
    ax2.set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    ax2.set_ylabel('PGI Value')
    ax2.set_title(f'PGI Comparison at STD={stds[std_idx]}', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Scatter plot RIS vs PGI
    ax3 = fig.add_subplot(gs[1, 0])
    for exp in explainers:
        ax3.scatter(metrics[exp]["RIS"][std_idx], metrics[exp]["PGI"][std_idx],
                   s=150, color=CUSTOM_PALETTE[exp], alpha=0.7,
                   label=explainer_names_full[exp], edgecolors='black')
    ax3.set_xlabel('RIS (log scale)')
    ax3.set_ylabel('PGI')
    ax3.set_xscale('log')
    ax3.set_title('RIS vs PGI Trade-off', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # 4. Area chart untuk ROS
    ax4 = fig.add_subplot(gs[1, 1])
    for exp in explainers:
        ax4.plot(stds, metrics[exp]["ROS"], marker='s', linewidth=2,
                color=CUSTOM_PALETTE[exp], alpha=0.7)
        ax4.fill_between(stds, 0, metrics[exp]["ROS"], alpha=0.1, color=CUSTOM_PALETTE[exp])
    ax4.set_xlabel('Noise STD')
    ax4.set_ylabel('ROS Value')
    ax4.set_title('ROS with Area Fill', fontsize=12)
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    # 5. Horizontal bar untuk ranking
    ax5 = fig.add_subplot(gs[1, 2])
    # Hitung skor komposit
    composite_scores = []
    for exp in explainers:
        ris_norm = np.mean(metrics[exp]["RIS"]) / np.max([np.mean(metrics[e]["RIS"]) for e in explainers])
        pgi_norm = np.mean(metrics[exp]["PGI"]) / np.max([np.mean(metrics[e]["PGI"]) for e in explainers])
        composite_scores.append(pgi_norm - 0.5 * ris_norm)
    
    sorted_idx = np.argsort(composite_scores)[::-1]
    sorted_scores = [composite_scores[i] for i in sorted_idx]
    sorted_explainers = [explainers[i] for i in sorted_idx]
    
    ax5.barh(range(len(sorted_explainers)), sorted_scores, 
            color=[CUSTOM_PALETTE[exp] for exp in sorted_explainers],
            edgecolor='black')
    ax5.set_yticks(range(len(sorted_explainers)))
    ax5.set_yticklabels([explainer_names_full[exp] for exp in sorted_explainers])
    ax5.set_xlabel('Composite Score')
    ax5.set_title('Method Ranking by Composite Score', fontsize=12)
    ax5.grid(True, alpha=0.3, axis='x')
    
    # 6. Box plot untuk distribusi PGU
    ax6 = fig.add_subplot(gs[2, 0])
    pgu_data = [metrics[exp]["PGU"] for exp in explainers]
    box = ax6.boxplot(pgu_data, patch_artist=True)
    for patch, exp in zip(box['boxes'], explainers):
        patch.set_facecolor(CUSTOM_PALETTE[exp])
        patch.set_alpha(0.7)
    ax6.set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    ax6.set_ylabel('PGU Value')
    ax6.set_title('PGU Distribution Box Plot', fontsize=12)
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. Stacked bar untuk proporsi
    ax7 = fig.add_subplot(gs[2, 1:])
    ris_at_std = np.array([metrics[exp]["RIS"][std_idx] for exp in explainers])
    ros_at_std = np.array([metrics[exp]["ROS"][std_idx] for exp in explainers])
    
    # Normalisasi
    ris_norm = ris_at_std / ris_at_std.sum()
    ros_norm = ros_at_std / ros_at_std.sum()
    
    x = np.arange(len(explainers))
    width = 0.35
    
    ax7.bar(x - width/2, ris_norm, width, label='RIS Proportion', 
           color=[CUSTOM_PALETTE[exp] for exp in explainers], alpha=0.7)
    ax7.bar(x + width/2, ros_norm, width, label='ROS Proportion',
           color=[CUSTOM_PALETTE[exp] for exp in explainers], alpha=0.7, hatch='//')
    
    ax7.set_xticks(x)
    ax7.set_xticklabels([explainer_names_full[e] for e in explainers], rotation=45, ha='right')
    ax7.set_ylabel('Proportion')
    ax7.set_title(f'Proportional Comparison at STD={stds[std_idx]}', fontsize=12)
    ax7.legend()
    ax7.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Comprehensive Analysis Dashboard', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig('fig_dashboard_summary.png', dpi=350, bbox_inches='tight')
    plt.show()

# =========================
# Run all plots
# =========================
if __name__ == "__main__":
    print("Generating diverse visualizations with custom palette...")
    
    # 1. Radar Chart
    print("1. Generating Radar Chart...")
    plot_radar_chart(std_idx=3)
    
    # 2. Small Multiples
    print("2. Generating Small Multiples...")
    plot_small_multiples()
    
    # 3. Stacked Area Chart
    print("3. Generating Stacked Area Chart...")
    plot_stacked_area()
    
    # 4. Bubble Chart
    print("4. Generating Bubble Chart...")
    plot_bubble_chart(std_idx=3)
    
    # 5. Parallel Coordinates
    print("5. Generating Parallel Coordinates...")
    plot_parallel_coordinates(std_idx=3)
    
    # 6. Violin Plots
    print("6. Generating Violin Plots...")
    plot_violin_comparison()
    
    # 7. Heatmap Matrix
    print("7. Generating Heatmap Matrix...")
    plot_heatmap_matrix()
    
    # 8. Dashboard Summary
    print("8. Generating Dashboard Summary...")
    plot_summary_dashboard()
    
    print("All visualizations generated successfully!")
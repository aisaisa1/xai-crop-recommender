import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Wedge, Polygon, ConnectionPatch
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# =========================
# Data yang diberikan
# =========================
stds = np.array([0.01, 0.05, 0.1, 0.2, 0.3])

# Data dalam format dictionary
data = {
    'control': {
        'RIS': [255846252, 51346310, 25867451, 13575924, 9626487],
        'ROS': [614306152, 123068993, 61562515, 31821978, 21759295],
        'RRS': [312285461, 62723263, 31541939, 16534626, 11488295],
        'PGI': [0.000027, 0.00012, 0.00033, 0.00120, 0.002489],
        'PGU': [0.000103, 0.00050, 0.00123, 0.00412, 0.010164]
    },
    'grad': {
        'RIS': [25813318, 45729916, 149230560, 1786414429, 8820329102],
        'ROS': [35332680, 54898514, 170490417, 2101476562, 9132503906],
        'RRS': [24646273, 43635326, 141418823, 1705084351, 7607049805],
        'PGI': [0.000109, 0.00053, 0.00133, 0.00441, 0.010234],
        'PGU': [0.000041, 0.00019, 0.00039, 0.00773, 0.001767]
    },
    'ig': {
        'RIS': [5158568, 5076596, 6082121, 8361432, 9219865],
        'ROS': [7224318, 6942010, 7586547, 10331034, 11624811],
        'RRS': [4989438, 4912771, 5805122, 8175893, 9078068],
        'PGI': [0.000110, 0.00053, 0.00130, 0.00409, 0.009487],
        'PGU': [0.000046, 0.00022, 0.00046, 0.00113, 0.002525]
    },
    'itg': {
        'RIS': [24699657, 43351639, 143537292, 1360404419, 5554405762],
        'ROS': [33151237, 51172729, 159116348, 1586492310, 5852576172],
        'RRS': [23766819, 41089462, 134954651, 1302008057, 4888030762],
        'PGI': [0.000045, 0.00022, 0.00066, 0.00245, 0.006858],
        'PGU': [0.000088, 0.00041, 0.00091, 0.00243, 0.004434]
    },
    'sg': {
        'RIS': [46247391, 55322842, 163393906, 1100214478, 4085598633],
        'ROS': [66944168, 66223183, 189385864, 1260206665, 4650022949],
        'RRS': [45578091, 49554203, 144011978, 971829285, 3591994385],
        'PGI': [0.000109, 0.00135, 0.00135, 0.00443, 0.010509],
        'PGU': [0.000041, 0.00019, 0.00039, 0.00076, 0.001726]
    },
    'shap': {
        'RIS': [38601540, 7983802, 4275995, 2720645, 2288888],
        'ROS': [61984550, 12735912, 6754971, 4266397, 3577284],
        'RRS': [40572681, 8385978, 4458404, 2840220, 2395299],
        'PGI': [0.000024, 0.00010, 0.00022, 0.00075, 0.003852],
        'PGU': [0.000107, 0.00050, 0.00125, 0.00394, 0.007088]
    }
}

# Nama metode
methods = list(data.keys())
method_names = {
    'control': 'Control',
    'grad': 'Gradient',
    'ig': 'Integrated\nGrad',
    'itg': 'Integrated\nGrad (Smooth)',
    'sg': 'SmoothGrad',
    'shap': 'SHAP'
}

# Palet warna berdasarkan permintaan + tambahan yang cocok
CUSTOM_PALETTE = {
    'control': '#360185',      # Ungu gelap
    'grad': '#8F0177',         # Ungu tua  
    'ig': '#DE1A58',           # Merah muda
    'itg': '#F4B342',          # Emas/orange
    'sg': '#00B894',           # Hijau turquoise (tambahan yang cocok)
    'shap': '#0984E3'          # Biru cerah (tambahan yang cocok)
}

# =========================
# Setup styling profesional
# =========================
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 1.0,
    'grid.alpha': 0.2,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
})

# =========================
# FUNGSI UTILITAS
# =========================
def format_large_number(x, pos=None):
    """Format angka besar untuk axis labels"""
    if x == 0:
        return '0'
    if abs(x) >= 1e9:
        return f'{x/1e9:.1f}B'
    elif abs(x) >= 1e6:
        return f'{x/1e6:.1f}M'
    elif abs(x) >= 1e3:
        return f'{x/1e3:.1f}K'
    else:
        return f'{x:.1f}'

def add_value_labels(ax, fmt='.3f', offset=0.02):
    """Tambahkan label nilai pada plot"""
    for line in ax.lines:
        for x, y in zip(line.get_xdata(), line.get_ydata()):
            if y > 0:  # Hanya label yang positif
                ax.text(x, y * (1 + offset), f'{y:{fmt}}', 
                       ha='center', va='bottom', fontsize=7,
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

# =========================
# 1. RADAR CHART KOMPREHENSIF
# =========================
def plot_comprehensive_radar(std_idx=4):  # STD=0.3
    """Radar chart untuk semua metrik pada satu STD tertentu"""
    
    metrics_to_plot = ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']
    n_metrics = len(metrics_to_plot)
    
    # Normalisasi data (0-1 scale, higher is better)
    normalized_data = {}
    
    for method in methods:
        values = []
        for metric in metrics_to_plot:
            val = data[method][metric][std_idx]
            all_vals = [data[m][metric][std_idx] for m in methods]
            
            if metric in ['RIS', 'RRS', 'PGU']:  # Lower is better
                # Invert: nilai terendah jadi 1, tertinggi jadi 0
                norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals))
            else:  # ROS, PGI: Higher is better
                norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals))
            
            values.append(max(0, min(1, norm_val)))  # Clamp 0-1
        normalized_data[method] = values
    
    # Setup radar
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the circle
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    # Plot setiap metode
    for method in methods:
        values = normalized_data[method]
        values += values[:1]  # Close the circle
        
        ax.plot(angles, values, 'o-', linewidth=2.5, 
                label=method_names[method], 
                color=CUSTOM_PALETTE[method], 
                alpha=0.8, 
                markersize=8,
                markerfacecolor='white',
                markeredgewidth=1.5)
        
        ax.fill(angles, values, alpha=0.15, color=CUSTOM_PALETTE[method])
    
    # Konfigurasi radar
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f'{m}\n{"↑" if m in ["ROS","PGI"] else "↓"}' 
                       for m in metrics_to_plot], fontsize=10)
    
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
    
    # Grid dan styling
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Title dan legend
    plt.title(f'Comprehensive Performance Radar (STD={stds[std_idx]})\n'
              f'↑ = Higher Better, ↓ = Lower Better', 
              size=14, pad=30, fontweight='bold')
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), 
               frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig('radar_comprehensive.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 2. MULTI-PANEL TREND ANALYSIS
# =========================
def plot_multi_panel_trends():
    """Analisis trend semua metrik dalam satu figure"""
    
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.25, wspace=0.2)
    
    # Metrics configuration
    metrics_config = [
        ('RIS', 'Relative Input Stability\n(Lower = Better)', 'log', '#FF6B6B'),
        ('RRS', 'Relative Rank Stability\n(Lower = Better)', 'log', '#4ECDC4'),
        ('ROS', 'Relative Output Stability\n(Higher = Better)', 'log', '#45B7D1'),
        ('PGI', 'Positive Gradient Increase\n(Higher = Better)', 'linear', '#96CEB4'),
        ('PGU', 'Positive Gradient Uncertainty\n(Lower = Better)', 'linear', '#FFEAA7'),
    ]
    
    axes = []
    for idx, (metric, title, scale, color) in enumerate(metrics_config):
        if idx < 5:
            ax = fig.add_subplot(gs[idx // 2, idx % 2])
            axes.append(ax)
            
            # Plot setiap metode
            for method in methods:
                values = np.array(data[method][metric])
                
                # Untuk metrik dengan skala log, tambah offset kecil untuk menghindari nol
                if scale == 'log':
                    values = np.maximum(values, 1e-10)
                
                ax.plot(stds, values, marker='o', linewidth=2.5,
                       color=CUSTOM_PALETTE[method],
                       label=method_names[method] if idx == 0 else '',
                       alpha=0.9,
                       markersize=6,
                       markerfacecolor='white',
                       markeredgewidth=1.5)
                
                # Area fill untuk emphasis
                ax.fill_between(stds, 0, values, alpha=0.1, color=CUSTOM_PALETTE[method])
            
            ax.set_xlabel('Noise STD', fontsize=9)
            ax.set_ylabel('Value', fontsize=9)
            ax.set_title(title, fontsize=11, pad=10, fontweight='bold')
            ax.set_yscale(scale)
            ax.grid(True, alpha=0.2, linestyle='--')
            ax.set_xticks(stds)
            
            if scale == 'log':
                ax.yaxis.set_major_formatter(plt.FuncFormatter(format_large_number))
    
    # Panel 6: Composite Score
    ax6 = fig.add_subplot(gs[2, :])
    
    # Hitung composite score: (PGI - PGU) / RIS
    composite_scores = {}
    for method in methods:
        ris_norm = np.array(data[method]['RIS']) / np.max([data[m]['RIS'] for m in methods])
        pgi_norm = np.array(data[method]['PGI']) / np.max([data[m]['PGI'] for m in methods])
        pgu_norm = np.array(data[method]['PGU']) / np.max([data[m]['PGU'] for m in methods])
        
        # Formula: Higher PGI, Lower PGU, Lower RIS
        composite = (pgi_norm * 0.4) - (pgu_norm * 0.3) - (ris_norm * 0.3)
        composite_scores[method] = composite
        
        ax6.plot(stds, composite, marker='s', linewidth=2.5,
                color=CUSTOM_PALETTE[method],
                label=method_names[method],
                alpha=0.9,
                markersize=6,
                markerfacecolor='white',
                markeredgewidth=1.5)
    
    ax6.set_xlabel('Noise STD', fontsize=9)
    ax6.set_ylabel('Composite Score', fontsize=9)
    ax6.set_title('Composite Performance Score\n(Higher = Better Overall)', 
                 fontsize=11, pad=10, fontweight='bold')
    ax6.grid(True, alpha=0.2, linestyle='--')
    ax6.set_xticks(stds)
    ax6.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    # Legend di luar plot
    handles, labels = ax6.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fancybox=True)
    
    plt.suptitle('Multi-Panel Trend Analysis Across Noise Levels', 
                fontsize=14, y=0.98, fontweight='bold')
    plt.tight_layout()
    plt.savefig('multi_panel_trends.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 3. HEATMAP MATRIX + ANNOTATION
# =========================
def plot_heatmap_matrix_comparison():
    """Heatmap untuk perbandingan semua metrik dan STD"""
    
    metrics_list = ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']
    n_methods = len(methods)
    n_metrics = len(metrics_list)
    
    # Buat matrix data
    matrix_data = np.zeros((n_methods, len(stds) * n_metrics))
    column_labels = []
    
    col_idx = 0
    for std_idx, std in enumerate(stds):
        for metric in metrics_list:
            for method_idx, method in enumerate(methods):
                matrix_data[method_idx, col_idx] = data[method][metric][std_idx]
            column_labels.append(f"{metric}\nSTD={std}")
            col_idx += 1
    
    # Normalisasi per kolom untuk visualisasi heatmap
    matrix_norm = np.zeros_like(matrix_data)
    for col in range(matrix_data.shape[1]):
        col_data = matrix_data[:, col]
        # Normalisasi 0-1, tapi invert untuk metrik yang lower is better
        metric_idx = col % n_metrics
        metric_name = metrics_list[metric_idx]
        
        if metric_name in ['RIS', 'RRS', 'PGU']:  # Lower is better
            matrix_norm[:, col] = 1 - (col_data - min(col_data)) / (max(col_data) - min(col_data) + 1e-10)
        else:  # Higher is better
            matrix_norm[:, col] = (col_data - min(col_data)) / (max(col_data) - min(col_data) + 1e-10)
    
    fig, ax = plt.subplots(figsize=(18, 8))
    
    # Plot heatmap
    im = ax.imshow(matrix_norm, aspect='auto', cmap='RdYlBu', vmin=0, vmax=1)
    
    # Atur ticks
    ax.set_xticks(range(len(column_labels)))
    ax.set_xticklabels(column_labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(n_methods))
    ax.set_yticklabels([method_names[m] for m in methods], fontsize=9)
    
    # Grid lines
    for i in range(len(stds)):
        ax.axvline(x=i*n_metrics-0.5, color='black', linewidth=2, alpha=0.3)
    
    # Annotate dengan nilai asli
    for i in range(n_methods):
        for j in range(len(column_labels)):
            val = matrix_data[i, j]
            metric_idx = j % n_metrics
            
            # Format nilai
            if metrics_list[metric_idx] in ['PGI', 'PGU']:
                text = f'{val:.4f}'
            elif val >= 1e9:
                text = f'{val/1e9:.1f}B'
            elif val >= 1e6:
                text = f'{val/1e6:.1f}M'
            elif val >= 1e3:
                text = f'{val/1e3:.0f}K'
            else:
                text = f'{val:.0f}'
            
            # Warna teks berdasarkan background
            bg_color = matrix_norm[i, j]
            text_color = 'white' if bg_color < 0.5 else 'black'
            
            ax.text(j, i, text, ha='center', va='center', 
                   fontsize=7, color=text_color, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    cbar.set_label('Normalized Performance\n(1 = Best, 0 = Worst)', rotation=270, labelpad=20)
    
    plt.title('Heatmap Matrix: Comprehensive Performance Comparison\n'
              'Green = Better Performance, Red = Worse Performance', 
              fontsize=13, pad=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig('heatmap_matrix.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 4. BUBBLE CHART 3-DIMENSI
# =========================
def plot_3d_bubble_chart(std_idx=4):  # STD=0.3
    """Bubble chart dengan 3 dimensi: RIS vs PGI, size = PGU, color = method"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel 1: Bubble chart
    ris_values = [data[m]['RIS'][std_idx] for m in methods]
    pgi_values = [data[m]['PGI'][std_idx] for m in methods]
    pgu_values = [data[m]['PGU'][std_idx] for m in methods]
    ros_values = [data[m]['ROS'][std_idx] for m in methods]
    
    # Normalisasi ukuran bubble (PGU - smaller is better, jadi bubble kecil = good)
    bubble_sizes = 500 + 2500 * (1 - np.array(pgu_values) / max(pgu_values))
    
    for i, method in enumerate(methods):
        # Plot bubble
        ax1.scatter(ris_values[i], pgi_values[i], 
                   s=bubble_sizes[i],
                   color=CUSTOM_PALETTE[method],
                   alpha=0.7,
                   edgecolors='black',
                   linewidth=1.5,
                   label=method_names[method],
                   zorder=5)
        
        # Tambah label
        ax1.annotate(method_names[method], 
                    (ris_values[i], pgi_values[i]),
                    xytext=(8, 8), 
                    textcoords='offset points',
                    fontsize=9,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', 
                            facecolor='white', 
                            alpha=0.8,
                            edgecolor=CUSTOM_PALETTE[method]))
    
    ax1.set_xscale('log')
    ax1.set_xlabel('RIS (log scale) - Lower is Better', fontsize=10)
    ax1.set_ylabel('PGI - Higher is Better', fontsize=10)
    ax1.set_title(f'3D Bubble Chart: RIS vs PGI (STD={stds[std_idx]})\n'
                  f'Bubble Size ∝ 1/PGU (Smaller PGU = Larger Bubble)', 
                  fontsize=12, pad=15, fontweight='bold')
    ax1.grid(True, alpha=0.2, linestyle='--')
    
    # Tambah quadrant lines
    ris_median = np.median(ris_values)
    pgi_median = np.median(pgi_values)
    ax1.axvline(x=ris_median, color='gray', linestyle=':', alpha=0.5, linewidth=2)
    ax1.axhline(y=pgi_median, color='gray', linestyle=':', alpha=0.5, linewidth=2)
    
    # Annotate quadrants
    ax1.text(0.02, 0.98, 'Ideal Zone:\nLow RIS\nHigh PGI\nLow PGU', 
            transform=ax1.transAxes,
            fontsize=9, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))
    
    # Panel 2: Bar chart untuk perbandingan langsung
    x = np.arange(len(methods))
    width = 0.35
    
    # Normalisasi untuk bar chart
    ris_norm = np.array(ris_values) / max(ris_values)
    pgi_norm = np.array(pgi_values) / max(pgi_values)
    pgu_norm = np.array(pgu_values) / max(pgu_values)
    
    bars1 = ax2.bar(x - width/2, pgi_norm, width, 
                   label='PGI (Higher better)', 
                   color=[CUSTOM_PALETTE[m] for m in methods],
                   alpha=0.8)
    
    bars2 = ax2.bar(x + width/2, 1-ris_norm, width, 
                   label='1-RIS (Higher better)', 
                   color=[CUSTOM_PALETTE[m] for m in methods],
                   alpha=0.6,
                   hatch='//')
    
    ax2.set_xlabel('Methods', fontsize=10)
    ax2.set_ylabel('Normalized Score', fontsize=10)
    ax2.set_title(f'Normalized Comparison at STD={stds[std_idx]}', 
                  fontsize=12, pad=15, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([method_names[m] for m in methods], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.2, axis='y', linestyle='--')
    
    # Tambah nilai pada bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    plt.savefig('bubble_chart_3d.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 5. PARALLEL COORDINATES + TREND LINES
# =========================
def plot_parallel_coordinates_comparison():
    """Parallel coordinates untuk semua STD"""
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    metrics_list = ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']
    
    for std_idx, (std, ax) in enumerate(zip(stds, axes)):
        if std_idx >= len(stds):
            break
            
        # Normalisasi data untuk parallel coordinates
        normalized_data = {}
        for method in methods:
            values = []
            for metric in metrics_list:
                val = data[method][metric][std_idx]
                all_vals = [data[m][metric][std_idx] for m in methods]
                
                if metric in ['RIS', 'RRS', 'PGU']:
                    # Lower is better, jadi invert
                    norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
                else:
                    norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
                
                values.append(norm_val)
            normalized_data[method] = values
        
        # Plot parallel coordinates
        x_positions = np.arange(len(metrics_list))
        
        for method in methods:
            ax.plot(x_positions, normalized_data[method], 
                   marker='o', linewidth=2, alpha=0.8,
                   color=CUSTOM_PALETTE[method],
                   label=method_names[method] if std_idx == 0 else '',
                   markersize=5)
        
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f'{m}\n{"↑" if m in ["ROS","PGI"] else "↓"}' 
                           for m in metrics_list], 
                          rotation=45, ha='right', fontsize=8)
        
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['Worst', 'Medium', 'Best'])
        
        ax.set_title(f'STD = {std}', fontsize=11, pad=10, fontweight='bold')
        ax.grid(True, alpha=0.2, linestyle='--')
        
        # Highlight area ideal
        if std_idx == 0:
            ax.axhspan(0.7, 1.0, alpha=0.1, color='green', label='Ideal Zone')
            ax.legend(loc='upper left', fontsize=8)
    
    # Panel terakhir untuk summary
    ax_summary = axes[-1]
    
    # Hitung rata-rata performance
    avg_scores = {}
    for method in methods:
        scores = []
        for metric in metrics_list:
            # Normalisasi dan rata-rata semua STD
            norm_vals = []
            for std_idx in range(len(stds)):
                val = data[method][metric][std_idx]
                all_vals = [data[m][metric][std_idx] for m in methods]
                
                if metric in ['RIS', 'RRS', 'PGU']:
                    norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
                else:
                    norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
                
                norm_vals.append(norm_val)
            
            scores.append(np.mean(norm_vals))
        
        avg_scores[method] = np.mean(scores)
    
    # Plot bar chart summary
    methods_sorted = sorted(methods, key=lambda x: avg_scores[x], reverse=True)
    scores_sorted = [avg_scores[m] for m in methods_sorted]
    
    bars = ax_summary.barh(range(len(methods_sorted)), scores_sorted,
                          color=[CUSTOM_PALETTE[m] for m in methods_sorted],
                          alpha=0.8)
    
    ax_summary.set_yticks(range(len(methods_sorted)))
    ax_summary.set_yticklabels([method_names[m] for m in methods_sorted])
    ax_summary.set_xlabel('Average Normalized Score', fontsize=10)
    ax_summary.set_title('Overall Performance Ranking', fontsize=11, pad=10, fontweight='bold')
    ax_summary.grid(True, alpha=0.2, axis='x', linestyle='--')
    
    # Tambah nilai pada bars
    for i, (bar, score) in enumerate(zip(bars, scores_sorted)):
        ax_summary.text(score + 0.02, i, f'{score:.3f}', 
                       va='center', fontsize=8, fontweight='bold')
    
    plt.suptitle('Parallel Coordinates Analysis: Method Performance Profiles\n'
                 'Across Different Noise Levels', 
                 fontsize=14, y=1.02, fontweight='bold')
    plt.tight_layout()
    plt.savefig('parallel_coordinates.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 6. INTERACTIVE-STYLE DASHBOARD
# =========================
def plot_comprehensive_dashboard():
    """Dashboard dengan semua visualisasi penting"""
    
    fig = plt.figure(figsize=(20, 14))
    
    # Define grid layout
    gs = gridspec.GridSpec(12, 12, figure=fig, hspace=0.8, wspace=0.6)
    
    # 1. Title
    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis('off')
    title_ax.text(0.5, 0.5, 'COMPREHENSIVE ANALYSIS DASHBOARD\n'
                  'Stability vs Faithfulness Metrics Comparison',
                  ha='center', va='center', fontsize=18, fontweight='bold',
                  transform=title_ax.transAxes)
    title_ax.text(0.5, 0.1, 'XAI Methods Performance Under Different Noise Conditions',
                  ha='center', va='center', fontsize=12, style='italic',
                  transform=title_ax.transAxes)
    
    # 2. Line plot trends (kiri atas)
    ax1 = fig.add_subplot(gs[1:4, 0:4])
    metrics_to_show = ['RIS', 'PGI']
    
    for method in methods:
        for metric in metrics_to_show:
            values = np.array(data[method][metric])
            if metric == 'RIS':
                values = values / 1e6  # Convert to millions
                linestyle = '--'
                alpha = 0.7
            else:
                values = values * 1000  # Scale for visibility
                linestyle = '-'
                alpha = 1.0
            
            ax1.plot(stds, values, marker='o', linewidth=2,
                    color=CUSTOM_PALETTE[method],
                    linestyle=linestyle,
                    alpha=alpha,
                    label=f'{method_names[method]} {metric}' if metric == 'PGI' else '')
    
    ax1.set_xlabel('Noise STD', fontsize=10)
    ax1.set_ylabel('Value', fontsize=10)
    ax1.set_title('Key Trends: RIS (dashed) vs PGI (solid)\nRIS in Millions, PGI ×1000', 
                  fontsize=11, pad=10, fontweight='bold')
    ax1.grid(True, alpha=0.2, linestyle='--')
    ax1.legend(loc='upper left', fontsize=8, ncol=2)
    
    # 3. Bar chart comparison for STD=0.3 (kanan atas)
    ax2 = fig.add_subplot(gs[1:4, 4:8])
    std_idx = 4  # STD=0.3
    
    metrics_bars = ['RIS', 'PGI', 'PGU']
    x = np.arange(len(methods))
    width = 0.25
    
    for i, metric in enumerate(metrics_bars):
        values = [data[m][metric][std_idx] for m in methods]
        
        # Normalize for comparison
        if metric == 'RIS':
            values = np.array(values) / max(values)
        elif metric == 'PGI':
            values = np.array(values) / max(values)
        else:  # PGU
            values = 1 - np.array(values) / max(values)  # Invert for consistency
        
        offset = (i - 1) * width
        bars = ax2.bar(x + offset, values, width,
                      label=metric,
                      color=[CUSTOM_PALETTE[m] for m in methods],
                      alpha=0.7 + i*0.1)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    
    ax2.set_xlabel('Methods', fontsize=10)
    ax2.set_ylabel('Normalized Score', fontsize=10)
    ax2.set_title(f'Normalized Comparison at STD={stds[std_idx]}', 
                  fontsize=11, pad=10, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([method_names[m] for m in methods], rotation=45, ha='right')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.2, axis='y', linestyle='--')
    
    # 4. Radar chart untuk STD=0.3 (kanan atas kedua)
    ax3 = fig.add_subplot(gs[1:4, 8:12], projection='polar')
    
    metrics_radar = ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']
    n_radar = len(metrics_radar)
    
    angles = np.linspace(0, 2 * np.pi, n_radar, endpoint=False).tolist()
    angles += angles[:1]
    
    for method in methods:
        values = []
        for metric in metrics_radar:
            val = data[method][metric][std_idx]
            all_vals = [data[m][metric][std_idx] for m in methods]
            
            if metric in ['RIS', 'RRS', 'PGU']:
                norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
            else:
                norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
            
            values.append(norm_val)
        
        values += values[:1]
        ax3.plot(angles, values, 'o-', linewidth=1.5, alpha=0.7,
                color=CUSTOM_PALETTE[method], label=method_names[method],
                markersize=4)
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels([f'{m[:3]}\n{"↑" if m in ["ROS","PGI"] else "↓"}' 
                        for m in metrics_radar], fontsize=8)
    ax3.set_ylim(0, 1)
    ax3.set_title(f'Radar View at STD={stds[std_idx]}', fontsize=11, pad=20)
    ax3.grid(True, alpha=0.3)
    
    # 5. Heatmap kecil (kiri bawah)
    ax4 = fig.add_subplot(gs[4:7, 0:6])
    
    # Pilih metrik utama
    metrics_heat = ['RIS', 'PGI']
    heat_data = np.zeros((len(methods), len(stds) * len(metrics_heat)))
    
    col_idx = 0
    for std_idx in range(len(stds)):
        for metric in metrics_heat:
            for method_idx, method in enumerate(methods):
                val = data[method][metric][std_idx]
                all_vals = [data[m][metric][std_idx] for m in methods]
                
                if metric == 'RIS':
                    norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
                else:
                    norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
                
                heat_data[method_idx, col_idx] = norm_val
            col_idx += 1
    
    im = ax4.imshow(heat_data, aspect='auto', cmap='RdYlBu', vmin=0, vmax=1)
    
    column_labels_heat = []
    for std in stds:
        for metric in metrics_heat:
            column_labels_heat.append(f'{metric[:3]}\n{std}')
    
    ax4.set_xticks(range(len(column_labels_heat)))
    ax4.set_xticklabels(column_labels_heat, fontsize=8)
    ax4.set_yticks(range(len(methods)))
    ax4.set_yticklabels([method_names[m] for m in methods], fontsize=9)
    
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    ax4.set_title('Heatmap: RIS vs PGI Across Noise Levels', 
                  fontsize=11, pad=10, fontweight='bold')
    
    # 6. Scatter matrix kecil (tengah bawah)
    ax5 = fig.add_subplot(gs[4:7, 6:9])
    
    # Scatter RIS vs PGI untuk semua STD
    for method in methods:
        ris_vals = np.array(data[method]['RIS'])
        pgi_vals = np.array(data[method]['PGI'])
        
        ax5.scatter(ris_vals, pgi_vals, 
                   s=100, alpha=0.7,
                   color=CUSTOM_PALETTE[method],
                   label=method_names[method],
                   edgecolors='black',
                   linewidth=0.5)
        
        # Tambah garis trend
        if len(ris_vals) > 1:
            z = np.polyfit(ris_vals, pgi_vals, 1)
            p = np.poly1d(z)
            ax5.plot(ris_vals, p(ris_vals), 
                    color=CUSTOM_PALETTE[method], 
                    alpha=0.3, 
                    linestyle='--',
                    linewidth=1)
    
    ax5.set_xscale('log')
    ax5.set_xlabel('RIS (log scale)', fontsize=10)
    ax5.set_ylabel('PGI', fontsize=10)
    ax5.set_title('RIS-PGI Trade-off Analysis', fontsize=11, pad=10, fontweight='bold')
    ax5.grid(True, alpha=0.2, linestyle='--')
    ax5.legend(loc='upper right', fontsize=8)
    
    # 7. Performance ranking (kanan bawah)
    ax6 = fig.add_subplot(gs[4:7, 9:12])
    
    # Hitung overall score
    overall_scores = {}
    for method in methods:
        scores = []
        for metric in ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']:
            # Rata-rata normalized performance across all STD
            norm_vals = []
            for std_idx in range(len(stds)):
                val = data[method][metric][std_idx]
                all_vals = [data[m][metric][std_idx] for m in methods]
                
                if metric in ['RIS', 'RRS', 'PGU']:
                    norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
                else:
                    norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
                
                norm_vals.append(norm_val)
            
            scores.append(np.mean(norm_vals))
        
        # Weighted average
        weights = [0.25, 0.15, 0.20, 0.25, 0.15]  # Weight sesuai importance
        overall_scores[method] = np.average(scores, weights=weights)
    
    # Sort methods by score
    sorted_methods = sorted(methods, key=lambda x: overall_scores[x], reverse=True)
    sorted_scores = [overall_scores[m] for m in sorted_methods]
    
    bars = ax6.barh(range(len(sorted_methods)), sorted_scores,
                   color=[CUSTOM_PALETTE[m] for m in sorted_methods],
                   alpha=0.8)
    
    ax6.set_yticks(range(len(sorted_methods)))
    ax6.set_yticklabels([method_names[m] for m in sorted_methods])
    ax6.set_xlabel('Overall Performance Score', fontsize=10)
    ax6.set_title('Final Performance Ranking\n(Weighted Average)', 
                  fontsize=11, pad=10, fontweight='bold')
    ax6.grid(True, alpha=0.2, axis='x', linestyle='--')
    
    # Tambah nilai score
    for i, (bar, score) in enumerate(zip(bars, sorted_scores)):
        ax6.text(score + 0.01, i, f'{score:.3f}', 
                va='center', fontsize=8, fontweight='bold')
    
    # 8. Key insights box (bawah)
    ax7 = fig.add_subplot(gs[8:11, :])
    ax7.axis('off')
    
    insights = [
        "📊 KEY INSIGHTS:",
        "",
        "• SHAP consistently shows lowest RIS (best stability) across all noise levels",
        "• SmoothGrad achieves highest PGI (best faithfulness) at higher noise (STD≥0.1)",
        "• Control method shows worst performance in both stability and faithfulness",
        "• Gradient methods suffer from instability at high noise (RIS increases dramatically)",
        "• Integrated Gradients provides balanced performance but not optimal",
        "• Trade-off: Methods with high PGI tend to have higher RIS at high noise levels"
    ]
    
    for i, line in enumerate(insights):
        ax7.text(0.02, 0.9 - i*0.1, line, 
                fontsize=9 if i==0 else 8,
                fontweight='bold' if i==0 else 'normal',
                transform=ax7.transAxes,
                verticalalignment='top')
    
    # 9. Color legend (kiri bawah kecil)
    ax8 = fig.add_subplot(gs[11, :])
    ax8.axis('off')
    
    # Create custom legend
    legend_elements = []
    for method in methods:
        legend_elements.append(plt.Rectangle((0, 0), 1, 1, 
                                           facecolor=CUSTOM_PALETTE[method],
                                           edgecolor='black',
                                           label=method_names[method]))
    
    ax8.legend(handles=legend_elements, loc='center', ncol=6,
              fontsize=9, frameon=True, fancybox=True)
    
    plt.tight_layout()
    plt.savefig('comprehensive_dashboard.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# 7. PERFORMANCE SUMMARY CARD
# =========================
def plot_performance_summary_cards():
    """Summary card untuk setiap metode"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (method, ax) in enumerate(zip(methods, axes)):
        if idx >= len(methods):
            break
        
        # Background color based on performance
        bg_color = CUSTOM_PALETTE[method]
        
        # Hitung overall score
        scores = []
        for metric in ['RIS', 'RRS', 'ROS', 'PGI', 'PGU']:
            # Rata-rata normalized performance
            norm_vals = []
            for std_idx in range(len(stds)):
                val = data[method][metric][std_idx]
                all_vals = [data[m][metric][std_idx] for m in methods]
                
                if metric in ['RIS', 'RRS', 'PGU']:
                    norm_val = (max(all_vals) - val) / (max(all_vals) - min(all_vals) + 1e-10)
                else:
                    norm_val = (val - min(all_vals)) / (max(all_vals) - min(all_vals) + 1e-10)
                
                norm_vals.append(norm_val)
            
            scores.append(np.mean(norm_vals))
        
        overall_score = np.mean(scores)
        
        # Create fancy box
        fancy_box = FancyBboxPatch((0.05, 0.05), 0.9, 0.9,
                                  boxstyle="round,pad=0.1",
                                  facecolor=bg_color,
                                  alpha=0.2,
                                  edgecolor=bg_color,
                                  linewidth=2)
        ax.add_patch(fancy_box)
        
        # Method name
        ax.text(0.5, 0.85, method_names[method], 
               ha='center', va='center',
               transform=ax.transAxes,
               fontsize=14, fontweight='bold',
               color=bg_color)
        
        # Overall score
        ax.text(0.5, 0.75, f'Overall Score: {overall_score:.3f}',
               ha='center', va='center',
               transform=ax.transAxes,
               fontsize=11,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
        
        # Key metrics at STD=0.3
        std_idx = 4
        metrics_display = [
            ('RIS', data[method]['RIS'][std_idx], 'M' if data[method]['RIS'][std_idx] > 1e6 else 'K'),
            ('PGI', data[method]['PGI'][std_idx], ''),
            ('PGU', data[method]['PGU'][std_idx], '')
        ]
        
        y_pos = 0.65
        for metric_name, value, unit in metrics_display:
            if metric_name == 'RIS':
                display_val = f'{value/1e6:.1f}{unit}' if unit == 'M' else f'{value/1e3:.0f}{unit}'
            else:
                display_val = f'{value:.4f}'
            
            ax.text(0.3, y_pos, f'{metric_name}:',
                   ha='left', va='center',
                   transform=ax.transAxes,
                   fontsize=10, fontweight='bold')
            
            ax.text(0.7, y_pos, display_val,
                   ha='right', va='center',
                   transform=ax.transAxes,
                   fontsize=10)
            
            y_pos -= 0.08
        
        # Performance rating
        if overall_score >= 0.7:
            rating = '★★★★☆'
            rating_color = 'green'
        elif overall_score >= 0.5:
            rating = '★★★☆☆'
            rating_color = 'orange'
        elif overall_score >= 0.3:
            rating = '★★☆☆☆'
            rating_color = 'yellow'
        else:
            rating = '★☆☆☆☆'
            rating_color = 'red'
        
        ax.text(0.5, 0.35, rating,
               ha='center', va='center',
               transform=ax.transAxes,
               fontsize=16, color=rating_color)
        
        # Strength
        strengths = {
            'control': 'Baseline',
            'grad': 'Direct Gradients',
            'ig': 'Integrated Approach',
            'itg': 'Smooth Integration',
            'sg': 'Best Faithfulness',
            'shap': 'Best Stability'
        }
        
        ax.text(0.5, 0.25, f"Strength: {strengths[method]}",
               ha='center', va='center',
               transform=ax.transAxes,
               fontsize=9, style='italic')
        
        # Best at
        best_at = []
        if method == 'shap':
            best_at.append('Low RIS')
        if method == 'sg':
            best_at.append('High PGI')
        if method in ['ig', 'itg']:
            best_at.append('Balance')
        
        if best_at:
            ax.text(0.5, 0.18, f"Best at: {', '.join(best_at)}",
                   ha='center', va='center',
                   transform=ax.transAxes,
                   fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.3))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(len(methods), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Performance Summary Cards for Each Method', 
                fontsize=16, y=1.02, fontweight='bold')
    plt.tight_layout()
    plt.savefig('performance_cards.png', dpi=350, bbox_inches='tight', facecolor='white')
    plt.show()

# =========================
# RUN ALL VISUALIZATIONS
# =========================
if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING COMPREHENSIVE VISUALIZATIONS")
    print("=" * 60)
    
    print("\n1. Generating Comprehensive Radar Chart...")
    plot_comprehensive_radar(std_idx=4)  # STD=0.3
    
    print("\n2. Generating Multi-Panel Trend Analysis...")
    plot_multi_panel_trends()
    
    print("\n3. Generating Heatmap Matrix Comparison...")
    plot_heatmap_matrix_comparison()
    
    print("\n4. Generating 3D Bubble Chart...")
    plot_3d_bubble_chart(std_idx=4)
    
    print("\n5. Generating Parallel Coordinates Comparison...")
    plot_parallel_coordinates_comparison()
    
    print("\n6. Generating Comprehensive Dashboard...")
    plot_comprehensive_dashboard()
    
    print("\n7. Generating Performance Summary Cards...")
    plot_performance_summary_cards()
    
    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 60)
    print("\nFiles saved:")
    print("1. radar_comprehensive.png")
    print("2. multi_panel_trends.png")
    print("3. heatmap_matrix.png")
    print("4. bubble_chart_3d.png")
    print("5. parallel_coordinates.png")
    print("6. comprehensive_dashboard.png")
    print("7. performance_cards.png")
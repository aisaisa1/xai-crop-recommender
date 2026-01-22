import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

# Data PGI dan PGU
data = {
    'STD_0.3': {
        'PGI': [0.002489, 0.010234, 0.009487, 0.006858, 0.010509, 0.003852],
        'PGU': [0.010164, 0.001767, 0.002525, 0.004434, 0.001726, 0.007088]
    },
    'STD_0.2': {
        'PGI': [0.00120, 0.00441, 0.00409, 0.00245, 0.00443, 0.00075],
        'PGU': [0.00412, 0.00773, 0.00113, 0.00243, 0.00076, 0.00394]
    },
    'STD_0.1': {
        'PGI': [0.00033, 0.00133, 0.00130, 0.00066, 0.00135, 0.00022],
        'PGU': [0.00123, 0.00039, 0.00046, 0.00091, 0.00039, 0.00125]
    },
    'STD_0.05': {
        'PGI': [0.00012, 0.00053, 0.00053, 0.00022, 0.00135, 0.00010],
        'PGU': [0.00050, 0.00019, 0.00022, 0.00041, 0.00019, 0.00050]
    },
    'STD_0.01': {
        'PGI': [0.000027, 0.000109, 0.000110, 0.000045, 0.000109, 0.000024],
        'PGU': [0.000103, 0.000041, 0.000046, 0.000088, 0.000041, 0.000107]
    }
}

methods = ['control', 'grad', 'ig', 'itg', 'sg', 'shap']
std_levels = ['0.3', '0.2', '0.1', '0.05', '0.01']

# Palette warna
colors = ['#360185', '#8F0177', '#DE1A58', '#F4B342']
cmap = LinearSegmentedColormap.from_list('custom', colors, N=len(methods))
method_colors = cmap(np.linspace(0.1, 0.9, len(methods)))

# Create figure
fig = plt.figure(figsize=(20, 12), facecolor='white')
fig.suptitle('PGI vs PGU: Performance Analysis Across Noise Levels', 
             fontsize=24, fontweight='bold', color='#360185', y=0.98)

# Layout: 2 baris, 3 kolom
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.8], hspace=0.25, wspace=0.3)

# 1. Parallel Coordinates Plot (PGI vs PGU trend)
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title('Parallel Coordinates: PGI & PGU Trends', 
              fontsize=16, fontweight='bold', color='#360185', pad=15)

# Prepare data for parallel coordinates
for i, method in enumerate(methods):
    pgi_trend = [data[f'STD_{std}']['PGI'][i] for std in std_levels]
    pgu_trend = [data[f'STD_{std}']['PGU'][i] for std in std_levels]
    
    x_pos = np.arange(len(std_levels) * 2)  # 2 metrik per STD
    
    # Gabungkan PGI dan PGU secara bergantian
    combined_values = []
    for j in range(len(std_levels)):
        combined_values.extend([pgi_trend[j], pgu_trend[j]])
    
    # Plot parallel lines
    ax1.plot(x_pos, combined_values, 'o-', color=method_colors[i], 
             linewidth=2.5, markersize=8, label=method, alpha=0.9)

# Customize parallel coordinates
x_labels = []
for std in std_levels:
    x_labels.extend([f'PGI\nσ={std}', f'PGU\nσ={std}'])
    
ax1.set_xticks(np.arange(len(x_labels)))
ax1.set_xticklabels(x_labels, fontsize=10, fontweight='bold', rotation=45)
ax1.set_yscale('log')
ax1.set_ylabel('Value (log scale)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.2, linestyle='--')
ax1.legend(loc='upper right', fontsize=9, framealpha=0.9, ncol=2)

# 2. Bubble Chart (PGI vs PGU dengan size berdasarkan STD)
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title('Bubble Chart: PGI vs PGU Comparison', 
              fontsize=16, fontweight='bold', color='#8F0177', pad=15)

# Plot bubbles untuk setiap method dan STD
for i, method in enumerate(methods):
    for j, std in enumerate(std_levels):
        pgi_val = data[f'STD_{std}']['PGI'][i]
        pgu_val = data[f'STD_{std}']['PGU'][i]
        
        # Bubble size berdasarkan STD (std lebih besar = bubble lebih besar)
        bubble_size = 1000 * (float(std) ** 2)
        
        ax2.scatter(pgi_val, pgu_val, s=bubble_size, 
                   color=method_colors[i], alpha=0.7,
                   edgecolor='white', linewidth=2)
        
        # Label untuk STD tertentu (agar tidak terlalu padat)
        if std in ['0.3', '0.01']:  # Hanya label untuk STD ekstrem
            ax2.text(pgi_val, pgu_val, f'σ={std}', 
                    fontsize=9, ha='center', va='center',
                    fontweight='bold', color='white')

# Tambahkan garis diagonal (PGI = PGU)
max_val = max([max(data[f'STD_{std}']['PGI'] + data[f'STD_{std}']['PGU']) 
               for std in std_levels])
ax2.plot([0, max_val], [0, max_val], '--', color='#360185', alpha=0.4, 
         linewidth=2, label='PGI = PGU')

ax2.set_xlabel('PGI (Performance Gain Index)', fontsize=12, fontweight='bold')
ax2.set_ylabel('PGU (Performance Gain Uncertainty)', fontsize=12, fontweight='bold')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.grid(True, alpha=0.2, linestyle='--')
ax2.legend(loc='lower right', fontsize=9)

# 3. Heatmap Ratio (PGI/PGU)
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_title('Heatmap: PGI/PGU Ratio', 
              fontsize=16, fontweight='bold', color='#DE1A58', pad=15)

# Hitung ratio PGI/PGU
ratio_matrix = []
for i, method in enumerate(methods):
    ratios = []
    for j, std in enumerate(std_levels):
        pgi_val = data[f'STD_{std}']['PGI'][i]
        pgu_val = data[f'STD_{std}']['PGU'][i]
        ratio = pgi_val / pgu_val if pgu_val > 0 else 0
        ratios.append(ratio)
    ratio_matrix.append(ratios)

ratio_matrix = np.array(ratio_matrix)

# Plot heatmap
im = ax3.imshow(ratio_matrix, cmap='RdYlBu_r', aspect='auto', 
                vmin=0, vmax=3)

# Annotate heatmap cells
for i in range(len(methods)):
    for j in range(len(std_levels)):
        text = ax3.text(j, i, f'{ratio_matrix[i, j]:.2f}',
                       ha="center", va="center",
                       color="white" if ratio_matrix[i, j] > 1.5 else "black",
                       fontsize=10, fontweight='bold')

ax3.set_xticks(np.arange(len(std_levels)))
ax3.set_xticklabels([f'σ={std}' for std in std_levels], 
                    fontsize=11, fontweight='bold')
ax3.set_yticks(np.arange(len(methods)))
ax3.set_yticklabels(methods, fontsize=11, fontweight='bold')
ax3.set_xlabel('Noise Level (STD)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Method', fontsize=12, fontweight='bold')

# Add colorbar
cbar = plt.colorbar(im, ax=ax3, orientation='vertical', pad=0.02)
cbar.set_label('PGI/PGU Ratio', fontsize=11, fontweight='bold')

# 4. Grouped Bar Chart untuk semua STD (bawah, full width)
ax4 = fig.add_subplot(gs[1, :])
ax4.set_title('PGI & PGU Values by Method and Noise Level', 
              fontsize=16, fontweight='bold', color='#F4B342', pad=15)

x = np.arange(len(methods))
width = 0.15

# Plot grouped bars untuk setiap STD level
for j, std in enumerate(std_levels):
    offset = (j - len(std_levels)/2) * width + width/2
    
    pgi_values = data[f'STD_{std}']['PGI']
    pgu_values = data[f'STD_{std}']['PGU']
    
    # PGI bars (pattern fill)
    pgi_bars = ax4.bar(x + offset, pgi_values, width*0.8, 
                      color=method_colors, alpha=0.7,
                      edgecolor='white', linewidth=1,
                      label=f'PGI σ={std}')
    
    # PGU bars (hatched)
    pgu_bars = ax4.bar(x + offset + width*0.8, pgu_values, width*0.8,
                      color=method_colors, alpha=0.9, hatch='//',
                      edgecolor='white', linewidth=1,
                      label=f'PGU σ={std}')
    
    # Add value labels untuk bars yang signifikan
    for i, (pgi_val, pgu_val) in enumerate(zip(pgi_values, pgu_values)):
        if pgi_val > 0.0001:
            ax4.text(x[i] + offset, pgi_val, f'{pgi_val:.4f}', 
                    ha='center', va='bottom', fontsize=8, rotation=45,
                    fontweight='bold', color='#360185')
        
        if pgu_val > 0.0001:
            ax4.text(x[i] + offset + width*0.8, pgu_val, f'{pgu_val:.4f}', 
                    ha='center', va='bottom', fontsize=8, rotation=45,
                    fontweight='bold', color='#8F0177')

ax4.set_xticks(x + width * (len(std_levels)/2))
ax4.set_xticklabels(methods, fontsize=12, fontweight='bold')
ax4.set_ylabel('Value', fontsize=12, fontweight='bold')
ax4.set_yscale('log')
ax4.grid(True, axis='y', alpha=0.2, linestyle='--')
ax4.set_axisbelow(True)

# Custom legend untuk PGI vs PGU
pgi_patch = mpatches.Patch(facecolor='gray', alpha=0.7, label='PGI')
pgu_patch = mpatches.Patch(facecolor='gray', alpha=0.9, hatch='//', label='PGU')
ax4.legend(handles=[pgi_patch, pgu_patch], loc='upper right', fontsize=10)

# Add insight box
insight_text = """Key Insights:
• PGI generally decreases with lower noise (smaller STD)
• PGU shows similar decreasing trend with lower noise
• Methods react differently: 'grad' and 'sg' have highest PGI at high noise
• 'control' has highest PGU, indicating more uncertainty
• PGI/PGU ratio varies across methods and noise levels"""
fig.text(0.02, 0.02, insight_text, fontsize=10, 
         bbox=dict(boxstyle='round', facecolor='#F4B342', alpha=0.15, 
                  pad=10, edgecolor='#DE1A58', linewidth=1),
         verticalalignment='bottom')

plt.tight_layout(rect=[0, 0.05, 1, 0.96])
plt.show()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Data untuk DataFrame
pgi_data = {}
pgu_data = {}

for std in std_levels:
    pgi_data[f'σ={std}'] = data[f'STD_{std}']['PGI']
    pgu_data[f'σ={std}'] = data[f'STD_{std}']['PGU']

pgi_df = pd.DataFrame(pgi_data, index=methods)
pgu_df = pd.DataFrame(pgu_data, index=methods)

# Create figure dengan small multiples
fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor='white')
fig.suptitle('Comprehensive PGI & PGU Analysis\nPerformance Metrics Across Noise Levels', 
             fontsize=22, fontweight='bold', color='#360185', y=0.98)

# Palette
colors = ['#360185', '#8F0177', '#DE1A58', '#F4B342']
cmap = LinearSegmentedColormap.from_list('custom', colors, N=len(methods))
method_colors = cmap(np.linspace(0.1, 0.9, len(methods)))

# 1. Line Plot: Trend PGI untuk setiap method
ax1 = axes[0, 0]
for i, method in enumerate(methods):
    pgi_trend = pgi_df.loc[method].values
    ax1.plot(std_levels, pgi_trend, 'o-', color=method_colors[i], 
             linewidth=2.5, markersize=8, label=method)
ax1.set_title('PGI Trend by Method', fontsize=14, fontweight='bold', color='#360185')
ax1.set_xlabel('Noise Level (σ)', fontsize=11, fontweight='bold')
ax1.set_ylabel('PGI Value', fontsize=11, fontweight='bold')
ax1.set_yscale('log')
ax1.grid(True, alpha=0.2, linestyle='--')
ax1.legend(loc='best', fontsize=9)

# 2. Line Plot: Trend PGU untuk setiap method
ax2 = axes[0, 1]
for i, method in enumerate(methods):
    pgu_trend = pgu_df.loc[method].values
    ax2.plot(std_levels, pgu_trend, 's--', color=method_colors[i], 
             linewidth=2, markersize=7, label=method)
ax2.set_title('PGU Trend by Method', fontsize=14, fontweight='bold', color='#8F0177')
ax2.set_xlabel('Noise Level (σ)', fontsize=11, fontweight='bold')
ax2.set_ylabel('PGU Value', fontsize=11, fontweight='bold')
ax2.set_yscale('log')
ax2.grid(True, alpha=0.2, linestyle='--')

# 3. Bar Chart: PGI at σ=0.3 vs σ=0.01
ax3 = axes[0, 2]
x = np.arange(len(methods))
width = 0.35

pgi_high = pgi_df['σ=0.3'].values
pgi_low = pgi_df['σ=0.01'].values

bars1 = ax3.bar(x - width/2, pgi_high, width, color=method_colors, 
               alpha=0.8, label='σ=0.3 (High Noise)')
bars2 = ax3.bar(x + width/2, pgi_low, width, color=method_colors, 
               alpha=0.5, hatch='//', label='σ=0.01 (Low Noise)')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0.0001:
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.5f}', ha='center', va='bottom', 
                    fontsize=8, rotation=45, fontweight='bold')

ax3.set_title('PGI: High vs Low Noise Comparison', 
              fontsize=14, fontweight='bold', color='#DE1A58')
ax3.set_xlabel('Method', fontsize=11, fontweight='bold')
ax3.set_ylabel('PGI Value', fontsize=11, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(methods, rotation=45, fontsize=10, fontweight='bold')
ax3.set_yscale('log')
ax3.legend(loc='upper right', fontsize=9)
ax3.grid(True, axis='y', alpha=0.2, linestyle='--')

# 4. Stacked Area: Contribution of each method to total PGI
ax4 = axes[1, 0]
pgi_df_transposed = pgi_df.T  # Transpose untuk plotting area

# Normalize untuk stacked area (proportional contribution)
pgi_normalized = pgi_df_transposed.div(pgi_df_transposed.sum(axis=1), axis=0)

ax4.stackplot(std_levels, pgi_normalized.T.values, 
              colors=method_colors, alpha=0.8)
ax4.set_title('Relative PGI Contribution by Method', 
              fontsize=14, fontweight='bold', color='#F4B342')
ax4.set_xlabel('Noise Level (σ)', fontsize=11, fontweight='bold')
ax4.set_ylabel('Proportional Contribution', fontsize=11, fontweight='bold')
ax4.set_ylim(0, 1)
ax4.grid(True, alpha=0.2, linestyle='--')

# 5. Scatter Matrix: PGI vs PGU correlation
ax5 = axes[1, 1]
for i, method in enumerate(methods):
    # Plot semua titik untuk method ini
    for j, std in enumerate(std_levels):
        pgi_val = pgi_df.loc[method, f'σ={std}']
        pgu_val = pgu_df.loc[method, f'σ={std}']
        
        ax5.scatter(pgi_val, pgu_val, s=150*(j+1),  # Size berdasarkan STD index
                   color=method_colors[i], alpha=0.6,
                   edgecolor='white', linewidth=1.5)
        
        # Label titik untuk STD ekstrem
        if std in ['0.3', '0.01']:
            ax5.text(pgi_val, pgu_val, f'σ={std}', 
                    fontsize=8, ha='center', va='center',
                    fontweight='bold', color='white')

ax5.set_title('PGI vs PGU Correlation', fontsize=14, fontweight='bold', color='#360185')
ax5.set_xlabel('PGI Value', fontsize=11, fontweight='bold')
ax5.set_ylabel('PGU Value', fontsize=11, fontweight='bold')
ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.grid(True, alpha=0.2, linestyle='--')

# Add diagonal line
x_lim = ax5.get_xlim()
y_lim = ax5.get_ylim()
min_val = min(x_lim[0], y_lim[0])
max_val = max(x_lim[1], y_lim[1])
ax5.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3, linewidth=1)

# 6. Heatmap: PGI values semua method dan STD
ax6 = axes[1, 2]
# Convert to log scale untuk heatmap yang lebih baik
pgi_log = np.log10(pgi_df.values + 1e-10)  # Tambah kecil untuk menghindari -inf

im = ax6.imshow(pgi_log, cmap='YlOrRd', aspect='auto', vmin=-5, vmax=-2)

# Annotate cells
for i in range(len(methods)):
    for j in range(len(std_levels)):
        original_val = pgi_df.iloc[i, j]
        ax6.text(j, i, f'{original_val:.5f}', 
                ha="center", va="center",
                color="white" if pgi_log[i, j] > -3 else "black",
                fontsize=8, fontweight='bold')

ax6.set_xticks(np.arange(len(std_levels)))
ax6.set_xticklabels([f'σ={std}' for std in std_levels], 
                    fontsize=10, fontweight='bold')
ax6.set_yticks(np.arange(len(methods)))
ax6.set_yticklabels(methods, fontsize=10, fontweight='bold')
ax6.set_title('PGI Heatmap (log scale)', 
              fontsize=14, fontweight='bold', color='#8F0177')

# Add colorbar
cbar = plt.colorbar(im, ax=ax6, orientation='vertical', pad=0.02)
cbar.set_label('log10(PGI)', fontsize=10, fontweight='bold')

# Add overall insight
insight_text = """Interpretation:
• Higher PGI = Better performance gain
• Higher PGU = Higher uncertainty
• Ideal: High PGI, Low PGU
• Noise reduction improves both metrics"""
fig.text(0.02, 0.02, insight_text, fontsize=10, 
         bbox=dict(boxstyle='round', facecolor='#F4B342', alpha=0.15, 
                  pad=10, edgecolor='#DE1A58'),
         verticalalignment='bottom')

plt.tight_layout(rect=[0, 0.05, 1, 0.96])
plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio
from mpl_toolkits.mplot3d import Axes3D

# =========================
# SET PALETTE WARNA
# =========================
CUSTOM_COLORS = ['#360185', '#8F0177', '#DE1A58', '#F4B342']
CUSTOM_CMAP = LinearSegmentedColormap.from_list('custom_cmap', CUSTOM_COLORS)

# Set style untuk matplotlib
plt.style.use('default')
sns.set_palette(CUSTOM_COLORS)
sns.set_style("whitegrid")

# Set style untuk plotly
pio.templates["custom_q1"] = go.layout.Template(
    layout=go.Layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Segoe UI, Arial, sans-serif", size=14, color="#1a1a1a"),
        title=dict(font=dict(size=20, color="#1a1a1a", family="Segoe UI")),
        xaxis=dict(
            showgrid=True, 
            gridcolor='rgba(0,0,0,0.08)', 
            linecolor='black',
            tickfont=dict(size=12),
            title_font=dict(size=14)
        ),
        yaxis=dict(
            showgrid=True, 
            gridcolor='rgba(0,0,0,0.08)', 
            linecolor='black',
            tickfont=dict(size=12),
            title_font=dict(size=14)
        ),
        colorway=CUSTOM_COLORS,
        margin=dict(l=80, r=80, t=100, b=80),
        hoverlabel=dict(
            font_size=12,
            font_family="Segoe UI"
        )
    )
)
pio.templates.default = "plotly_white+custom_q1"

# =========================
# DATA
# =========================
data = {
    'feature': ['humidity', 'rainfall', 'k', 'p', 'n', 'temperature', 'ph'],
    'mean_abs_shap': [0.03744529514995968, 0.03456079625558015, 0.03163754239361751, 
                      0.027327758636906327, 0.02605246531179669, 0.01152441160313901, 0.004265867827189674],
    'perm_importance_acc_drop': [0.40581818181818186, 0.3754545454545455, 0.26927272727272733,
                                 0.2881818181818182, 0.2947272727272727, 0.11218181818181819, 0.02036363636363636],
    'perm_importance_std': [0.015594023012648402, 0.019987599461451188, 0.010892411491454647,
                            0.012149210088936808, 0.014280542156988324, 0.009449299243771837, 0.005852173432520394]
}

df = pd.DataFrame(data)
df['rank'] = range(1, len(df) + 1)

# Normalize untuk beberapa visualisasi
df['shap_normalized'] = df['mean_abs_shap'] / df['mean_abs_shap'].max()
df['perm_normalized'] = df['perm_importance_acc_drop'] / df['perm_importance_acc_drop'].max()

# =========================
# 1. PARALLEL COORDINATES 3D
# =========================
fig = plt.figure(figsize=(16, 10))

# 1A. Parallel Coordinates 3D
ax1 = fig.add_subplot(231, projection='3d')

# Create grid untuk surface plot
features = df['feature'].values
x_pos = np.arange(len(features))
y_pos_shap = df['shap_normalized'].values
y_pos_perm = df['perm_normalized'].values

# Plot lines connecting points
for i in range(len(features)):
    ax1.plot([x_pos[i], x_pos[i]], [y_pos_shap[i], y_pos_perm[i]], [0, 1],
             color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)], alpha=0.7, linewidth=2)
    
# Scatter points
scatter1 = ax1.scatter(x_pos, y_pos_shap, np.zeros_like(x_pos), 
                       s=150, c=df['shap_normalized'], cmap=CUSTOM_CMAP,
                       edgecolors='white', linewidth=2, depthshade=True, label='SHAP')
scatter2 = ax1.scatter(x_pos, y_pos_perm, np.ones_like(x_pos),
                       s=150, c=df['perm_normalized'], cmap=CUSTOM_CMAP,
                       edgecolors='white', linewidth=2, depthshade=True, marker='s', label='Permutation')

ax1.set_xticks(x_pos)
ax1.set_xticklabels(features, rotation=45, ha='right')
ax1.set_xlabel('Features', fontsize=12, fontweight='bold', labelpad=10)
ax1.set_ylabel('Normalized Importance', fontsize=12, fontweight='bold', labelpad=10)
ax1.set_zlabel('Method', fontsize=12, fontweight='bold', labelpad=10)
ax1.set_zticks([0, 1])
ax1.set_zticklabels(['SHAP', 'Permutation'])
ax1.set_title('3D Parallel Coordinates', fontsize=14, fontweight='bold', pad=20)
ax1.legend(loc='upper left', fontsize=10)
ax1.view_init(elev=25, azim=-45)

# 1B. Radar Chart Comparison
ax2 = fig.add_subplot(232, projection='polar')

angles = np.linspace(0, 2*np.pi, len(features), endpoint=False)
angles = np.concatenate((angles, [angles[0]]))

shap_values = np.concatenate((df['shap_normalized'].values, [df['shap_normalized'].values[0]]))
perm_values = np.concatenate((df['perm_normalized'].values, [df['perm_normalized'].values[0]]))

ax2.plot(angles, shap_values, 'o-', linewidth=3, markersize=8, 
         color=CUSTOM_COLORS[0], label='SHAP')
ax2.fill(angles, shap_values, alpha=0.2, color=CUSTOM_COLORS[0])

ax2.plot(angles, perm_values, 's-', linewidth=3, markersize=8,
         color=CUSTOM_COLORS[1], label='Permutation')
ax2.fill(angles, perm_values, alpha=0.2, color=CUSTOM_COLORS[1])

ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(features, fontsize=10, fontweight='bold')
ax2.set_ylim(0, 1.1)
ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax2.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right', fontsize=10)
ax2.set_title('Radar Chart Comparison', fontsize=14, fontweight='bold', pad=20)

# 1C. Bubble Chart 3D
ax3 = fig.add_subplot(233, projection='3d')

# Bubble size berdasarkan average importance
bubble_size = (df['shap_normalized'] + df['perm_normalized']) / 2 * 1000

scatter3d = ax3.scatter(df['shap_normalized'], df['perm_normalized'], df['rank'],
                        s=bubble_size, c=df['rank'], cmap=CUSTOM_CMAP,
                        alpha=0.8, edgecolors='white', linewidth=1.5,
                        depthshade=True)

# Tambah label untuk setiap point
for i, row in df.iterrows():
    ax3.text(row['shap_normalized'], row['perm_normalized'], row['rank'] + 0.1,
             row['feature'], fontsize=9, fontweight='bold', ha='center')

ax3.set_xlabel('SHAP (Normalized)', fontsize=11, fontweight='bold', labelpad=10)
ax3.set_ylabel('Permutation (Normalized)', fontsize=11, fontweight='bold', labelpad=10)
ax3.set_zlabel('Feature Rank', fontsize=11, fontweight='bold', labelpad=10)
ax3.set_title('3D Bubble Chart', fontsize=14, fontweight='bold', pad=20)
ax3.view_init(elev=20, azim=-30)

# 1D. Waterfall Plot
ax4 = fig.add_subplot(234)

# Hitung differences
df_sorted = df.sort_values('shap_normalized', ascending=True)
differences = df_sorted['shap_normalized'] - df_sorted['perm_normalized']

# Plot bars
bars = ax4.barh(range(len(df_sorted)), differences, 
                color=np.where(differences > 0, CUSTOM_COLORS[0], CUSTOM_COLORS[1]),
                alpha=0.7, edgecolor='white', linewidth=1.5)

# Add value labels
for i, (bar, diff) in enumerate(zip(bars, differences)):
    color = 'white' if abs(diff) > 0.15 else 'black'
    ax4.text(diff + (0.02 if diff > 0 else -0.02), i,
             f'{diff:.2f}', ha='left' if diff > 0 else 'right',
             va='center', fontsize=9, fontweight='bold', color=color)

ax4.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
ax4.set_yticks(range(len(df_sorted)))
ax4.set_yticklabels(df_sorted['feature'])
ax4.set_xlabel('Difference (SHAP - Permutation)', fontsize=11, fontweight='bold')
ax4.set_title('Waterfall: SHAP vs Permutation', fontsize=14, fontweight='bold')
ax4.grid(True, axis='x', alpha=0.3)

# 1E. Area Chart
ax5 = fig.add_subplot(235)

x = range(len(df))
ax5.fill_between(x, df['shap_normalized'], alpha=0.4, color=CUSTOM_COLORS[0], label='SHAP')
ax5.fill_between(x, df['perm_normalized'], alpha=0.4, color=CUSTOM_COLORS[1], label='Permutation')
ax5.plot(x, df['shap_normalized'], 'o-', color=CUSTOM_COLORS[0], linewidth=2, markersize=8)
ax5.plot(x, df['perm_normalized'], 's-', color=CUSTOM_COLORS[1], linewidth=2, markersize=8)

# Add error bars untuk permutation
ax5.errorbar(x, df['perm_normalized'], 
             yerr=df['perm_importance_std']/df['perm_importance_acc_drop'].max(),
             fmt='none', color=CUSTOM_COLORS[1], capsize=4, alpha=0.7)

ax5.set_xticks(x)
ax5.set_xticklabels(df['feature'], rotation=45, ha='right', fontweight='bold')
ax5.set_ylabel('Normalized Importance', fontsize=11, fontweight='bold')
ax5.set_title('Area Chart Comparison', fontsize=14, fontweight='bold')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)

# 1F. Hexbin/Heatmap
ax6 = fig.add_subplot(236)

# Create grid untuk heatmap
x_grid, y_grid = np.meshgrid(np.arange(len(df)), np.linspace(0, 1, 20))
z_grid = np.zeros_like(x_grid, dtype=float)

for i in range(len(df)):
    distance = np.sqrt((x_grid - i)**2 + (y_grid - df['shap_normalized'].iloc[i])**2)
    z_grid += np.exp(-distance**2 / 0.1) * df['shap_normalized'].iloc[i]
    
    distance = np.sqrt((x_grid - i)**2 + (y_grid - df['perm_normalized'].iloc[i])**2)
    z_grid += np.exp(-distance**2 / 0.1) * df['perm_normalized'].iloc[i]

im = ax6.imshow(z_grid, aspect='auto', cmap=CUSTOM_CMAP, 
                extent=[-0.5, len(df)-0.5, 0, 1], origin='lower')

# Overlay scatter points
scatter_shap = ax6.scatter(range(len(df)), df['shap_normalized'], 
                          s=200, c=CUSTOM_COLORS[0], edgecolors='white', 
                          linewidth=2, zorder=5, label='SHAP')
scatter_perm = ax6.scatter(range(len(df)), df['perm_normalized'], 
                          s=200, c=CUSTOM_COLORS[1], edgecolors='white', 
                          linewidth=2, marker='s', zorder=5, label='Permutation')

# Connect points with lines
for i in range(len(df)):
    ax6.plot([i, i], [df['shap_normalized'].iloc[i], df['perm_normalized'].iloc[i]],
             color='white', linewidth=1.5, alpha=0.7, zorder=4)

ax6.set_xticks(range(len(df)))
ax6.set_xticklabels(df['feature'], rotation=45, ha='right', fontweight='bold')
ax6.set_ylabel('Normalized Importance', fontsize=11, fontweight='bold')
ax6.set_title('Heatmap with Connections', fontsize=14, fontweight='bold')
ax6.legend(fontsize=10, loc='upper right')
plt.colorbar(im, ax=ax6, label='Importance Density')

plt.suptitle('Feature Importance Analysis: SHAP vs Permutation Importance', 
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('q1_modern_comparison_grid.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

# =========================
# 2. INTERACTIVE PLOTLY VISUALIZATIONS
# =========================

# 2A. 3D Scatter Plot dengan Error Bars (Interactive)
fig1 = go.Figure()

# Add SHAP points
fig1.add_trace(go.Scatter3d(
    x=df['feature'],
    y=df['mean_abs_shap'],
    z=np.zeros(len(df)),
    mode='markers+text',
    marker=dict(
        size=df['mean_abs_shap'] * 2000,
        color=df['mean_abs_shap'],
        colorscale=CUSTOM_COLORS,
        showscale=True,
        colorbar=dict(title="SHAP Value", x=1.02),
        line=dict(color='white', width=2)
    ),
    text=[f"SHAP: {v:.4f}" for v in df['mean_abs_shap']],
    textposition="top center",
    name='SHAP Importance',
    hoverinfo='text+x+y',
    hovertemplate="<b>%{x}</b><br>SHAP: %{y:.4f}<extra></extra>"
))

# Add Permutation points
fig1.add_trace(go.Scatter3d(
    x=df['feature'],
    y=df['perm_importance_acc_drop'],
    z=np.ones(len(df)),
    mode='markers+text',
    marker=dict(
        size=df['perm_importance_acc_drop'] * 200,
        color=df['perm_importance_acc_drop'],
        colorscale=CUSTOM_COLORS,
        showscale=True,
        colorbar=dict(title="Permutation Drop", x=1.15),
        line=dict(color='white', width=2),
        symbol='diamond'
    ),
    text=[f"Perm: {v:.4f}" for v in df['perm_importance_acc_drop']],
    textposition="top center",
    name='Permutation Importance',
    hoverinfo='text+x+y',
    hovertemplate="<b>%{x}</b><br>Permutation: %{y:.4f} ± %{customdata[0]:.4f}<extra></extra>",
    customdata=np.column_stack([df['perm_importance_std']])
))

# Add connecting lines
for i in range(len(df)):
    fig1.add_trace(go.Scatter3d(
        x=[df['feature'].iloc[i], df['feature'].iloc[i]],
        y=[df['mean_abs_shap'].iloc[i], df['perm_importance_acc_drop'].iloc[i]],
        z=[0, 1],
        mode='lines',
        line=dict(color='gray', width=1, dash='dot'),
        showlegend=False,
        hoverinfo='skip'
    ))

fig1.update_layout(
    title='3D Interactive Feature Importance Comparison',
    scene=dict(
        xaxis=dict(title='Features', tickangle=45),
        yaxis=dict(title='Importance Value'),
        zaxis=dict(title='Method', ticktext=['SHAP', 'Permutation'], tickvals=[0, 1]),
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.5)
        )
    ),
    width=1000,
    height=700,
    showlegend=True,
    legend=dict(x=0.02, y=0.98)
)

fig1.write_html("3d_interactive_comparison.html")
fig1.write_image("3d_interactive_comparison.png", width=1200, height=800, scale=2)
fig1.show()

# 2B. Parallel Coordinates dengan Plotly
fig2 = go.Figure(data=
    go.Parcoords(
        line=dict(
            color=df['mean_abs_shap'],
            colorscale=CUSTOM_COLORS,
            showscale=True,
            cmin=df['mean_abs_shap'].min(),
            cmax=df['mean_abs_shap'].max(),
            colorbar=dict(title="SHAP Value")
        ),
        dimensions=list([
            dict(
                range=[df['mean_abs_shap'].min(), df['mean_abs_shap'].max()],
                label='SHAP Importance',
                values=df['mean_abs_shap']
            ),
            dict(
                range=[df['perm_importance_acc_drop'].min(), df['perm_importance_acc_drop'].max()],
                label='Permutation Drop',
                values=df['perm_importance_acc_drop']
            ),
            dict(
                range=[df['perm_importance_std'].min(), df['perm_importance_std'].max()],
                label='Permutation Std',
                values=df['perm_importance_std']
            ),
            dict(
                tickvals=list(range(len(df))),
                ticktext=df['feature'].tolist(),
                label='Features',
                values=list(range(len(df)))
            )
        ])
    )
)

fig2.update_layout(
    title='Parallel Coordinates: Multi-dimensional Feature Analysis',
    width=1000,
    height=600
)

fig2.write_html("parallel_coordinates_interactive.html")
fig2.write_image("parallel_coordinates_interactive.png", width=1000, height=600, scale=2)
fig2.show()

# 2C. Sankey Diagram
fig3 = go.Figure(data=[go.Sankey(
    node=dict(
        pad=15,
        thickness=20,
        line=dict(color="black", width=0.5),
        label=list(df['feature']) + ['SHAP Method', 'Permutation Method'],
        color=[CUSTOM_COLORS[i % len(CUSTOM_COLORS)] for i in range(len(df))] + 
               [CUSTOM_COLORS[0], CUSTOM_COLORS[1]]
    ),
    link=dict(
        source=list(range(len(df))) + list(range(len(df))),
        target=[len(df)] * len(df) + [len(df) + 1] * len(df),
        value=list(df['mean_abs_shap']) + list(df['perm_importance_acc_drop']),
        color=[CUSTOM_COLORS[i % len(CUSTOM_COLORS)] for i in range(len(df))] + 
               [CUSTOM_COLORS[i % len(CUSTOM_COLORS)] for i in range(len(df))]
    )
)])

fig3.update_layout(
    title_text="Sankey Diagram: Feature Contribution to Methods",
    font_size=12,
    width=1000,
    height=600
)

fig3.write_html("sankey_diagram.html")
fig3.write_image("sankey_diagram.png", width=1000, height=600, scale=2)
fig3.show()

# 2D. Violin + Box Plot Combination
fig4 = make_subplots(
    rows=1, cols=2,
    subplot_titles=('SHAP Importance Distribution', 'Permutation Importance Distribution'),
    specs=[[{'type': 'violin'}, {'type': 'box'}]]
)

# Violin plot for SHAP
fig4.add_trace(go.Violin(
    y=df['mean_abs_shap'],
    x=[1] * len(df),
    name='SHAP',
    box_visible=True,
    meanline_visible=True,
    fillcolor=CUSTOM_COLORS[0],
    line_color='white',
    opacity=0.7,
    points='all',
    pointpos=0,
    jitter=0.1,
    marker=dict(size=8, color='white', line=dict(width=1, color=CUSTOM_COLORS[0]))
), row=1, col=1)

# Box plot for Permutation with error bars
fig4.add_trace(go.Box(
    y=df['perm_importance_acc_drop'],
    x=[1] * len(df),
    name='Permutation',
    boxmean='sd',
    fillcolor=CUSTOM_COLORS[1],
    line_color='white',
    marker=dict(size=8, color='white', line=dict(width=1, color=CUSTOM_COLORS[1])),
    error_y=dict(
        type='data',
        array=df['perm_importance_std'],
        visible=True
    )
), row=1, col=2)

# Add individual points
for i, row in df.iterrows():
    fig4.add_trace(go.Scatter(
        x=[1.1],
        y=[row['mean_abs_shap']],
        mode='markers',
        marker=dict(size=10, color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)]),
        name=row['feature'],
        text=f"{row['feature']}: {row['mean_abs_shap']:.4f}",
        hoverinfo='text',
        showlegend=True if i == 0 else False
    ), row=1, col=1)
    
    fig4.add_trace(go.Scatter(
        x=[1.1],
        y=[row['perm_importance_acc_drop']],
        mode='markers',
        marker=dict(size=10, color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)], symbol='diamond'),
        name=row['feature'],
        text=f"{row['feature']}: {row['perm_importance_acc_drop']:.4f} ± {row['perm_importance_std']:.4f}",
        hoverinfo='text',
        showlegend=False
    ), row=1, col=2)

fig4.update_layout(
    title='Distribution Analysis: SHAP vs Permutation',
    showlegend=True,
    width=1000,
    height=500,
    violinmode='group',
    boxmode='group'
)

fig4.update_xaxes(showticklabels=False)
fig4.write_html("distribution_analysis.html")
fig4.write_image("distribution_analysis.png", width=1000, height=500, scale=2)
fig4.show()

# =========================
# 3. ADVANCED MATPLOTLIB VISUALIZATIONS
# =========================

# 3A. Streamgraph/Area Stack
fig5, axes5 = plt.subplots(2, 2, figsize=(16, 12))

# Streamgraph
ax5a = axes5[0, 0]
x = np.arange(len(df))
ax5a.stackplot(x, df['shap_normalized'], df['perm_normalized'],
               colors=[CUSTOM_COLORS[0], CUSTOM_COLORS[1]],
               alpha=0.6, labels=['SHAP', 'Permutation'])
ax5a.plot(x, df['shap_normalized'], 'o-', color=CUSTOM_COLORS[0], linewidth=2, markersize=8)
ax5a.plot(x, df['perm_normalized'], 's-', color=CUSTOM_COLORS[1], linewidth=2, markersize=8)
ax5a.set_xticks(x)
ax5a.set_xticklabels(df['feature'], rotation=45, ha='right', fontweight='bold')
ax5a.set_ylabel('Normalized Importance', fontsize=12, fontweight='bold')
ax5a.set_title('Streamgraph Comparison', fontsize=14, fontweight='bold')
ax5a.legend(fontsize=10)
ax5a.grid(True, alpha=0.3)

# Violin + Swarm Plot
ax5b = axes5[0, 1]
positions = [1, 2]
shap_data = df['mean_abs_shap'].values
perm_data = df['perm_importance_acc_drop'].values

parts1 = ax5b.violinplot([shap_data], positions=[1], showmeans=True, showmedians=True)
parts2 = ax5b.violinplot([perm_data], positions=[2], showmeans=True, showmedians=True)

for pc in parts1['bodies']:
    pc.set_facecolor(CUSTOM_COLORS[0])
    pc.set_alpha(0.6)
for pc in parts2['bodies']:
    pc.set_facecolor(CUSTOM_COLORS[1])
    pc.set_alpha(0.6)

# Add individual points
for i, (shap_val, perm_val) in enumerate(zip(shap_data, perm_data)):
    ax5b.scatter(1 + np.random.normal(0, 0.03), shap_val,
                color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)], s=80, alpha=0.7, edgecolors='white')
    ax5b.scatter(2 + np.random.normal(0, 0.03), perm_val,
                color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)], s=80, alpha=0.7, 
                edgecolors='white', marker='s')

ax5b.set_xticks([1, 2])
ax5b.set_xticklabels(['SHAP', 'Permutation'], fontsize=12, fontweight='bold')
ax5b.set_ylabel('Importance Value', fontsize=12, fontweight='bold')
ax5b.set_title('Violin + Swarm Plot', fontsize=14, fontweight='bold')
ax5b.grid(True, alpha=0.3)

# 3D Surface Plot
ax5c = axes5[1, 0]
X = np.arange(len(df))
Y = np.linspace(0, 1, 50)
X, Y = np.meshgrid(X, Y)

# Create surface data
Z = np.zeros_like(X)
for i in range(len(df)):
    # Gaussian kernel untuk SHAP
    Z += df['shap_normalized'].iloc[i] * np.exp(-((X - i)**2 + (Y - df['shap_normalized'].iloc[i])**2) / 0.2)
    # Gaussian kernel untuk Permutation
    Z += df['perm_normalized'].iloc[i] * np.exp(-((X - i)**2 + (Y - df['perm_normalized'].iloc[i])**2) / 0.2)

surf = ax5c.plot_surface(X, Y, Z, cmap=CUSTOM_CMAP, alpha=0.8,
                         linewidth=0, antialiased=True, rstride=1, cstride=1)

# Scatter overlay
ax5c.scatter(np.arange(len(df)), df['shap_normalized'], np.max(Z, axis=0),
            s=100, color=CUSTOM_COLORS[0], edgecolors='white', label='SHAP')
ax5c.scatter(np.arange(len(df)), df['perm_normalized'], np.max(Z, axis=0),
            s=100, color=CUSTOM_COLORS[1], edgecolors='white', marker='s', label='Permutation')

ax5c.set_xlabel('Features', fontsize=11, fontweight='bold')
ax5c.set_ylabel('Normalized Importance', fontsize=11, fontweight='bold')
ax5c.set_zlabel('Density', fontsize=11, fontweight='bold')
ax5c.set_title('3D Surface Density Plot', fontsize=14, fontweight='bold')
ax5c.view_init(elev=30, azim=-60)

# Circular Bar Plot
ax5d = axes5[1, 1]
ax5d = plt.subplot(224, polar=True)

angles = np.linspace(0, 2*np.pi, len(df), endpoint=False)
angles = np.concatenate((angles, [angles[0]]))
bars = np.concatenate((df['shap_normalized'].values, [df['shap_normalized'].values[0]]))

ax5d.bar(angles, bars, width=2*np.pi/len(df), alpha=0.7,
        color=[CUSTOM_COLORS[i % len(CUSTOM_COLORS)] for i in range(len(df))],
        edgecolor='white', linewidth=2)

# Add labels
for angle, bar, feature in zip(angles[:-1], bars[:-1], df['feature']):
    rotation = np.degrees(angle)
    ha = 'left' if angle < np.pi/2 or angle > 3*np.pi/2 else 'right'
    ax5d.text(angle, bar + 0.05, feature, ha=ha, va='center',
             fontsize=9, fontweight='bold', rotation=rotation)

ax5d.set_xticks(angles[:-1])
ax5d.set_xticklabels([])
ax5d.set_ylim(0, 1.2)
ax5d.set_title('Circular Bar Chart (SHAP)', fontsize=14, fontweight='bold', pad=20)

plt.suptitle('Advanced Feature Importance Visualizations', 
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('advanced_visualizations.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("✅ All visualizations have been generated:")
print("1. q1_modern_comparison_grid.png - 6-panel matplotlib visualization")
print("2. 3d_interactive_comparison.html/.png - Interactive 3D plot")
print("3. parallel_coordinates_interactive.html/.png - Parallel coordinates plot")
print("4. sankey_diagram.html/.png - Sankey diagram")
print("5. distribution_analysis.html/.png - Violin + Box plot")
print("6. advanced_visualizations.png - Advanced matplotlib visualizations")
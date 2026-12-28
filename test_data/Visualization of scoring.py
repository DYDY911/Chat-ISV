import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# ================= 0. Global font and style configuration =================
plt.style.use('default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']  # Use Arial throughout
plt.rcParams['axes.unicode_minus'] = False 

# ================= 1. Data loading and calculation =================
HERE = Path(__file__).resolve().parent
excel_path = Path(os.environ.get("SCORING_INPUT", str(HERE / "score_by_expert.xlsx")))
print(f"Reading data: {excel_path} ...")
df = pd.read_excel(excel_path)
experts = ['Expert A', 'Expert B', 'Expert C', 'Expert D']
df_scores = df[experts].apply(pd.to_numeric, errors='coerce').dropna()

results = []
for exp in experts:
    scores = df_scores[exp]
    tp = (scores == 2).sum()
    fn = (scores == 1).sum()
    fp = (scores == 0).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    results.append({'Expert': exp, 'Precision': precision, 'Recall': recall, 'F1-Score': f1, 'TP': tp, 'FN': fn, 'FP': fp})

# Calculate the overall result
all_scores = df_scores.values.flatten()
tp_all = (all_scores == 2).sum()
fn_all = (all_scores == 1).sum()
fp_all = (all_scores == 0).sum()
prec_all = tp_all / (tp_all + fp_all)
rec_all = tp_all / (tp_all + fn_all)
f1_all = 2 * prec_all * rec_all / (prec_all + rec_all)
results.append({'Expert': 'Overall', 'Precision': prec_all, 'Recall': rec_all, 'F1-Score': f1_all, 'TP': tp_all, 'FN': fn_all, 'FP': fp_all})

res_df = pd.DataFrame(results)

# ================= 2. Prepare plotting data =================
# (a) Performance metrics
metrics_df = res_df.set_index('Expert')[['Precision', 'Recall', 'F1-Score']]

# (b) TP/FN/FP counts (excluding Overall)
conf_df = res_df.set_index('Expert')[['TP', 'FN', 'FP']].iloc[:-1] 

# (c) Complete scoring matrix
raw_scores_t = df_scores.T

# ================= 3. Draw the combined figure (GridSpec layout) =================
print("Drawing the combined panels (a), (b), and (c)...")

fig = plt.figure(figsize=(16, 11))

# Use a two-row, 100-column grid
gs = fig.add_gridspec(2, 100, height_ratios=[1.2, 1])

# --------------------------------------------------------
# --- Panel (a): performance-metric heatmap (upper left) ---
# --------------------------------------------------------

ax1 = fig.add_subplot(gs[0, :50])
sns.heatmap(metrics_df, annot=True, cmap="RdBu", fmt=".3f", vmin=0.5, vmax=1.0, 
            annot_kws={"size": 13, "weight": "bold", "family": "Arial"}, 
            cbar_kws={'label': 'Score (0 to 1)'}, ax=ax1)

ax1.set_title("(a)", loc='left', fontsize=20, fontweight='bold', pad=15, fontfamily='Arial')
ax1.set_ylabel("Expert", fontsize=14, fontweight='bold', fontfamily='Arial')
ax1.tick_params(axis='y', rotation=0, labelsize=12)
ax1.tick_params(axis='x', labelsize=12)

# --------------------------------------------------------
# --- Panel (b): TP/FN/FP count heatmap (upper right) ---
# --------------------------------------------------------

ax2 = fig.add_subplot(gs[0, 55:])
sns.heatmap(conf_df, annot=True, cmap="Blues", fmt="g", 
            annot_kws={"size": 14, "weight": "bold", "family": "Arial"}, ax=ax2)

ax2.set_title("(b)", loc='left', fontsize=20, fontweight='bold', pad=15, fontfamily='Arial')
ax2.set_ylabel("", fontsize=14) 
ax2.tick_params(axis='y', rotation=0, labelsize=12)
ax2.tick_params(axis='x', labelsize=12)

# --------------------------------------------------------
# --- Panel (c): complete expert scoring matrix (bottom) ---
# --------------------------------------------------------
# Shift panel (c) to start at column 4.
ax3 = fig.add_subplot(gs[1, 4:100]) 

# Use a discrete academic palette: red (FP), light blue (FN), dark blue (TP)
cmap_custom = sns.color_palette(["#B2182B", "#D1E5F0", "#2166AC"]) 

# Keep the color bar close to the main panel.
sns.heatmap(raw_scores_t, cmap=cmap_custom, vmin=-0.5, vmax=2.5, 
            linewidths=0.8, linecolor='white', ax=ax3,
            cbar_kws={"pad": 0.015})

# Set clear legend labels.
cbar = ax3.collections[0].colorbar
cbar.set_ticks([0, 1, 2])
cbar.set_ticklabels(['0 (FP)', '1 (FN)', '2 (TP)'], fontsize=12, fontfamily='Arial')

ax3.set_title("(c)", loc='left', fontsize=20, fontweight='bold', pad=15, fontfamily='Arial')
ax3.set_xlabel("Question ID", fontsize=14, fontweight='bold', fontfamily='Arial')
ax3.set_ylabel("Expert", fontsize=14, fontweight='bold', fontfamily='Arial')
ax3.tick_params(axis='y', rotation=0, labelsize=12)
ax3.tick_params(axis='x', labelsize=8) 

# Use GridSpec spacing without forcing a compact layout.
plt.subplots_adjust(wspace=0.3, hspace=0.3)

# ================= 4. Save the figure =================
save_dir = Path(os.environ.get("SCORING_OUTPUT_DIR", str(HERE)))
save_dir.mkdir(parents=True, exist_ok=True)
save_path = save_dir / "Figure_Expert_Evaluation.png"

# bbox_inches='tight' keeps edge labels from being clipped.
plt.savefig(save_path, dpi=400, bbox_inches='tight')
print(f"Combined evaluation figure saved to:\n{save_path}")

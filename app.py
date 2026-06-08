import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os, pickle, datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Hierarchical Clustering", page_icon="🌿",
                   layout="wide", initial_sidebar_state="expanded")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] { font-family:'Syne',sans-serif; background:#080b12; color:#dde1f0; }
.main .block-container { background:#080b12; padding:2rem 3rem; max-width:1400px; }
[data-testid="stSidebar"] { background:#0c0f1a !important; border-right:1px solid #1a2040; }
[data-testid="stSidebar"] .block-container { padding:1.4rem 1rem; }

.hero {
    background:linear-gradient(135deg,#0a0d1e 0%,#0f1428 60%,#080b18 100%);
    border:1px solid #1a2550; border-radius:14px;
    padding:2rem 2.5rem; margin-bottom:1.8rem; position:relative; overflow:hidden;
}
.hero::after {
    content:''; position:absolute; bottom:-80px; left:-40px;
    width:300px; height:300px;
    background:radial-gradient(circle,rgba(20,184,166,.09) 0%,transparent 70%);
    border-radius:50%;
}
.hero h1 {
    font-size:2.3rem; font-weight:800;
    background:linear-gradient(90deg,#2dd4bf 0%,#38bdf8 45%,#818cf8 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    margin:0 0 .3rem 0; font-family:'JetBrains Mono',monospace; letter-spacing:-1px;
}
.hero p { color:#4a5580; font-size:.9rem; margin:0; }

.ct {
    font-size:.68rem; font-weight:700; letter-spacing:.14em;
    text-transform:uppercase; color:#2dd4bf; margin-bottom:.5rem;
    font-family:'JetBrains Mono',monospace;
}

.metric-row { display:flex; gap:.9rem; flex-wrap:wrap; margin-bottom:1.4rem; }
.metric-box {
    flex:1; min-width:120px; background:#0c0f1a; border:1px solid #1a2040;
    border-radius:10px; padding:1rem 1.2rem; text-align:center;
}
.metric-box .val {
    font-size:1.8rem; font-weight:700; font-family:'JetBrains Mono',monospace;
    background:linear-gradient(90deg,#2dd4bf,#38bdf8);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.metric-box .lbl { font-size:.68rem; color:#3a4560; text-transform:uppercase; letter-spacing:.09em; margin-top:.2rem; }

.train-wrap {
    background:#0c0f1a; border:1px solid #1a3040; border-radius:10px;
    padding:1.1rem 1.6rem; margin:1.1rem 0; display:flex;
    align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;
}
.train-info { color:#4a5580; font-size:.84rem; }
.train-info strong { color:#8892b0; }

.pred-badge {
    display:inline-block; padding:.35rem 1.1rem; border-radius:6px;
    font-family:'JetBrains Mono',monospace; font-size:1rem; font-weight:600;
    background:linear-gradient(135deg,#0d9488,#0ea5e9); color:#fff; margin-top:.5rem;
}
.pred-card {
    background:#0c0f1a; border:1px solid #1a3040; border-radius:10px;
    padding:1.4rem 1.8rem; margin-top:1rem;
}

.stButton > button {
    background:linear-gradient(135deg,#0d9488,#0369a1) !important;
    color:#fff !important; border:none !important; border-radius:8px !important;
    font-family:'JetBrains Mono',monospace !important; font-size:.82rem !important;
    font-weight:600 !important; letter-spacing:.05em !important;
    padding:.55rem 1.5rem !important; transition:opacity .2s !important;
}
.stButton > button:hover { opacity:.82 !important; }

[data-testid="stSlider"] > div > div > div { background:#0d9488 !important; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color:#0c0f1a !important; border-color:#1a2040 !important; color:#dde1f0 !important;
}
[data-testid="stFileUploader"] section {
    background:#0c0f1a !important; border:1px dashed #1a3040 !important; border-radius:10px !important;
}
[data-testid="stDataFrame"] { border:1px solid #1a2040; border-radius:8px; }
hr { border-color:#1a2040 !important; }
section[data-testid="stImage"] img { border-radius:10px; }

.saved-banner {
    background:#071a18; border:1px solid #134e4a; border-radius:10px;
    padding:1rem 1.5rem; margin-top:1.5rem;
    font-family:'JetBrains Mono',monospace; font-size:.82rem; color:#2dd4bf;
}
.saved-banner span { color:#3a4560; }

/* hide plotly modebar bg */
.js-plotly-plot .plotly .modebar { background:transparent !important; }
</style>
""", unsafe_allow_html=True)

# ── Dirs ──────────────────────────────────────────────────────────────────────
RAW_DIR, CLUSTERED_DIR, MODEL_DIR = "data/raw", "data/clustered", "models"
for d in [RAW_DIR, CLUSTERED_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key in ["hc_labels","hc_Z","hc_X","hc_feature_cols","hc_df_result",
            "hc_k","hc_scale","hc_model_path","hc_out_csv","hc_sil",
            "hc_pred_result","hc_pred_vals","hc_linkage","hc_metric"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Helpers ───────────────────────────────────────────────────────────────────
PALETTE = ["#2dd4bf","#38bdf8","#818cf8","#f472b6","#34d399",
           "#fb923c","#facc15","#a78bfa","#4ade80","#f87171"]

def mpl_dark(figsize=(8,5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#080b12")
    ax.set_facecolor("#0c0f1a")
    for sp in ax.spines.values(): sp.set_edgecolor("#1a2040")
    ax.tick_params(colors="#4a5580", labelsize=8)
    ax.xaxis.label.set_color("#4a5580"); ax.yaxis.label.set_color("#4a5580")
    ax.title.set_color("#c0c8e0")
    return fig, ax

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#080b12", plot_bgcolor="#0c0f1a",
    font=dict(family="JetBrains Mono", color="#8892b0", size=11),
    margin=dict(l=10, r=10, t=40, b=10),
    scene=dict(
        bgcolor="#0c0f1a",
        xaxis=dict(backgroundcolor="#0c0f1a", gridcolor="#1a2040",
                   showbackground=True, tickfont=dict(color="#4a5580")),
        yaxis=dict(backgroundcolor="#0c0f1a", gridcolor="#1a2040",
                   showbackground=True, tickfont=dict(color="#4a5580")),
        zaxis=dict(backgroundcolor="#0c0f1a", gridcolor="#1a2040",
                   showbackground=True, tickfont=dict(color="#4a5580")),
    ),
    legend=dict(bgcolor="#0c0f1a", bordercolor="#1a2040", borderwidth=1,
                font=dict(color="#8892b0", size=10)),
)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🌿 Hierarchical Model</h1>
  <p>Agglomerative clustering · Dendrogram · Interactive 3-D · Predict</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.divider()
    st.markdown("**Dataset**")
    uploaded = st.file_uploader("Upload CSV / Excel", type=["csv","xlsx","xls"],
                                label_visibility="collapsed")
    st.divider()
    st.markdown("**Model Parameters**")
    n_clusters  = st.slider("Number of clusters", 2, 15, 3)
    linkage_m   = st.selectbox("Linkage method", ["ward","complete","average","single"])
    dist_metric = st.selectbox("Distance metric",
                               ["euclidean","cosine","cityblock","chebyshev"],
                               help="Ward only works with euclidean")
    scale_data  = st.checkbox("Standardise features", value=True)
    st.divider()
    st.markdown("**Dendrogram**")
    dend_trunc  = st.slider("Truncate last p levels", 0, 20, 12)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
df_raw = None
if uploaded:
    raw_path = os.path.join(RAW_DIR, uploaded.name)
    with open(raw_path,"wb") as f: f.write(uploaded.getbuffer())
    df_raw = pd.read_csv(raw_path) if uploaded.name.endswith(".csv") \
             else pd.read_excel(raw_path)
    st.success(f"✔ **{uploaded.name}** — {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols")

if df_raw is None:
    st.info("⬆ Upload a CSV or Excel file from the sidebar to get started.")
    st.stop()

num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
if len(num_cols) < 2:
    st.error("Need at least 2 numeric columns."); st.stop()

with st.expander("🔍 Preview data", expanded=False):
    st.dataframe(df_raw.head(200), use_container_width=True)

# ── Feature picker (no label, just the multiselect) ──────────────────────────
feature_cols = st.multiselect("", options=num_cols, default=num_cols,
                              placeholder="Select feature columns…",
                              label_visibility="collapsed")
if len(feature_cols) < 2:
    st.warning("Select at least 2 feature columns."); st.stop()

X_raw  = df_raw[feature_cols].dropna().values
sc_tmp = StandardScaler()
X      = sc_tmp.fit_transform(X_raw) if scale_data else X_raw

# ── Enforce ward+euclidean ────────────────────────────────────────────────────
eff_metric = "euclidean" if linkage_m == "ward" else dist_metric

# ── Train button in main area ─────────────────────────────────────────────────
st.markdown(f"""
<div class="train-wrap">
  <div class="train-info">
    <strong>k={n_clusters}</strong> &nbsp;·&nbsp;
    <strong>{linkage_m}</strong> linkage &nbsp;·&nbsp;
    <strong>{eff_metric}</strong> &nbsp;·&nbsp;
    <strong>{len(X):,}</strong> samples &nbsp;·&nbsp;
    scaled={scale_data}
  </div>
""", unsafe_allow_html=True)
train_btn = st.button("🌿 Fit Hierarchical Model", use_container_width=False)
st.markdown("</div>", unsafe_allow_html=True)

# ── Fit ───────────────────────────────────────────────────────────────────────
if train_btn:
    with st.spinner("Computing linkage matrix …"):
        Z      = linkage(X, method=linkage_m, metric=eff_metric)
        labels = fcluster(Z, n_clusters, criterion="maxclust") - 1  # 0-based

    sil = silhouette_score(X, labels, metric=eff_metric,
                           sample_size=min(5000,len(X)), random_state=42)

    model_path = os.path.join(MODEL_DIR, f"hierarchical_k{n_clusters}_{linkage_m}.pkl")
    with open(model_path,"wb") as f:
        pickle.dump({"Z":Z,"labels":labels,"scaler":sc_tmp,
                     "features":feature_cols,"scaled":scale_data,
                     "linkage":linkage_m,"metric":eff_metric,
                     "n_clusters":n_clusters}, f)

    valid_idx = df_raw[feature_cols].dropna().index
    df_result = df_raw.loc[valid_idx].copy()
    df_result["cluster"] = labels
    out_csv = os.path.join(CLUSTERED_DIR, f"hierarchical_k{n_clusters}.csv")
    df_result.to_csv(out_csv, index=False)

    st.session_state.hc_labels      = labels
    st.session_state.hc_Z           = Z
    st.session_state.hc_X           = X
    st.session_state.hc_feature_cols = feature_cols
    st.session_state.hc_df_result   = df_result
    st.session_state.hc_k           = n_clusters
    st.session_state.hc_scale       = scale_data
    st.session_state.hc_model_path  = model_path
    st.session_state.hc_out_csv     = out_csv
    st.session_state.hc_sil         = sil
    st.session_state.hc_linkage     = linkage_m
    st.session_state.hc_metric      = eff_metric
    st.session_state.hc_pred_result = None

# ── Guard ─────────────────────────────────────────────────────────────────────
if st.session_state.hc_labels is None:
    st.stop()

# Pull from state
labels       = st.session_state.hc_labels
Z            = st.session_state.hc_Z
X_ss         = st.session_state.hc_X
feature_cols = st.session_state.hc_feature_cols
df_result    = st.session_state.hc_df_result
k_ss         = st.session_state.hc_k
sil          = st.session_state.hc_sil
model_path   = st.session_state.hc_model_path
out_csv      = st.session_state.hc_out_csv
scaler       = sc_tmp
counts       = pd.Series(labels).value_counts().sort_index()
eff_metric   = st.session_state.hc_metric

st.divider()
st.markdown("### 📊 Results")

# ── Metrics ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metric-row">
  <div class="metric-box"><div class="val">{k_ss}</div><div class="lbl">Clusters</div></div>
  <div class="metric-box"><div class="val">{sil:.3f}</div><div class="lbl">Silhouette</div></div>
  <div class="metric-box"><div class="val">{len(X_ss):,}</div><div class="lbl">Samples</div></div>
  <div class="metric-box"><div class="val">{len(feature_cols)}</div><div class="lbl">Features</div></div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DENDROGRAM  (matplotlib — colour-coded)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="ct">Dendrogram</div>', unsafe_allow_html=True)
fig_d, ax_d = mpl_dark(figsize=(12, 4))
color_thresh = Z[-(k_ss-1), 2] if k_ss > 1 else Z[-1, 2]
dend_kwargs  = dict(ax=ax_d, color_threshold=color_thresh,
                    above_threshold_color="#1a2040",
                    leaf_rotation=90, leaf_font_size=6)
if dend_trunc > 0:
    dend_kwargs.update(truncate_mode="lastp", p=dend_trunc, show_leaf_counts=True)
dendrogram(Z, **dend_kwargs)
ax_d.axhline(color_thresh, color="#f472b6", lw=1, linestyle="--", alpha=0.7,
             label=f"cut @ {color_thresh:.2f}")
ax_d.set_xlabel("Sample index / cluster", fontsize=8)
ax_d.set_ylabel("Distance", fontsize=8)
ax_d.set_title(f"Agglomerative Dendrogram — {st.session_state.hc_linkage} linkage",
               fontsize=10)
ax_d.legend(fontsize=7, facecolor="#0c0f1a", edgecolor="#1a2040", labelcolor="#c0c8e0")
plt.tight_layout()
st.pyplot(fig_d); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# 2-D scatter + cluster sizes
# ══════════════════════════════════════════════════════════════════════════════
col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="ct">Cluster Sizes</div>', unsafe_allow_html=True)
    fig, ax = mpl_dark((5,3.2))
    ax.bar([f"C{i}" for i in counts.index], counts.values,
           color=[PALETTE[i%len(PALETTE)] for i in range(k_ss)], width=0.55)
    ax.set_ylabel("Samples"); ax.set_title("Points per cluster", fontsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    st.markdown('<div class="ct">2-D Cluster Scatter (PCA)</div>', unsafe_allow_html=True)
    pca2 = PCA(n_components=2, random_state=42)
    X2   = pca2.fit_transform(X_ss) if X_ss.shape[1] > 2 else X_ss
    xl2, yl2 = ("PC1","PC2") if X_ss.shape[1] > 2 else (feature_cols[0], feature_cols[1])
    fig, ax   = mpl_dark((5,3.8))
    for ci in range(k_ss):
        mask = labels == ci
        ax.scatter(X2[mask,0], X2[mask,1], s=18, alpha=.7,
                   color=PALETTE[ci%len(PALETTE)], label=f"C{ci}", linewidths=0)
    ax.set_xlabel(xl2); ax.set_ylabel(yl2); ax.set_title("Cluster Scatter", fontsize=10)
    ax.legend(fontsize=7, facecolor="#0c0f1a", edgecolor="#1a2040",
              labelcolor="#c0c8e0", loc="best")
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ── Radar chart ───────────────────────────────────────────────────────────────
# compute cluster means in original feature space
cluster_means = np.array([X_ss[labels==ci].mean(axis=0) for ci in range(k_ss)])
mn = cluster_means.min(0); mx = cluster_means.max(0)
rng = np.where(mx-mn==0, 1, mx-mn)
normed = (cluster_means - mn) / rng

col_r1, col_r2 = st.columns(2)
with col_r1:
    st.markdown('<div class="ct">Centroid Radar Chart</div>', unsafe_allow_html=True)
    N      = len(feature_cols)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    fig_rad = plt.figure(figsize=(5.5,4.5), facecolor="#080b12")
    ax_rad  = fig_rad.add_subplot(111, polar=True, facecolor="#0c0f1a")
    ax_rad.spines["polar"].set_color("#1a2040")
    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(feature_cols, color="#8892b0", fontsize=7.5)
    ax_rad.set_yticks([0.25,0.5,0.75,1.0])
    ax_rad.set_yticklabels(["","","",""], fontsize=0)
    ax_rad.set_ylim(0,1)
    ax_rad.grid(color="#1a2040", linewidth=0.6)
    for ci in range(k_ss):
        vals = normed[ci].tolist() + normed[ci][:1].tolist()
        c = PALETTE[ci%len(PALETTE)]
        ax_rad.plot(angles, vals, color=c, linewidth=1.8, label=f"C{ci}")
        ax_rad.fill(angles, vals, color=c, alpha=0.10)
    ax_rad.legend(fontsize=7, facecolor="#0c0f1a", edgecolor="#1a2040",
                  labelcolor="#c0c8e0", loc="upper right", bbox_to_anchor=(1.35,1.15))
    ax_rad.set_title("Cluster Means (normalised)", color="#c0c8e0", fontsize=9, pad=14)
    plt.tight_layout()
    st.pyplot(fig_rad); plt.close()

with col_r2:
    st.markdown('<div class="ct">Feature Mean per Cluster</div>', unsafe_allow_html=True)
    n_feat = len(feature_cols); x_idx = np.arange(n_feat)
    width  = 0.8/k_ss
    fig_gb, ax_gb = mpl_dark((5.5,4))
    for ci in range(k_ss):
        ax_gb.bar(x_idx + ci*width - (k_ss-1)*width/2, cluster_means[ci], width,
                  color=PALETTE[ci%len(PALETTE)], label=f"C{ci}", alpha=0.88)
    ax_gb.set_xticks(x_idx)
    ax_gb.set_xticklabels(feature_cols, rotation=35, ha="right", fontsize=8, color="#c0c8e0")
    ax_gb.set_ylabel("Mean (scaled)"); ax_gb.set_title("Cluster Mean Features", fontsize=10)
    ax_gb.legend(fontsize=7, facecolor="#0c0f1a", edgecolor="#1a2040",
                 labelcolor="#c0c8e0", ncol=min(k_ss,5))
    plt.tight_layout(); st.pyplot(fig_gb); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTED CLUSTERS TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.markdown("### 🏷️ Predicted Clusters")
st.markdown('<div class="ct">Dataset with Cluster Labels</div>', unsafe_allow_html=True)

def color_cluster(val):
    try:
        c = PALETTE[int(val)%len(PALETTE)]
        return f"color:{c}; font-weight:700; font-family:'JetBrains Mono',monospace"
    except:
        return ""

st.dataframe(df_result.style.map(color_cluster, subset=["cluster"]),
             use_container_width=True, height=320)

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE-ROW PREDICTOR  (nearest cluster mean)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="ct">Predict cluster for a new data point</div>', unsafe_allow_html=True)
with st.expander("🔮 Enter feature values", expanded=True):
    col_inputs = st.columns(min(len(feature_cols), 4))
    new_vals   = {}
    for i, col in enumerate(feature_cols):
        col_min  = float(df_raw[col].min())
        col_max  = float(df_raw[col].max())
        col_mean = float(df_raw[col].mean())
        prev     = (st.session_state.hc_pred_vals or {}).get(col, round(col_mean,4))
        new_vals[col] = col_inputs[i%len(col_inputs)].number_input(
            col, value=prev, min_value=col_min, max_value=col_max,
            step=round((col_max-col_min)/100, 6), format="%.4f",
            key=f"hc_pred_{col}")

    if st.button("🔍 Predict Cluster", key="hc_predict"):
        new_row    = np.array([[new_vals[c] for c in feature_cols]])
        new_scaled = sc_tmp.transform(new_row) if st.session_state.hc_scale else new_row
        # nearest centroid (cluster mean)
        dists = [np.linalg.norm(new_scaled - cluster_means[ci]) for ci in range(k_ss)]
        pred_cl = int(np.argmin(dists))
        st.session_state.hc_pred_result = {"cluster": pred_cl, "dists": dists}
        st.session_state.hc_pred_vals   = new_vals

    if st.session_state.hc_pred_result is not None:
        pred_cl = st.session_state.hc_pred_result["cluster"]
        dists   = st.session_state.hc_pred_result["dists"]
        badges  = "".join([
            f'<span style="background:#0c0f1a;border:1px solid '
            f'{"#0d9488" if i==pred_cl else "#1a2040"};'
            f'border-radius:6px;padding:.2rem .6rem;'
            f'font-family:JetBrains Mono,monospace;font-size:.75rem;'
            f'color:{"#2dd4bf" if i==pred_cl else "#3a4560"};">'
            f'C{i}: {d:.3f}</span>'
            for i, d in enumerate(dists)
        ])
        st.markdown(f"""
        <div class="pred-card">
          <div style="color:#3a4560;font-size:.78rem;font-family:'JetBrains Mono',monospace;
                      text-transform:uppercase;letter-spacing:.1em;">Nearest cluster</div>
          <div class="pred-badge">🌿 Cluster {pred_cl}</div>
          <div style="margin-top:.8rem;font-size:.78rem;color:#3a4560;">
            Distance to all cluster means:</div>
          <div style="display:flex;gap:.5rem;flex-wrap:wrap;margin-top:.4rem;">{badges}</div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE 3-D VISUALISATIONS  (Plotly — fully rotatable)
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.markdown("### 🧊 Interactive 3-D Visualisations")
st.caption("Drag to rotate · Scroll to zoom · Double-click to reset")

# PCA to 3 components
pca3 = PCA(n_components=min(3, X_ss.shape[1]), random_state=42)
Xr   = pca3.fit_transform(X_ss)
if Xr.shape[1] == 2:
    Xr = np.hstack([Xr, np.zeros((len(Xr),1))])
xl3 = "PC1" if X_ss.shape[1]>2 else feature_cols[0]
yl3 = "PC2" if X_ss.shape[1]>2 else feature_cols[1]
zl3 = "PC3" if X_ss.shape[1]>3 else (feature_cols[2] if X_ss.shape[1]==3 else "—")

cluster_means_3d = np.array([Xr[labels==ci].mean(0) for ci in range(k_ss)])

# ── 3-D Scatter ───────────────────────────────────────────────────────────────
st.markdown('<div class="ct">3-D Cluster Scatter (rotate me!)</div>', unsafe_allow_html=True)
traces = []
for ci in range(k_ss):
    mask = labels == ci
    traces.append(go.Scatter3d(
        x=Xr[mask,0], y=Xr[mask,1], z=Xr[mask,2],
        mode="markers",
        marker=dict(size=3.5, color=PALETTE[ci%len(PALETTE)],
                    opacity=0.75, line=dict(width=0)),
        name=f"Cluster {ci}"
    ))
# cluster mean markers
traces.append(go.Scatter3d(
    x=cluster_means_3d[:,0], y=cluster_means_3d[:,1], z=cluster_means_3d[:,2],
    mode="markers+text",
    marker=dict(size=10, color="white", symbol="diamond",
                line=dict(color="#080b12", width=1.5)),
    text=[f"C{i}" for i in range(k_ss)],
    textfont=dict(color="white", size=10),
    textposition="top center",
    name="Cluster Mean"
))

fig_3d = go.Figure(data=traces)

fig_3d.update_layout(
    paper_bgcolor=PLOTLY_LAYOUT["paper_bgcolor"],
    plot_bgcolor=PLOTLY_LAYOUT["plot_bgcolor"],
    font=PLOTLY_LAYOUT["font"],
    height=560,
    title=dict(
        text="3-D Cluster Scatter",
        font=dict(color="#8892b0", size=13)
    ),
    scene=dict(
        **PLOTLY_LAYOUT["scene"],
        xaxis_title=xl3,
        yaxis_title=yl3,
        zaxis_title=zl3
    )
)

st.plotly_chart(fig_3d, use_container_width=True)

# ── 3-D Cluster size cylinders ────────────────────────────────────────────────
col4a, col4b = st.columns(2)

with col4a:
    st.markdown('<div class="ct">3-D Cluster Size Bars</div>', unsafe_allow_html=True)
    bar_traces = []
    for ci in range(k_ss):
        cnt = int(counts.get(ci,0))
        bar_traces.append(go.Bar(
            name=f"C{ci}", x=[f"Cluster {ci}"], y=[cnt],
            marker_color=PALETTE[ci%len(PALETTE)], opacity=0.85
        ))
    fig_bar3 = go.Figure(data=bar_traces)
    fig_bar3.update_layout(
        paper_bgcolor="#080b12", plot_bgcolor="#0c0f1a",
        font=dict(family="JetBrains Mono", color="#8892b0", size=11),
        height=350, showlegend=False, barmode="group",
        xaxis=dict(gridcolor="#1a2040", tickfont=dict(color="#4a5580")),
        yaxis=dict(gridcolor="#1a2040", tickfont=dict(color="#4a5580"), title="Samples"),
        margin=dict(l=10,r=10,t=30,b=10),
        title=dict(text="Cluster Sizes", font=dict(color="#8892b0",size=12))
    )
    st.plotly_chart(fig_bar3, use_container_width=True)

with col4b:
    st.markdown('<div class="ct">3-D Feature Landscape (rotate me!)</div>', unsafe_allow_html=True)
    # Surface: clusters × features z-score
    z_surf = cluster_means           # shape (k, n_feat)
    feat_idx = list(range(len(feature_cols)))
    clust_idx = list(range(k_ss))
    fig_surf = go.Figure(data=[go.Surface(
        x=feat_idx, y=clust_idx, z=z_surf,
        colorscale="Teal", opacity=0.88,
        contours=dict(
            x=dict(show=True, color="#1a2040", width=1),
            y=dict(show=True, color="#1a2040", width=1),
        )
    )])
    fig_surf.update_layout(
    paper_bgcolor=PLOTLY_LAYOUT["paper_bgcolor"],
    plot_bgcolor=PLOTLY_LAYOUT["plot_bgcolor"],
    font=PLOTLY_LAYOUT["font"],
    scene=dict(
        xaxis=dict(
            tickvals=feat_idx,
            ticktext=feature_cols,
            title="Feature"
        ),
        yaxis=dict(
            tickvals=clust_idx,
            ticktext=[f"C{i}" for i in range(k_ss)],
            title="Cluster"
        ),
        zaxis=dict(
            title="Mean (scaled)"
        )
    ),
    height=380,
    title=dict(
        text="Cluster Mean Landscape",
        font=dict(color="#8892b0", size=12)
    )
)
    st.plotly_chart(fig_surf, use_container_width=True)

# ── 3-D line dendrogram (top-level merges) ───────────────────────────────────
st.markdown('<div class="ct">3-D Merge Tree (top 30 merges — rotate me!)</div>',
            unsafe_allow_html=True)
# Map each node to a 3-D position: x=position, y=0, z=distance
n = len(X_ss)
positions = {i: (i, 0, 0) for i in range(n)}  # leaf positions
top_merges = min(30, len(Z))
edges_x, edges_y, edges_z = [], [], []
node_x, node_y, node_z, node_text = [], [], [], []
for idx in range(len(Z) - top_merges, len(Z)):
    row    = Z[idx]
    left   = int(row[0]); right = int(row[1]); dist = row[2]
    new_id = n + idx
    if left in positions and right in positions:
        lx,ly,lz = positions[left]; rx,ry,rz = positions[right]
        mx = (lx + rx) / 2
        positions[new_id] = (mx, 0, dist)
        # draw edges
        for px,py,pz in [(lx,ly,lz),(rx,ry,rz)]:
            edges_x += [px, mx, None]
            edges_y += [py, 0,  None]
            edges_z += [pz, dist, None]
        node_x.append(mx); node_y.append(0); node_z.append(dist)
        node_text.append(f"merge {idx}<br>dist={dist:.3f}")

fig_tree = go.Figure()
fig_tree.add_trace(go.Scatter3d(
    x=edges_x, y=edges_y, z=edges_z,
    mode="lines",
    line=dict(color="#2dd4bf", width=2),
    name="Merge edges", hoverinfo="none"
))
fig_tree.add_trace(go.Scatter3d(
    x=node_x, y=node_y, z=node_z,
    mode="markers", marker=dict(size=5, color=node_z, colorscale="Teal",
                                 line=dict(width=0)),
    text=node_text, hoverinfo="text", name="Merge nodes"
))
layout_cfg = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "scene"}

fig_tree.update_layout(
    **layout_cfg,
    scene=dict(
        **PLOTLY_LAYOUT["scene"],
        xaxis_title="Position",
        yaxis_title="",
        zaxis_title="Merge Distance"
    ),
    height=480,
    title=dict(
        text="Hierarchical Merge Tree (3-D)",
        font=dict(color="#8892b0", size=13)
    )
)
st.write("Number of traces:", len(fig_tree.data))
st.plotly_chart(fig_tree, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# DOWNLOADS + SAVED BANNER
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
c1, c2 = st.columns(2)
with c1:
    st.download_button("⬇ Download Clustered CSV",
                       df_result.to_csv(index=False).encode(),
                       file_name=f"hierarchical_k{k_ss}.csv", mime="text/csv",
                       use_container_width=True)
with c2:
    with open(model_path,"rb") as f:
        st.download_button("⬇ Download Model (.pkl)", f.read(),
                           file_name=os.path.basename(model_path),
                           mime="application/octet-stream",
                           use_container_width=True)

abs_model = os.path.abspath(model_path)
abs_csv   = os.path.abspath(out_csv)
ts        = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(f"""
<div class="saved-banner">
  ✔ Model saved to &nbsp;<strong>{abs_model}</strong><br>
  ✔ Clustered data saved to &nbsp;<strong>{abs_csv}</strong><br>
  <span>Saved at {ts} &nbsp;·&nbsp; k={k_ss} &nbsp;·&nbsp;
  {st.session_state.hc_linkage} linkage &nbsp;·&nbsp; silhouette={sil:.4f}</span>
</div>
""", unsafe_allow_html=True)
"""Osteoarthritis Risk Marker Grouping for Early Screening  |  SIH26004
Unsupervised learning: patients are grouped with K-Means using ONLY their risk-marker columns.
Patient outcomes (the `progressed` column) are never used for clustering - only for checking the groups afterwards.
Built with Streamlit + Plotly + scikit-learn."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="OA Risk Screening", page_icon="🦴", layout="wide")
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#2EC4B6", "#F6AE2D", "#5B8DEF", "#E86A92", "#9B8CFF", "#7BD389", "#F28C5B", "#8AA1B1"]

OUTCOME = "progressed"                                   # optional 0/1 outcome column: kept OUT of the clustering
DATA_FILE = Path(__file__).with_name("dataset.csv")      # your dataset, if you save it next to app.py
LABELS = {"ctx2": "CTX-II", "comp": "COMP", "il6": "IL-6", "crp": "CRP", "ha": "Hyaluronic acid",
          "womac_pain": "WOMAC pain", "jsw": "Joint space width", "bmi": "BMI", "age": "Age"}

# A little styling so the dashboard looks clean on the dark medical theme
st.markdown("""<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
[data-testid="stMetric"] {background:#16222F; border:1px solid #243447; border-radius:12px; padding:14px 18px;}
[data-testid="stMetricLabel"] p {color:#9FB3C8;}
h1, h2, h3 {letter-spacing:-0.01em;}
</style>""", unsafe_allow_html=True)


def style(fig, height=380):
    """Make every chart match the dark theme (transparent background, light text)."""
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(color="#E8EEF4"), legend_title_text="")
    fig.update_xaxes(gridcolor="#223142", zeroline=False)
    fig.update_yaxes(gridcolor="#223142", zeroline=False)
    return fig


# ------------------------------------------------------------------ data (your real dataset only)
def load_data():
    """Use the CSV uploaded in the sidebar, otherwise dataset.csv next to app.py. No data is ever generated."""
    up = st.sidebar.file_uploader("Upload patient CSV", type="csv")
    if up is not None:
        return pd.read_csv(up), up.name
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE), DATA_FILE.name
    return None, None


def default_markers(df):
    """All numeric columns except the outcome and ID columns."""
    return [c for c in df.select_dtypes("number").columns if c != OUTCOME and c.lower() not in ("id", "patient_id")]


@st.cache_data
def prepare(df, markers):
    """Preprocessing: drop rows with a missing marker value (nothing is filled in), then standardise each marker."""
    clean = df.dropna(subset=list(markers)).reset_index(drop=True)
    X = StandardScaler().fit_transform(clean[list(markers)].to_numpy(dtype=float))
    return clean, X


# ------------------------------------------------------------------ clustering + evaluation
@st.cache_data
def kmeans_labels(X, k):
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)


@st.cache_data
def silhouette_by_k(X):
    return pd.Series({k: silhouette_score(X, kmeans_labels(X, k)) for k in range(2, 9)})


@st.cache_data
def stability(X, k, runs=20):
    """Cluster stability: re-run K-Means on bootstrap resamples and compare with the main grouping (ARI, 1 = identical)."""
    reference = kmeans_labels(X, k)
    rng = np.random.default_rng(0)
    scores = []
    for i in range(runs):
        sample = rng.choice(len(X), len(X))
        km = KMeans(n_clusters=k, n_init=3, random_state=i).fit(X[sample])
        scores.append(adjusted_rand_score(reference, km.predict(X)))
    return np.array(scores)


def name_groups(labels):
    """Group 1 = the largest group, Group 2 = next largest ... (names do not use the outcome)."""
    order = pd.Series(labels).value_counts().index
    names = {old: f"Group {i + 1}" for i, old in enumerate(order)}
    return pd.Series(labels).map(names).to_numpy()


def outcome_separation(outcome, groups):
    """Gap between the highest and lowest outcome rate across groups (larger = groups differ more in outcome)."""
    rate = outcome.groupby(groups).mean()
    return float(rate.max() - rate.min())


def age_band_baseline(clean):
    """Simple baseline to beat: group patients only by age band."""
    if "age" not in clean:
        return None
    band = pd.cut(clean["age"], [0, 45, 55, 65, 200], labels=["Up to 45", "46-55", "56-65", "Over 65"])
    return band.astype(object).where(band.notna(), None)


# ------------------------------------------------------------------ 3D knee model
# Axes: x = left/right (medial = -x, lateral = +x), y = front/back (front = +y), z = up.
# Every part is a smooth parametric surface, so lighting looks soft and rounded.
BONE_SCALE = [[0, "#c9b98f"], [0.5, "#e3d7b8"], [1, "#f3ecd9"]]
CARTILAGE_SCALE = [[0, "#bfe8e4"], [0.5, "#f2dc8c"], [1, "#d9483b"]]   # healthy -> thinning -> eroded
LIGAMENT_SCALE = [[0, "#c79a6b"], [1, "#e6c598"]]
MENISCUS_SCALE = [[0, "#c9977a"], [1, "#ecc7a9"]]
LIGHT = dict(ambient=0.50, diffuse=0.85, specular=0.35, roughness=0.40, fresnel=0.25)
LIGHT_POS = dict(x=1200, y=1800, z=2600)
RES = 38                                   # grid resolution: higher = smoother but heavier

# femur condyles (rounded lobes) and tibial plateau sizes
CX, CY, CZ, CA, CB, CC = 0.70, -0.10, 1.30, 1.00, 1.10, 1.00      # lobe offset, centre, half-sizes
PA, PB, PM, PZ, PC = 1.70, 1.15, 3.0, -0.80, 0.32                 # plateau half-width/depth, squareness, height, thickness


def sp(t, e):
    """Signed power: a value of e < 1 turns a sphere into a softly 'boxy' rounded shape."""
    return np.sign(t) * np.abs(t) ** e


def smooth(t):
    """Smooth 0 -> 1 ramp."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def rounded(cx, cy, cz, a, b, c, e1=0.9, e2=0.9, u=None, v=None):
    """Rounded ellipsoid. u goes around (0..2pi), v goes from the top (0) to the bottom (pi)."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, RES) if u is None else u,
                       np.linspace(0, np.pi, RES) if v is None else v)
    return (cx + a * sp(np.sin(v), e1) * sp(np.cos(u), e2),
            cy + b * sp(np.sin(v), e1) * sp(np.sin(u), e2),
            cz + c * sp(np.cos(v), e1), u, v)


def plateau_top(x, y):
    """Height of the top of the tibial plateau. The inner (medial) side is slightly dished."""
    g = (np.abs(x) / PA) ** PM + (np.abs(y) / PB) ** PM
    return PZ + PC * np.sqrt(np.clip(1 - g, 0, 1)) - 0.07 * np.exp(-((x + CX) ** 2 + y ** 2) / 0.45)


def shaft(z_far, z_joint, size_fn, y_fn=lambda z: 0 * z):
    """A bone shaft made of stacked ellipses. size_fn(z) gives (half-width, half-depth).
    The far end is rounded off; the joint end is left open (it is hidden inside the joint)."""
    u, z = np.meshgrid(np.linspace(0, 2 * np.pi, RES), np.linspace(z_far, z_joint, 70))
    a, b = size_fn(z)
    cap = 0.6
    d = np.abs(z - z_far)
    k = np.sqrt(np.clip(1 - ((cap - d) / cap).clip(0) ** 2, 0, 1))      # rounded tip
    return a * k * np.cos(u), y_fn(z) + b * k * np.sin(u), z, u


def femur_body(fz):
    """Femur: one continuous surface from the shaft down into the two condyles.
    Below the 'seam' height the two condyle ellipsoids take over, so the join is seamless."""
    zc = CZ + fz
    z_seam = zc - 0.45 * CC
    th, z = np.meshgrid(np.linspace(0, 2 * np.pi, RES), np.linspace(7.2, z_seam, 90))
    dx, dy = np.cos(th), np.sin(th)
    f = np.sqrt(np.clip(1 - ((z - zc) / CC) ** 2, 1e-6, 1))                # lobe size at this height
    A, B = CA * f, CB * f
    rho_u = np.zeros_like(th)                                               # outline of the two lobes together
    for s in (-1, 1):
        cx = s * CX
        q2 = dx ** 2 / A ** 2 + dy ** 2 / B ** 2
        q1 = cx * dx / A ** 2
        q0 = cx ** 2 / A ** 2 - 1
        disc = q1 ** 2 - q2 * q0
        r = np.where(disc > 0, (q1 + np.sqrt(np.clip(disc, 0, None))) / q2, 0)
        rho_u = np.maximum(rho_u, np.clip(r, 0, None))
    top = smooth((z - z_seam) / 1.2)                                        # shaft fades in above the seam
    a_s = (0.82 + 0.50 * smooth((4.8 - z) / 2.2)) * top
    b_s = (0.80 + 0.10 * smooth((4.8 - z) / 2.2)) * top
    rho_s = 1 / np.sqrt((dx / a_s.clip(1e-3)) ** 2 + (dy / b_s.clip(1e-3)) ** 2)
    rho = 0.5 * (rho_u + rho_s + np.sqrt((rho_u - rho_s) ** 2 + 0.03))      # smooth maximum of the two outlines
    tipk = np.sqrt(np.clip(1 - ((0.6 - (7.2 - z)) / 0.6).clip(0) ** 2, 0, 1))
    y = CY + rho * tipk * dy - 0.10 * smooth((z - 3) / 4)
    return rho * tipk * dx, y, z, th


def tube(p0, p1, r, bend=(0, 0, 0), flat=1.0, n=22):
    """Ligament: a smooth curved band/tube from p0 to p1. 'flat' > 1 makes it a broad flat band."""
    p0, p1, bend = map(np.array, (p0, p1, bend))
    t = np.linspace(0, 1, 30)[:, None]
    path = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ((p0 + p1) / 2 + bend) + t ** 2 * p1
    d = np.gradient(path, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.cross(d, [1.0, 0, 0])                    # broad direction (front-back for upright bands)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, d)
    ang = np.linspace(0, 2 * np.pi, n)[None, :, None]
    rad = (r * (1 - 0.25 * np.sin(np.pi * t)))[:, :, None]
    pts = path[:, None, :] + rad * (flat * np.cos(ang) * side[:, None, :] + np.sin(ang) * up[:, None, :])
    return pts[..., 0], pts[..., 1], pts[..., 2]


def meniscus(sx, sev, cart_t):
    """C-shaped wedge of cushion tissue on the tibial plateau (thick outer edge, thin inner edge).
    sx = -1: medial meniscus (larger C shape). sx = +1: lateral meniscus (rounder, almost closed)."""
    open_w = np.radians(100 if sx < 0 else 60)                   # the gap that faces the middle of the knee
    mid = 0 if sx < 0 else np.pi
    phi, s = np.meshgrid(np.linspace(mid + open_w / 2, mid + 2 * np.pi - open_w / 2, 80),
                         np.linspace(0, 2 * np.pi, 26))
    w, rm = 0.52, 0.64                                           # wedge width and mid-radius
    q = (w / 2) * np.cos(s)                                      # across the wedge: + outer edge, - inner edge
    horn = np.sin(np.clip((phi - phi.min()) / (phi.max() - phi.min()), 0, 1) * np.pi) ** 0.45   # tapered horns
    height = (0.92 if sx < 0 else 0.82) * (1 - 0.55 * sev)       # menisci thin out as OA gets worse
    top = height * np.clip((q + w / 2) / w, 0.05, 1) ** 0.8 * (0.30 + 0.70 * horn)
    x = sx * CX + 0.86 * (rm + q) * np.cos(phi)
    y = 1.00 * (rm + q) * np.sin(phi)
    z = plateau_top(x, y) + cart_t + 0.5 * top * (1 + np.sin(s))
    return x, y, z, 0.35 + 0.5 * horn * (1 + np.sin(s)) / 2


def knee_figure(kl, show_bone=True, show_cart=True, show_meniscus=True, spurs=True):
    sev = kl / 4                                                 # 0 = healthy ... 1 = severe
    fz = -0.30 * sev                                             # joint-space narrowing: femur sinks with severity
    zc = CZ + fz
    f = go.Figure()

    def add(x, y, z, scale, c=None):
        c = np.full_like(z, 0.6) if c is None else c
        f.add_trace(go.Surface(x=np.round(x, 3), y=np.round(y, 3), z=np.round(z, 3), surfacecolor=np.round(c, 3),
                               colorscale=scale, cmin=0, cmax=1, showscale=False, lighting=LIGHT,
                               lightposition=LIGHT_POS, hoverinfo="skip"))

    def tone(u, v, k=1.0):                                       # gentle natural variation in bone colour
        return 0.62 + 0.09 * k * np.sin(2 * u + 1) * np.sin(3 * v) + 0.06 * np.cos(5 * u - v)

    if show_bone:
        # ---- femur (thigh bone) + patella (knee cap)
        x, y, z, u = femur_body(fz)
        add(x, y, z, BONE_SCALE, tone(u, z * 2, 0.7))
        v0 = np.arccos(np.clip((z.min() - zc) / CC, -1, 1)) + 0.01
        for sx in (-1, 1):
            x, y, z, u, v = rounded(sx * CX, CY, zc, CA, CB, CC, 1, 1, v=np.linspace(v0, np.pi, RES))
            add(x, y, z, BONE_SCALE, tone(u + sx, v))
        x, y, z, u, v = rounded(0, 1.28, 1.80 + fz, 0.70, 0.34, 0.82, 0.85, 0.9)
        add(x, y, z, BONE_SCALE, tone(u, v, 0.6))
        # ---- tibia (shin bone): plateau top, plateau underside, tapered shaft, small central spine
        r_, th = np.meshgrid(np.linspace(0, 1, RES), np.linspace(0, 2 * np.pi, RES))
        px_, py_ = PA * r_ * sp(np.cos(th), 2 / PM), PB * r_ * sp(np.sin(th), 2 / PM)
        add(px_, py_, plateau_top(px_, py_), BONE_SCALE, tone(th, r_ * 3, 0.6))
        g = (np.abs(px_) / PA) ** PM + (np.abs(py_) / PB) ** PM
        add(px_, py_, PZ - PC * np.sqrt(np.clip(1 - g, 0, 1)), BONE_SCALE, tone(th, r_ * 3, 0.6))
        x, y, z, u = shaft(-7.2, -0.95, lambda z: (0.72 + 0.74 * smooth((z + 3.8) / 2.9), 0.66 + 0.42 * smooth((z + 3.8) / 2.9)),
                           y_fn=lambda z: 0.05 * smooth((z + 7) / 3))
        add(x, y, z, BONE_SCALE, tone(u, z * 2, 0.7))
        x, y, z, u, v = rounded(0, 0.0, -0.45, 0.30, 0.22, 0.20)
        add(x, y, z, BONE_SCALE, tone(u, v))
        # ---- fibula (thin bone on the outer side, with a small head)
        x, y, z, u = shaft(-7.0, -1.15, lambda z: (0.25 + 0.14 * smooth((z + 2.6) / 1.4), 0.24 + 0.12 * smooth((z + 2.6) / 1.4)))
        add(x + 1.92, y - 0.25, z, BONE_SCALE, tone(u, z * 2, 0.5))
        x, y, z, u, v = rounded(1.90, -0.25, -1.30, 0.46, 0.40, 0.40, 0.9, 0.9)           # fibula head
        add(x, y, z, BONE_SCALE, tone(u, v, 0.5))
        # ---- ligaments: side bands (collateral) and the two crossing ones in the middle (cruciate)
        for p0, p1, bend, r, flat in (((-1.58, -0.05, 1.05 + fz), (-1.50, -0.10, -2.10), (-0.14, 0, 0), 0.07, 2.6),
                                      ((1.58, -0.05, 1.05 + fz), (1.85, -0.25, -1.55), (0.10, 0, 0), 0.06, 2.2),
                                      ((0.10, 0.30, -0.35), (0.30, -0.25, 0.95 + fz), (0.05, 0.05, 0), 0.09, 1.0),
                                      ((-0.08, -0.55, -0.40), (-0.22, 0.15, 0.95 + fz), (-0.05, -0.05, 0), 0.10, 1.0)):
            x, y, z = tube(p0, p1, r, bend, flat)
            add(x, y, z, LIGAMENT_SCALE, np.linspace(0.3, 0.8, z.shape[0])[:, None] * np.ones_like(z))

    cart_t = 0.07                                                # healthy cartilage thickness
    if show_cart:
        # ---- femoral cartilage: a thin glossy layer on the bottom of each condyle; it thins out where worn
        for sx in (-1, 1):
            u, v = np.meshgrid(np.linspace(0, 2 * np.pi, RES), np.linspace(0.58 * np.pi, 0.985 * np.pi, RES))
            bump = np.exp(-((v - 0.82 * np.pi) / 0.38) ** 2) * (0.65 + 0.35 * np.cos(3 * u + sx))
            wear = np.clip(sev * (0.30 + 0.70 * bump) * (1.25 if sx < 0 else 0.85), 0, 1)
            edge = smooth((v - 0.58 * np.pi) / 0.10)                 # fade into the bone at the rim
            t = np.maximum(cart_t * (1 - 0.88 * wear), 0.012) * edge + 0.004
            x, y, z, _, _ = rounded(sx * CX, CY, zc, CA + t, CB + t, CC + t, 1, 1, u=u[0], v=v[:, 0])
            add(x, y, z, CARTILAGE_SCALE, wear)
        # ---- tibial cartilage: two pads on the plateau (inner side wears more)
        for sx in (-1, 1):
            r_, th = np.meshgrid(np.linspace(0, 1, RES), np.linspace(0, 2 * np.pi, RES))
            x, y = sx * CX + 0.86 * r_ * np.cos(th), 1.0 * r_ * np.sin(th)
            wear = np.clip(sev * (0.30 + 0.70 * np.exp(-((r_ - 0.30) / 0.5) ** 2) * (0.7 + 0.3 * np.cos(2 * th)))
                           * (1.3 if sx < 0 else 0.8), 0, 1)
            t = np.maximum(cart_t * 1.1 * (1 - 0.88 * wear), 0.012) * smooth((1 - r_) / 0.10 + 0.02) + 0.004
            add(x, y, plateau_top(x, y) + t, CARTILAGE_SCALE, wear)

    if show_meniscus:
        for sx in (-1, 1):
            x, y, z, c = meniscus(sx, sev, cart_t * 1.1 if show_cart else 0.0)
            add(x, y, z, MENISCUS_SCALE, c)

    if show_bone and spurs and kl >= 2:
        # osteophytes (bone spurs): small bumps along the joint margins that grow with severity
        n = 2 * kl + 2
        sz = 0.09 + 0.07 * sev
        for i in range(n):
            th = 2 * np.pi * (i + 0.5) / n + 0.4
            ex, ey = PA * sp(np.cos(th), 2 / PM), PB * sp(np.sin(th), 2 / PM)       # tibial rim
            x, y, z, _, _ = rounded(ex * 1.02, ey * 1.02, PZ + 0.03, sz * 1.4, sz * 1.4, sz * 0.8)
            add(x, y, z, BONE_SCALE, np.full_like(z, 0.8))
            s_, v = (-1 if i % 2 == 0 else 1), 0.70 * np.pi                          # femoral rim
            x, y, z, _, _ = rounded(s_ * CX + (CA + 0.02) * np.sin(v) * np.cos(th), CY + (CB + 0.02) * np.sin(v) * np.sin(th),
                                    zc + CC * np.cos(v), sz * 1.3, sz * 1.3, sz)
            add(x, y, z, BONE_SCALE, np.full_like(z, 0.8))

    # ---------- camera, transparent background and rotation controls
    def eye(angle):
        return dict(x=2.8 * np.cos(angle), y=2.8 * np.sin(angle), z=0.40)
    start, ctr = np.radians(55), dict(x=0, y=0, z=0.10)
    ax = dict(visible=False)
    f.update_layout(
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data", bgcolor="rgba(0,0,0,0)", dragmode="turntable",
                   camera=dict(eye=eye(start), center=ctr, projection=dict(type="perspective"))),
        margin=dict(l=0, r=0, t=0, b=0), height=600, paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
        updatemenus=[dict(type="buttons", direction="left", x=0.02, y=0.04, xanchor="left", yanchor="bottom",
                          bgcolor="#16222F", bordercolor="#2EC4B6", font=dict(color="#E8EEF4"),
                          buttons=[dict(label="▶ Auto-rotate", method="animate",
                                        args=[None, dict(frame=dict(duration=45, redraw=True), transition=dict(duration=0),
                                                         fromcurrent=True, mode="immediate")]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                           transition=dict(duration=0))])])])
    f.frames = [go.Frame(layout=dict(scene_camera=dict(eye=eye(start + a), center=ctr)))
                for a in np.radians(np.arange(0, 360, 4))]
    return f


@st.cache_data
def cached_knee(kl, bone, cart, men, spurs):
    return knee_figure(kl, bone, cart, men, spurs)


# ------------------------------------------------------------------ pages
def data_ready(ctx):
    """Show a friendly message (and skip the page) when no usable dataset is loaded."""
    if ctx.get("error"):
        st.info(ctx["error"])
        return False
    return True


def page_overview(ctx):
    st.title("🦴 Osteoarthritis Risk Marker Grouping for Early Screening")
    st.caption("Smart India Hackathon 2026 · PS ID SIH26004 · MDoNER · North Eastern Region")
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Objective")
        st.markdown("Group osteoarthritis patients by their **risk-marker signatures** using unsupervised learning "
                    "(K-Means), so early screening can focus on the groups with the most concerning marker patterns.")
        st.markdown("1. **Dataset & Preprocessing**: check the data and prepare the markers\n"
                    "2. **Clustering**: group patients with K-Means\n"
                    "3. **Results**: check the groups against outcomes and an age-band baseline")
        if not ctx.get("error"):
            a, b = st.columns(2)
            a.metric("Patients", len(ctx["clean"]))
            b.metric("Markers used", len(ctx["markers"]))
        else:
            st.info(ctx["error"])
        st.divider()
        st.markdown("**3D knee illustration**")
        kl = st.select_slider("Kellgren–Lawrence grade", [0, 1, 2, 3, 4], value=2,
                              format_func=lambda g: f"KL {g} · " + ["healthy", "doubtful", "minimal", "moderate", "severe"][g])
        c1, c2 = st.columns(2)
        bone = c1.toggle("Bone", True)
        cart = c1.toggle("Cartilage", True)
        men = c2.toggle("Meniscus", True)
        spurs = c2.toggle("Bone spurs", True)
        st.caption("Cartilage colour: pale blue = healthy, yellow = thinning, red = eroded. Drag to rotate, scroll to zoom, "
                   "or press Auto-rotate. This is a general illustration of KL grades, not generated from patient data.")
    with left:
        st.plotly_chart(cached_knee(kl, bone, cart, men, spurs), width="stretch",
                        config={"displayModeBar": False, "scrollZoom": True})


def page_data(ctx):
    st.header("Dataset & Preprocessing")
    if not data_ready(ctx):
        return
    raw, clean, markers = ctx["raw"], ctx["clean"], ctx["markers"]
    m = st.columns(4)
    m[0].metric("Patients in file", len(raw))
    m[1].metric("Columns", raw.shape[1])
    m[2].metric("Markers used", len(markers))
    m[3].metric("Rows after cleaning", len(clean))
    st.caption(f"Source: {ctx['source']}")

    st.subheader("Data preview")
    st.dataframe(raw.head(10), width="stretch")

    st.subheader("Preprocessing steps")
    removed = len(raw) - len(clean)
    st.markdown(f"1. **Select markers**: the numeric columns used as clustering inputs (change them in the sidebar):  \n"
                f"   `{', '.join(markers)}`\n"
                f"2. **Handle missing values**: rows with a missing marker value are removed, nothing is filled in. "
                f"**{removed}** row(s) removed.\n"
                f"3. **Standardise**: each marker is rescaled to mean 0 and standard deviation 1, so no marker dominates "
                f"just because of its units.")
    if ctx["outcome"] is not None:
        st.success(f"Outcome column `{OUTCOME}` found. It is **kept separate** and is never used as a clustering input. "
                   f"It is only used in Results to check the groups afterwards.")
    else:
        st.warning(ctx["outcome_note"])

    st.subheader("Missing values per marker (in the original file)")
    miss = raw[markers].isna().sum().rename("missing values").to_frame()
    miss["% of patients"] = (miss["missing values"] / len(raw) * 100).round(1)
    st.dataframe(miss, width="stretch")

    st.subheader("Marker summary")
    st.dataframe(clean[markers].describe().T.round(2), width="stretch")


def page_clustering(ctx):
    st.header("Clustering")
    if not data_ready(ctx):
        return
    X, clean, k = ctx["X"], ctx["clean"], ctx["k"]
    labels = kmeans_labels(X, k)
    groups = name_groups(labels)
    sil = silhouette_by_k(X)
    st.markdown(f"**K-Means** groups the patients into **{k} groups** using the standardised markers only "
                f"(change *k* in the sidebar). The outcome column is not used.")
    m = st.columns(3)
    m[0].metric("Groups (k)", k)
    m[1].metric("Patients clustered", len(clean))
    m[2].metric("Silhouette score", f"{sil[k]:.3f}")

    a, b = st.columns(2)
    with a:
        pca = PCA(2, random_state=0)
        emb = pca.fit_transform(X)
        ev = pca.explained_variance_ratio_
        fig = px.scatter(x=emb[:, 0], y=emb[:, 1], color=groups, title="PCA view of the groups",
                         category_orders={"color": sorted(set(groups))}, opacity=0.8,
                         labels=dict(x=f"PC1 ({ev[0]:.0%} of variance)", y=f"PC2 ({ev[1]:.0%} of variance)"))
        st.plotly_chart(style(fig, 420), width="stretch")
    with b:
        fig = px.line(x=sil.index, y=sil.values, markers=True, title="Silhouette score for different k",
                      labels=dict(x="number of groups (k)", y="silhouette score"))
        fig.add_vline(x=k, line_dash="dot", line_color="#F6AE2D", annotation_text="selected k")
        st.plotly_chart(style(fig, 420), width="stretch")
    st.caption(f"Best silhouette in this range: k = {sil.idxmax()}. Rule of thumb: above 0.5 = clear structure, "
               f"0.25 to 0.5 = reasonable, below 0.25 = weak. PCA only flattens the markers to 2 axes for viewing; "
               f"K-Means itself uses all markers.")
    sizes = pd.Series(groups).value_counts().sort_index().rename("patients").to_frame()
    sizes["share"] = (sizes["patients"] / len(clean)).map("{:.0%}".format)
    st.dataframe(sizes, width="stretch")


def page_results(ctx):
    st.header("Results")
    if not data_ready(ctx):
        return
    X, clean, markers, k, outcome = ctx["X"], ctx["clean"], ctx["markers"], ctx["k"], ctx["outcome"]
    labels = kmeans_labels(X, k)
    groups = name_groups(labels)
    sil = silhouette_by_k(X)[k]
    stab = stability(X, k)

    # baseline: age bands (needs an age column; outcome separation needs the outcome column)
    band = age_band_baseline(clean)
    band_ok = band is not None and band.notna().sum() > 0 and band.nunique() > 1
    band_sil = silhouette_score(X[band.notna().to_numpy()], band.dropna().astype(str)) if band_ok else None
    sep = outcome_separation(outcome, groups) if outcome is not None else None
    band_sep = outcome_separation(outcome[band.notna()], band.dropna().astype(str).to_numpy()) if (band_ok and outcome is not None) else None

    m = st.columns(4)
    m[0].metric("Silhouette score", f"{sil:.3f}")
    m[1].metric("Cluster stability (mean ARI)", f"{stab.mean():.2f}")
    m[2].metric("Outcome separation (K-Means)", f"{sep:.1%}" if sep is not None else "n/a")
    m[3].metric("Outcome separation (age bands)", f"{band_sep:.1%}" if band_sep is not None else "n/a")

    st.subheader("Marker signature of each group")
    z = pd.DataFrame(X, columns=[LABELS.get(c, c) for c in markers]).groupby(groups).mean()
    fig = px.imshow(z, aspect="auto", color_continuous_scale="RdBu_r", zmin=-2, zmax=2, text_auto=".2f",
                    labels=dict(color="z-score"), title="Average marker level per group (z-score: 0 = cohort average)")
    st.plotly_chart(style(fig, 80 + 60 * k), width="stretch")
    st.caption("Red = above the cohort average, blue = below. Read each row as the group's marker signature.")

    st.subheader("Outcome separation")
    if outcome is None:
        st.info(ctx["outcome_note"])
    else:
        rate = outcome.groupby(groups).agg(["mean", "count"]).reset_index()
        rate.columns = ["group", "rate", "patients"]
        fig = px.bar(rate, x="group", y="rate", text=rate["patients"].map("n = {}".format), color="group",
                     title=f"Share of patients with {OUTCOME} = 1, per group", labels=dict(rate="outcome rate", group=""))
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 360), width="stretch")
        st.caption("Outcomes are checked only after the grouping is done. These are observed rates in your data, "
                   "not predictions of disease progression.")

    st.subheader("Comparison with the age-band baseline")
    rows = [dict(method="K-Means on risk markers", groups=k, silhouette=round(sil, 3),
                 outcome_separation=None if sep is None else round(sep, 3))]
    if band_ok:
        rows.append(dict(method="Baseline: age bands (up to 45 / 46-55 / 56-65 / over 65)", groups=int(band.nunique()),
                         silhouette=round(band_sil, 3), outcome_separation=None if band_sep is None else round(band_sep, 3)))
        st.dataframe(pd.DataFrame(rows).set_index("method"), width="stretch")
        if sep is not None and band_sep is not None:
            word = "larger" if sep > band_sep else "not larger"
            st.caption(f"Outcome separation = highest minus lowest outcome rate across groups. Here the marker groups show a "
                       f"{word} spread ({sep:.1%}) than the age bands ({band_sep:.1%}).")
    else:
        st.dataframe(pd.DataFrame(rows).set_index("method"), width="stretch")
        st.info("The age-band baseline needs a numeric `age` column with different age bands in the data.")

    st.subheader("Cluster stability")
    st.markdown(f"K-Means was repeated on **{len(stab)} bootstrap resamples** of the patients. Agreement with the main grouping "
                f"(Adjusted Rand Index, 1 = identical): **mean {stab.mean():.2f}**, lowest {stab.min():.2f}, highest {stab.max():.2f}. "
                f"Values close to 1 mean the groups are stable.")

    out = clean.assign(risk_group=groups).sort_values("risk_group")
    st.download_button("Download patients with group labels (CSV)", out.to_csv(index=False), "patient_groups.csv", mime="text/csv")
    st.caption("Groups are statistical patterns in the markers, not diagnoses. Confirm with clinical assessment.")


PAGES = {"Overview": page_overview, "Dataset & Preprocessing": page_data, "Clustering": page_clustering, "Results": page_results}

# ------------------------------------------------------------------ sidebar + app flow
st.sidebar.title("OA Risk Screening")
choice = st.sidebar.radio("Navigate", list(PAGES))
k = st.sidebar.slider("Number of groups (k)", 2, 8, 4)
st.sidebar.divider()
raw, source = load_data()

ctx = dict(error="No dataset loaded yet. Upload your patient CSV in the sidebar, or save it as `dataset.csv` next to `app.py`. "
                 "It needs numeric marker columns, plus an optional `progressed` (0/1) outcome column.")
if raw is not None:
    options = [c for c in raw.select_dtypes("number").columns if c != OUTCOME]     # the outcome is never offered as an input
    markers = st.sidebar.multiselect("Marker columns used for clustering", options, default=default_markers(raw))
    st.sidebar.caption(f"Data: {source}")
    if len(markers) < 2:
        ctx = dict(error="Select at least 2 marker columns in the sidebar.")
    else:
        clean, X = prepare(raw, tuple(markers))
        if len(clean) < 30:
            ctx = dict(error=f"Only {len(clean)} patients remain after removing rows with missing markers. At least 30 are needed.")
        else:
            outcome, note = None, ""
            if OUTCOME in clean:
                o = pd.to_numeric(clean[OUTCOME], errors="coerce")
                if o.notna().any() and o.dropna().isin([0, 1]).all():
                    outcome = o
                else:
                    note = f"Column `{OUTCOME}` exists but is not a 0/1 column, so outcome checks are skipped."
            else:
                note = f"No `{OUTCOME}` column in the file, so outcome separation is not shown. Clustering is not affected."
            ctx = dict(error=None, raw=raw, clean=clean, X=X, markers=markers, k=k, source=source, outcome=outcome,
                       outcome_note=note)

PAGES[choice](ctx)

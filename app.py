
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
from datetime import datetime, timedelta
import io

st.set_page_config(
    page_title="Spider-Sense | Cyber Intelligence",
    page_icon="🕷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- STYLE --------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&display=swap');

    .stApp {
        background: radial-gradient(circle at 80% 10%, #10253a 0%, #07111d 35%, #03070c 100%);
        color: #e8f1f8;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #050b12, #091522);
        border-right: 1px solid #ef3340;
    }
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
    }
    .hero {
        padding: 22px 26px;
        border: 1px solid #ef3340;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(239,51,64,.12), rgba(0,0,0,.15));
        box-shadow: 0 0 30px rgba(239,51,64,.08);
        margin-bottom: 18px;
    }
    .hero h1 { color: #ff4655; margin: 0; letter-spacing: 2px; }
    .hero p { color: #a9bdca; margin: 7px 0 0; }
    .metric-card {
        background: rgba(10,25,39,.78);
        border: 1px solid #203b51;
        border-radius: 15px;
        padding: 18px;
        min-height: 110px;
    }
    .metric-title { color:#8aa4b8; font-size:13px; text-transform:uppercase; }
    .metric-value { font-size:30px; font-weight:800; margin-top:8px; }
    .red { color:#ff4655; }
    .green { color:#49e29a; }
    .orange { color:#ffb020; }
    .blue { color:#4db7ff; }
    .section {
        border: 1px solid #203b51;
        border-radius: 15px;
        padding: 15px;
        background: rgba(7,18,29,.62);
        margin-top: 15px;
    }
    .alert {
        border-left: 4px solid #ff4655;
        background: rgba(239,51,64,.08);
        padding: 14px 17px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .safe {
        border-left: 4px solid #49e29a;
        background: rgba(73,226,154,.07);
    }
    .small { color:#8aa4b8; font-size:12px; }
</style>
""", unsafe_allow_html=True)

# -------------------- DATA --------------------
@st.cache_data
def make_demo_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    start = datetime.now() - timedelta(hours=24)
    times = pd.date_range(start=start, periods=n, freq="8s")

    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    normal_traffic = 1500 + 650*np.sin((hour-7)*np.pi/12) + rng.normal(0, 180, n)
    requests = np.clip(normal_traffic, 100, None)
    failed = rng.poisson(10, n).astype(float)
    transfer = np.clip(requests * rng.uniform(.0015, .0035, n), .05, None)

    # Synthetic attack windows
    attack = ((times.hour == start.hour + 0) & (times.minute.between(0, 18))) if False else np.zeros(n, dtype=bool)
    centers = [int(n*0.47), int(n*0.79), int(n*0.95)]
    for c in centers:
        lo, hi = max(0, c-35), min(n, c+35)
        attack[lo:hi] = True

    requests[attack] *= rng.uniform(3.0, 7.0, attack.sum())
    failed[attack] += rng.poisson(250, attack.sum())
    transfer[attack] *= rng.uniform(3.0, 6.0, attack.sum())

    ips = np.array([
        "192.168.1.105", "185.220.101.5", "10.0.0.45", "172.16.254.1",
        "203.0.113.77", "198.51.100.23", "93.184.216.34", "8.8.8.8",
        "52.23.45.67", "104.18.32.12", "172.16.10.4", "45.33.12.88"
    ])
    src_ip = rng.choice(ips, n, p=[.15,.12,.10,.09,.08,.08,.07,.07,.06,.06,.06,.06])
    dst_ip = rng.choice(["10.0.0.5", "10.0.0.8", "10.0.0.9", "10.0.0.12"], n)

    df = pd.DataFrame({
        "timestamp": times,
        "source_ip": src_ip,
        "destination_ip": dst_ip,
        "requests": requests.round().astype(int),
        "failed_logins": failed.round().astype(int),
        "data_transfer_gb": transfer.round(3),
    })
    df["attack_simulated"] = attack
    return df

def detect_anomalies(df, contamination=0.025):
    feature_cols = ["requests", "failed_logins", "data_transfer_gb"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42
    )
    pred = model.fit_predict(X)
    score = -model.decision_function(X)
    result = df.copy()
    result["anomaly"] = pred == -1
    # Convert model score into a readable 0-100-ish score.
    result["anomaly_score"] = np.clip((score - np.percentile(score, 5)) /
                                      (np.percentile(score, 99) - np.percentile(score, 5) + 1e-9) * 100, 0, 100)
    result["risk"] = pd.cut(
        result["anomaly_score"],
        bins=[-1, 35, 65, 85, 101],
        labels=["Low", "Medium", "High", "Critical"]
    )
    return result

def style_fig(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c7d7e2",
        margin=dict(l=10,r=10,t=45,b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="rgba(100,130,150,.12)")
    fig.update_yaxes(gridcolor="rgba(100,130,150,.12)")
    return fig

if "data" not in st.session_state:
    st.session_state.data = make_demo_data()

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🕷️ SPIDER-SENSE")
    st.caption("DATA INTELLIGENCE SYSTEM")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Upload Data", "Anomaly Detection", "Investigation", "IP Analysis", "Risk Timeline", "About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.success("● Monitoring Active")
    st.success("● Model Loaded")
    st.caption(f"Last updated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
    st.markdown("""
    <div class="small">
    <br>Observe → Analyze → Connect → Predict → Act
    </div>
    """, unsafe_allow_html=True)

# -------------------- UPLOAD --------------------
if page == "Upload Data":
    st.markdown('<div class="hero"><h1>UPLOAD DATA</h1><p>Give Spider-Sense your own CSV and let it search for unusual behavior.</p></div>', unsafe_allow_html=True)

    st.info("Expected columns: timestamp, source_ip, destination_ip, requests, failed_logins, data_transfer_gb. Column names are matched flexibly.")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file:
        raw = pd.read_csv(file)
        rename = {}
        aliases = {
            "timestamp": ["timestamp","time","datetime","date"],
            "source_ip": ["source_ip","src_ip","ip","source"],
            "destination_ip": ["destination_ip","dst_ip","destination"],
            "requests": ["requests","request_count","traffic","connections"],
            "failed_logins": ["failed_logins","failed_login","failed_attempts","login_failures"],
            "data_transfer_gb": ["data_transfer_gb","data_transfer","transfer_gb","bytes_gb"]
        }
        lower = {c.lower().strip(): c for c in raw.columns}
        for target, names in aliases.items():
            for name in names:
                if name in lower:
                    rename[lower[name]] = target
                    break
        raw = raw.rename(columns=rename)
        needed = ["timestamp","source_ip","destination_ip","requests","failed_logins","data_transfer_gb"]
        missing = [c for c in needed if c not in raw.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
            for c in ["requests","failed_logins","data_transfer_gb"]:
                raw[c] = pd.to_numeric(raw[c], errors="coerce")
            raw = raw.dropna(subset=["timestamp","requests","failed_logins","data_transfer_gb"])
            raw["source_ip"] = raw["source_ip"].astype(str)
            raw["destination_ip"] = raw["destination_ip"].astype(str)
            st.session_state.data = raw
            st.success(f"Loaded {len(raw):,} records.")
            st.dataframe(raw.head(20), use_container_width=True)

    st.markdown("### Or use the built-in demo dataset")
    if st.button("Reset to Demo Data"):
        st.session_state.data = make_demo_data()
        st.rerun()

# -------------------- PROCESS --------------------
df = st.session_state.data
if page != "Upload Data":
    df = detect_anomalies(df)

# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    total = len(df)
    anomalies = int(df["anomaly"].sum())
    critical = int((df["risk"] == "Critical").sum())
    high = int((df["risk"] == "High").sum())
    risk_level = "CRITICAL" if critical else ("HIGH" if high else ("MEDIUM" if anomalies else "LOW"))
    risk_cls = "red" if risk_level in ["CRITICAL","HIGH"] else ("orange" if risk_level == "MEDIUM" else "green")

    st.markdown("""
    <div class="hero">
        <h1>🕷️ SPIDER-SENSE DASHBOARD</h1>
        <p>AI-Powered Cyber Threat Detection System</p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)
    cards = [
        ("TOTAL RECORDS", f"{total:,}", "blue", "Records analyzed"),
        ("ANOMALIES DETECTED", f"{anomalies:,}", "red", f"{anomalies/total*100:.2f}% of total"),
        ("RISK LEVEL", risk_level, risk_cls, "Take action" if anomalies else "No action needed"),
        ("MONITORING", "ACTIVE", "green", "Real-time analysis")
    ]
    for col, (title, value, cls, sub) in zip(cols, cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{title}</div>
                <div class="metric-value {cls}">{value}</div>
                <div class="small">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Traffic & Anomaly Behavior")
    a, b = st.columns(2)
    hourly = df.set_index("timestamp").resample("15min").agg(
        requests=("requests","sum"),
        anomalies=("anomaly","sum"),
        anomaly_score=("anomaly_score","max")
    ).reset_index()

    with a:
        fig = px.line(hourly, x="timestamp", y="requests", title="Traffic Over Time")
        fig.update_traces(line_width=2)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with b:
        fig = px.line(hourly, x="timestamp", y="anomaly_score", title="Anomaly Score Over Time")
        fig.add_hline(y=65, line_dash="dash", annotation_text="High-risk threshold")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    a, b = st.columns(2)
    with a:
        counts = df[df["anomaly"]]["risk"].value_counts().reindex(["Low","Medium","High","Critical"]).fillna(0).reset_index()
        counts.columns = ["risk","count"]
        fig = px.pie(counts, names="risk", values="count", hole=.55, title="Anomaly Risk Distribution")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with b:
        top = df[df["anomaly"]]["source_ip"].value_counts().head(10).sort_values().reset_index()
        top.columns = ["source_ip","count"]
        fig = px.bar(top, x="count", y="source_ip", orientation="h", title="Top Suspicious IPs")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    st.markdown("### Recent Anomalies")
    recent = df[df["anomaly"]].sort_values("timestamp", ascending=False).head(10)
    show = recent[["timestamp","source_ip","destination_ip","requests","failed_logins","data_transfer_gb","anomaly_score","risk"]]
    st.dataframe(show, use_container_width=True, hide_index=True)

    if anomalies:
        st.markdown(f"""
        <div class="alert">
        <b>🚨 Spider-Sense Alert:</b> {anomalies:,} unusual records were detected.
        The model found behavior that differs significantly from the normal pattern.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert safe"><b>🟢 System looks normal.</b> No significant anomalies detected.</div>', unsafe_allow_html=True)

# -------------------- ANOMALY DETECTION --------------------
elif page == "Anomaly Detection":
    st.markdown('<div class="hero"><h1>ANOMALY DETECTION</h1><p>Isolation Forest searches for behavior that does not look normal.</p></div>', unsafe_allow_html=True)
    contamination = st.slider("Expected anomaly proportion", 0.005, 0.10, 0.025, 0.005)
    df = detect_anomalies(st.session_state.data, contamination)

    fig = px.scatter(
        df.sample(min(5000, len(df)), random_state=42),
        x="requests", y="failed_logins",
        color="risk",
        size="data_transfer_gb",
        hover_data=["source_ip","timestamp","anomaly_score"],
        title="Behavior Map"
    )
    st.plotly_chart(style_fig(fig), use_container_width=True)

    st.download_button(
        "⬇️ Download analyzed CSV",
        df.to_csv(index=False).encode("utf-8"),
        "spider_sense_analyzed.csv",
        "text/csv"
    )
    st.dataframe(
        df[df["anomaly"]].sort_values("anomaly_score", ascending=False).head(100),
        use_container_width=True,
        hide_index=True
    )

# -------------------- INVESTIGATION --------------------
elif page == "Investigation":
    st.markdown('<div class="hero"><h1>🔍 INVESTIGATION</h1><p>Follow the clues behind a detected anomaly.</p></div>', unsafe_allow_html=True)

    anomalies = df[df["anomaly"]].sort_values("anomaly_score", ascending=False)
    if anomalies.empty:
        st.success("No anomalies to investigate.")
    else:
        selected_idx = st.selectbox(
            "Choose an anomaly",
            anomalies.index,
            format_func=lambda i: f"{df.loc[i,'timestamp']} | {df.loc[i,'source_ip']} | score {df.loc[i,'anomaly_score']:.1f}"
        )
        row = df.loc[selected_idx]

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Requests", f"{row.requests:,}")
        c2.metric("Failed Logins", f"{row.failed_logins:,}")
        c3.metric("Data Transfer", f"{row.data_transfer_gb:.2f} GB")
        c4.metric("Risk", str(row.risk))

        baseline = df[["requests","failed_logins","data_transfer_gb"]].median()
        comparison = pd.DataFrame({
            "Metric":["Requests","Failed Logins","Data Transfer (GB)"],
            "Selected Event":[row.requests,row.failed_logins,row.data_transfer_gb],
            "Normal Median":[baseline.requests,baseline.failed_logins,baseline.data_transfer_gb]
        })
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        reasons = []
        if row.requests > baseline.requests * 3:
            reasons.append("Traffic is more than 3× the normal median.")
        if row.failed_logins > baseline.failed_logins * 5:
            reasons.append("Repeated failed login attempts are unusually high.")
        if row.data_transfer_gb > baseline.data_transfer_gb * 3:
            reasons.append("Data transfer is far above the normal baseline.")

        st.markdown("### 🧩 Spider-Sense Reasoning")
        if reasons:
            for r in reasons:
                st.markdown(f'<div class="alert">🔎 {r}</div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="alert">
            <b>Possible interpretation:</b> the combination of high traffic, failed authentication,
            and unusual data movement may indicate brute-force activity, automated abuse, or
            possible data exfiltration. This is an alert for investigation, not proof of an attack.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("The event is statistically unusual, but the simple rule checks did not identify a strong explanation.")

# -------------------- IP ANALYSIS --------------------
elif page == "IP Analysis":
    st.markdown('<div class="hero"><h1>IP ANALYSIS</h1><p>Find which source addresses contribute most to suspicious behavior.</p></div>', unsafe_allow_html=True)

    ip = df.groupby("source_ip").agg(
        records=("source_ip","size"),
        anomalies=("anomaly","sum"),
        avg_score=("anomaly_score","mean"),
        failed_logins=("failed_logins","sum"),
        data_transfer_gb=("data_transfer_gb","sum")
    ).sort_values("anomalies", ascending=False).reset_index()

    fig = px.bar(ip.head(15), x="anomalies", y="source_ip", orientation="h",
                 hover_data=["records","avg_score","failed_logins","data_transfer_gb"],
                 title="Most Suspicious Source IPs")
    st.plotly_chart(style_fig(fig), use_container_width=True)
    st.dataframe(ip, use_container_width=True, hide_index=True)

# -------------------- RISK TIMELINE --------------------
elif page == "Risk Timeline":
    st.markdown('<div class="hero"><h1>RISK TIMELINE</h1><p>See when the environment becomes more dangerous.</p></div>', unsafe_allow_html=True)
    timeline = df.set_index("timestamp").resample("15min").agg(
        risk=("anomaly_score","max"),
        anomalies=("anomaly","sum"),
        requests=("requests","sum")
    ).reset_index()

    fig = px.area(timeline, x="timestamp", y="risk", title="Risk Score Over Time")
    fig.add_hrect(y0=0, y1=35, fillcolor="green", opacity=.08, line_width=0)
    fig.add_hrect(y0=35, y1=65, fillcolor="orange", opacity=.08, line_width=0)
    fig.add_hrect(y0=65, y1=85, fillcolor="red", opacity=.08, line_width=0)
    fig.add_hrect(y0=85, y1=100, fillcolor="red", opacity=.15, line_width=0)
    st.plotly_chart(style_fig(fig), use_container_width=True)

    heat = df.copy()
    heat["day"] = heat["timestamp"].dt.day_name()
    heat["hour"] = heat["timestamp"].dt.hour
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    heat = heat.groupby(["day","hour"])["anomaly_score"].mean().reset_index()
    heat["day"] = pd.Categorical(heat["day"], categories=order, ordered=True)
    pivot = heat.pivot(index="day", columns="hour", values="anomaly_score").fillna(0)
    fig = px.imshow(pivot, aspect="auto", title="Anomaly Heatmap (Day × Hour)")
    st.plotly_chart(style_fig(fig), use_container_width=True)

# -------------------- ABOUT --------------------
elif page == "About":
    st.markdown("""
    <div class="hero">
        <h1>🕷️ ABOUT SPIDER-SENSE</h1>
        <p>Observe → Analyze → Connect → Predict → Act</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### What is this?

    **Spider-Sense** is a learning project inspired by the idea of Spider-Man
    noticing tiny changes in his environment and reacting before a threat becomes obvious.

    In this project, the "spider-sense" is **anomaly detection**.

    The application:
    - analyzes behavioral data
    - learns what normal activity looks like
    - identifies unusual observations
    - assigns a risk level
    - helps investigate why an observation looks suspicious

    ### Technology
    **Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit**

    ### Important
    The demo data is synthetic. The system is intended for education and prototyping,
    not as a production security monitoring system.
    """)

st.caption("🕷️ Spider-Sense • Built with Streamlit • Educational cybersecurity/data-science project")

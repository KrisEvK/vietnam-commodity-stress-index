# -*- coding: utf-8 -*-
# SSI Pro Dashboard
# Chạy: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, f1_score

# ─── CONFIG ───────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SSI · Cà phê VN",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── GLOBAL STYLE ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
  html, body, [class*="css"] { font-family:'IBM Plex Sans',sans-serif; background:#0d1117; color:#e6edf3; }
  .stApp { background:#0d1117; }
  .kpi-card { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:16px 20px; text-align:center; }
  .kpi-label { font-size:11px; color:#8b949e; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:4px; }
  .kpi-value { font-family:'IBM Plex Mono',monospace; font-size:26px; font-weight:600; }
  .kpi-delta { font-size:12px; margin-top:4px; }
  .rec-box { border-radius:10px; padding:18px 22px; margin-top:6px; border-left:4px solid; line-height:1.7; font-size:14px; }
  .rec-green  { background:#0d1f0d; border-color:#3fb950; }
  .rec-yellow { background:#1f1a0d; border-color:#d29922; }
  .rec-red    { background:#1f0d0d; border-color:#f85149; }
  .pattern-card { background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; margin-bottom:8px; font-size:13px; }
  .pattern-date { color:#8b949e; font-size:11px; font-family:'IBM Plex Mono',monospace; }
  .section-header { font-size:12px; color:#8b949e; text-transform:uppercase; letter-spacing:1px; font-weight:600;
    margin:20px 0 10px 0; border-bottom:1px solid #21262d; padding-bottom:6px; }
  .stMarkdown hr { border-color:#21262d; }
  div[data-testid="stMetricValue"] { font-family:'IBM Plex Mono',monospace; }
  .stTabs [data-baseweb="tab-list"] { background:#161b22; border-radius:8px; padding:4px; gap:2px; }
  .stTabs [data-baseweb="tab"] { background:transparent; color:#8b949e; border-radius:6px; padding:6px 16px; font-size:13px; }
  .stTabs [aria-selected="true"] { background:#21262d !important; color:#e6edf3 !important; }
  section[data-testid="stSidebar"] { display:none; }
  div[role="radiogroup"] { display:flex; gap:6px; flex-wrap:wrap; }
  div[role="radiogroup"] label { background:#161b22; border:1px solid #30363d; border-radius:20px;
    padding:5px 16px; font-size:13px; color:#8b949e; cursor:pointer; transition:all 0.2s; }
  div[role="radiogroup"] label:has(input:checked) { background:#1f6feb; border-color:#1f6feb; color:#fff; }
  div[role="radiogroup"] input { display:none; }

  /* ── Ticker bar (Simplize style) ── */
  .ticker-wrap { overflow:hidden; background:#0d1117; border-bottom:1px solid #21262d;
    border-top:1px solid #21262d; padding:8px 0; margin-bottom:0; }
  .ticker-track { display:flex; gap:0; animation:ticker-scroll 38s linear infinite; width:max-content; }
  .ticker-track:hover { animation-play-state:paused; }
  @keyframes ticker-scroll { 0%{transform:translateX(0)} 100%{transform:translateX(-50%)} }
  .ticker-item { display:inline-flex; align-items:center; gap:10px; padding:0 32px;
    border-right:1px solid #21262d; white-space:nowrap; }
  .ticker-name { font-size:11px; color:#8b949e; font-weight:600; letter-spacing:0.5px; }
  .ticker-val  { font-family:'IBM Plex Mono',monospace; font-size:13px; color:#e6edf3; font-weight:600; }
  .ticker-up   { font-size:11px; color:#3fb950; font-family:'IBM Plex Mono',monospace; }
  .ticker-dn   { font-size:11px; color:#f85149; font-family:'IBM Plex Mono',monospace; }
  .ticker-nc   { font-size:11px; color:#8b949e; font-family:'IBM Plex Mono',monospace; }

  /* ── Regime badge (Simplize "Chu kỳ thị trường") ── */
  .regime-badge-wrap { display:flex; align-items:center; gap:12px; }
  .regime-badge { display:inline-flex; align-items:center; gap:6px;
    border-radius:20px; padding:5px 14px; font-size:13px; font-weight:700; letter-spacing:0.3px; }
  .rb-green  { background:#0d3320; color:#3fb950; border:1px solid #3fb950; }
  .rb-yellow { background:#2b1f05; color:#d29922; border:1px solid #d29922; }
  .rb-red    { background:#2b0a0a; color:#f85149; border:1px solid #f85149; }

  /* ── SSI Band chart annotation ── */
  .band-legend { display:flex; gap:14px; font-size:11px; color:#8b949e; margin-bottom:6px; }
  .band-dot    { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; }

  /* ── Top table (Simplize Top tăng/giảm) ── */
  .top-table { width:100%; border-collapse:collapse; font-size:13px; }
  .top-table th { color:#8b949e; font-size:10px; text-transform:uppercase; letter-spacing:0.6px;
    padding:6px 8px; border-bottom:1px solid #21262d; font-weight:600; }
  .top-table td { padding:7px 8px; border-bottom:1px solid #161b22; }
  .top-table tr:last-child td { border-bottom:none; }
  .top-table tr:hover td { background:#161b22; }
  .top-rank  { color:#555; font-family:'IBM Plex Mono',monospace; font-size:11px; }
  .top-name  { color:#e6edf3; font-weight:600; }
  .top-val   { font-family:'IBM Plex Mono',monospace; text-align:right; }
  .top-bar-wrap { width:70px; height:6px; background:#21262d; border-radius:3px; overflow:hidden; display:inline-block; vertical-align:middle; margin-left:6px; }
  .top-bar-fill { height:100%; border-radius:3px; }

</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
REGIME_NAME  = {0:"Bình thường", 1:"Căng thẳng vừa", 2:"Căng thẳng cao"}
REGIME_COLOR = {0:"#3fb950",    1:"#d29922",          2:"#f85149"}

A_MAT = np.array([
    [0.948, 0.000, 0.052],
    [0.011, 0.940, 0.049],
    [0.000, 0.095, 0.905]
])

EVENTS = [
    ("2008-09-01","2009-07-01","GFC 2008",      "rgba(248,81,73,0.08)"),
    ("2011-01-01","2012-12-01","Giá đỉnh 2011", "rgba(210,153,34,0.08)"),
    ("2015-08-01","2016-07-01","El Niño 2015",  "rgba(210,153,34,0.08)"),
    ("2020-02-01","2020-09-01","COVID-19",       "rgba(139,148,158,0.08)"),
    ("2021-10-01","2022-12-01","Lạm phát 2022", "rgba(248,81,73,0.08)"),
]

# ─── PLOTLY DARK HELPER ────────────────────
def dark_layout(**extra):
    """Trả về dict layout dark theme, merge với extra kwargs."""
    base = dict(
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font=dict(color="#8b949e", family="IBM Plex Sans"),
    )
    base.update(extra)
    return base

def dark_axes():
    return dict(gridcolor="#21262d", zerolinecolor="#21262d", tickfont=dict(size=11))

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600)  
def load_data():
    hmm = pd.read_csv("hmm_results.csv", index_col=0, parse_dates=True)
    dc  = pd.read_csv("data_clean.csv",  index_col=0, parse_dates=True)
    return hmm, dc

try:
    hmm, dc = load_data()
    ssi     = hmm["SSI"]
    regime  = hmm["regime"]
    post_s3 = hmm["P_S3"]
    DATA_OK = True
except Exception as e:
    DATA_OK = False
    st.error(f"⚠️ Không tải được dữ liệu: {e}")
    st.markdown("**Cần 2 file cùng thư mục:** `hmm_results.csv` · `data_clean.csv`")
    st.stop()

# ─── CSSI CONSTANTS + LOADER ──────────────────────────────────────────────────
CSSI_GROUPS  = ["Coffee","Energy","Metals","Agri_VN","Beverages"]
CSSI_COLORS  = {"Coffee":"#C17A2A","Energy":"#E05E3A","Metals":"#2E86AB",
                "Agri_VN":"#2E6B35","Beverages":"#7B5EA7"}
CSSI_WEIGHTS = {"Coffee":0.26,"Energy":0.38,"Metals":0.19,"Agri_VN":0.12,"Beverages":0.05}

@st.cache_data(ttl=600)
def load_cssi_data():
    r = pd.read_csv("cssi_results.csv",        index_col=0, parse_dates=True)
    g = pd.read_csv("cssi_regimes.csv",         index_col=0, parse_dates=True)
    m = pd.read_csv("cssi_model_results.csv",   index_col=0)
    c = pd.read_csv("cssi_granger_pvalues.csv", index_col=0)
    e = pd.read_csv("cssi_ews.csv",             index_col=0, parse_dates=True)
    k = pd.read_csv("cssi_concordance.csv",     index_col=0)
    v = pd.read_csv("cssi_vn_world_prices.csv", index_col=0, parse_dates=True)
    return r, g, m, c, e, k, v


# ─── REALTIME PRICE FETCH ─────────────────────────────────────────────────────
@st.cache_data(ttl=300) 
def fetch_realtime_prices():
    """
    Lấy giá realtime:
    - Robusta VNĐ: scrape giacaphe.com (nguồn nội địa chính xác nhất)
    - Arabica KC=F, VIX, Oil: Yahoo Finance
    """
    import urllib.request, re
    from datetime import datetime

    result = {}
    result["fetched_at"] = datetime.now().strftime("%H:%M %d/%m")

    # ── 1. GIÁ ROBUSTA NỘI ĐỊA từ giacaphe.com ──────────────────────────
    try:
        req  = urllib.request.Request(
            "https://giacaphe.com/",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                     "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"}
        )
        html = urllib.request.urlopen(req, timeout=8).read().decode("utf-8")

        # Tìm giá trung bình VNĐ/kg — pattern: số 5-6 chữ số trong tag giá
        patterns = [
            r'(\d{2,3}[.,]\d{3})\s*(?:đ|VNĐ|vnd)',   # 89,200 đ
            r'Trung b[iì]nh[^>]*>[\s]*(\d{2,3}[.,]\d{3})',  # Trung bình > 89,200
            r'"price"\s*:\s*"?(\d{5,6})"?',            # JSON price field
            r'(\d{2,3}[.,]\d{3})\s*/\s*kg',            # 89,200/kg
        ]
        vnd_price = None
        for pat in patterns:
            m = re.search(pat, html, re.IGNORECASE)
            if m:
                raw = m.group(1).replace(",", "").replace(".", "")
                val = int(raw)
                if 50000 < val < 200000:  # sanity check: giá hợp lý
                    vnd_price = val
                    break

        # Fallback: tìm tất cả số 5-6 chữ số và lấy giá trị hợp lý nhất
        if not vnd_price:
            nums = re.findall(r'\b(\d{2}[.,]\d{3})\b', html)
            for n in nums:
                v = int(n.replace(",","").replace(".",""))
                if 60000 < v < 150000:
                    vnd_price = v
                    break

        if vnd_price:
            result["robusta_vnd"]    = vnd_price
            result["robusta_source"] = "giacaphe.com"
            # Đổi sang USD/tonne dùng tỷ giá thực (lấy từ giacaphe luôn)
            usd_rate_m = re.search(r'USD.{0,10}?(\d{4,6})', html)
            usd_rate = 26111 
            if usd_rate_m:
                r_val = int(usd_rate_m.group(1))
                if 20000 < r_val < 35000:
                    usd_rate = r_val
            result["usd_vnd_rate"]    = usd_rate
            result["robusta_usd"]     = vnd_price * 1000 / usd_rate  # VNĐ/kg → USD/tonne
            result["robusta_ticker"]  = "giacaphe.com"
            result["robusta_chg"]     = 0.0   # chưa có dữ liệu hôm qua
            result["robusta_pct"]     = 0.0
            result["robusta_date"]    = datetime.now().strftime("%d/%m/%Y")
    except Exception as e:
        result["giacaphe_error"] = str(e)

    # ── 2. Thử Yahoo Finance RC=F / RB=F nếu giacaphe thất bại ──────────
    if "robusta_usd" not in result:
        try:
            import yfinance as yf
            for ticker in ["RC=F", "RB=F"]:
                try:
                    h = yf.Ticker(ticker).history(period="5d")
                    if not h.empty and float(h["Close"].iloc[-1]) > 0:
                        price = float(h["Close"].iloc[-1])
                        prev  = float(h["Close"].iloc[-2]) if len(h) >= 2 else price
                        result["robusta_usd"]    = price
                        result["robusta_chg"]    = price - prev
                        result["robusta_pct"]    = (price - prev) / prev * 100 if prev else 0
                        result["robusta_ticker"] = ticker
                        result["robusta_date"]   = h.index[-1].strftime("%d/%m/%Y")
                        result["robusta_source"] = "Yahoo Finance"
                        if "usd_vnd_rate" not in result:
                            result["usd_vnd_rate"] = 26111
                        result["robusta_vnd"] = price / 1000 * result["usd_vnd_rate"]
                        break
                except Exception:
                    continue
        except ImportError:
            pass

    # ── 3. Arabica (KC=F), VIX, Oil từ Yahoo Finance ─────────────────────
    try:
        import yfinance as yf

        kc_hist = yf.Ticker("KC=F").history(period="5d")
        if not kc_hist.empty:
            kc_usc = float(kc_hist["Close"].iloc[-1])
            kc_prv = float(kc_hist["Close"].iloc[-2]) if len(kc_hist) >= 2 else kc_usc
            result.update({
                "arabica_usc":    kc_usc,
                "arabica_usd_kg": kc_usc * 2.20462 / 100,
                "arabica_chg":    kc_usc - kc_prv,
                "arabica_pct":    (kc_usc - kc_prv) / kc_prv * 100 if kc_prv else 0,
                "arabica_date":   kc_hist.index[-1].strftime("%d/%m/%Y"),
            })

        vix_hist = yf.Ticker("^VIX").history(period="5d")
        if not vix_hist.empty:
            vn = float(vix_hist["Close"].iloc[-1])
            vp = float(vix_hist["Close"].iloc[-2]) if len(vix_hist) >= 2 else vn
            result.update({"vix_now": vn, "vix_chg": vn - vp,
                           "vix_pct": (vn - vp) / vp * 100 if vp else 0})

        oil_hist = yf.Ticker("CL=F").history(period="5d")
        if not oil_hist.empty:
            on = float(oil_hist["Close"].iloc[-1])
            op = float(oil_hist["Close"].iloc[-2]) if len(oil_hist) >= 2 else on
            result.update({"oil_now": on, "oil_chg": on - op,
                           "oil_pct": (on - op) / op * 100 if op else 0})
    except Exception:
        pass

    return result if result else None


@st.cache_data
def find_patterns(ssi_vals_tuple, regime_vals_tuple, _ssi_index, n_window=3, top_k=5):
    """Tìm top_k pattern lịch sử giống n_window tháng gần nhất. Cache kết quả để tránh re-compute.
    _ssi_index: leading underscore → Streamlit không hash DatetimeIndex (tránh UnhashableParamError).
    """
    vals   = np.array(ssi_vals_tuple)
    regs   = np.array(regime_vals_tuple)
    last_w = vals[-n_window:]
    n      = len(vals)
    matches = []
    for i in range(n - n_window - 1):
        w    = vals[i:i+n_window]
        dist = float(np.sqrt(np.mean((w - last_w)**2)))
        future_len  = min(12, n - (i + n_window))
        future_ssi  = vals[i+n_window : i+n_window+future_len].tolist()
        future_reg  = regs[i+n_window : i+n_window+future_len].tolist()
        matches.append({
            "date"        : _ssi_index[i],
            "dist"        : dist,
            "window_ssi"  : w.tolist(),
            "next_regime" : int(regs[i + n_window]),
            "next_ssi"    : float(vals[i + n_window]),
            "future_ssi"  : future_ssi,
            "future_reg"  : future_reg,
        })
    matches.sort(key=lambda x: x["dist"])
    return matches[:top_k]

def build_forward_forecast(matches, n_window, ssi_series, horizon=12):
    """
    Xây dựng dự báo forward 12 tháng từ cuối dataset (Dec 2024 → 2025+).
    Trả về DataFrame với cột: date, ssi_mean, ssi_low, ssi_high, regime_prob_s1/s2/s3, regime_pred
    """
    last_date = ssi_series.index[-1]

    dists   = [m["dist"] for m in matches]
    weights = np.array([1.0 / (d + 1e-6) for d in dists])
    weights = weights / weights.sum()

    rows = []
    for h in range(1, horizon + 1):
        future_date = last_date + pd.DateOffset(months=h)

        ssi_vals = []
        reg_vals = []
        w_vals   = []

        for m, w in zip(matches, weights):
            if h - 1 < len(m["future_ssi"]):
                ssi_vals.append(m["future_ssi"][h-1])
                reg_vals.append(m["future_reg"][h-1])
                w_vals.append(w)

        if not ssi_vals:
            break

        w_arr    = np.array(w_vals)
        w_arr    = w_arr / w_arr.sum()
        ssi_mean = float(np.average(ssi_vals, weights=w_arr))
        ssi_std  = float(np.sqrt(np.average((np.array(ssi_vals) - ssi_mean)**2, weights=w_arr)))

        # Xác suất từng regime
        rp = {0:0.0, 1:0.0, 2:0.0}
        for rv, wv in zip(reg_vals, w_arr):
            rp[rv] += wv

        # HMM transition bổ sung (trung bình với pattern)
        last_r = int(regime.iloc[-1])
        hmm_p  = np.linalg.matrix_power(A_MAT, h)[last_r]
        alpha  = 0.5  # weight cho HMM vs pattern
        for r_id in range(3):
            rp[r_id] = alpha * rp[r_id] + (1 - alpha) * hmm_p[r_id]

        pred_r = max(rp, key=rp.get)

        rows.append({
            "date"    : future_date,
            "ssi_mean": ssi_mean,
            "ssi_low" : max(0, ssi_mean - 1.5 * ssi_std),
            "ssi_high": min(1, ssi_mean + 1.5 * ssi_std),
            "p_s1"    : rp[0],
            "p_s2"    : rp[1],
            "p_s3"    : rp[2],
            "regime"  : pred_r,
        })

    return pd.DataFrame(rows).set_index("date")

def generate_recommendation(current_regime, pred_regime):
    level = max(current_regime, pred_regime)
    if level == 0:
        tone = "green"
        summary = "✅ Thị trường ổn định — Cơ hội tích lũy"
        recs = {
            "🌾 Nông dân": "Thị trường thuận lợi để đầu tư mở rộng, nâng cấp giống. Giá ổn định — có thể ký hợp đồng bán kỳ hạn dài.",
            "🏭 Xuất khẩu": "Điều kiện tốt để ký hợp đồng dài hạn 6–12 tháng. Không cần hedging khẩn cấp, tập trung mở rộng thị trường.",
            "📦 Nhà rang xay": "Nhập kho chiến lược khi giá tốt. Đàm phán hợp đồng cung cấp dài hạn với đối tác.",
        }
    elif level == 1:
        tone = "yellow"
        summary = "⚠️ Căng thẳng vừa — Theo dõi chặt, chuẩn bị phòng thủ"
        recs = {
            "🌾 Nông dân": "Theo dõi giá hàng tuần. Cân nhắc bán 30–50% sản lượng sớm để giảm rủi ro. Dự trữ đủ vốn lưu động.",
            "🏭 Xuất khẩu": "Hạn chế hợp đồng dài hạn không có phòng ngừa. Mua put options hoặc ký futures ≥30% khối lượng quý tới.",
            "📦 Nhà rang xay": "Giữ tồn kho ở mức trung bình. Nếu Arabica tăng >10% so với baseline, kích hoạt kế hoạch B.",
        }
    else:
        tone = "red"
        summary = "🚨 Căng thẳng cao — Kích hoạt phòng ngừa rủi ro ngay"
        recs = {
            "🌾 Nông dân": "Ưu tiên bán hàng hiện có — rủi ro giảm giá đột ngột cao. Không mở rộng đầu tư trong giai đoạn này.",
            "🏭 Xuất khẩu": "Hedging toàn bộ (≥70%) lô hàng chưa có đầu ra. Giữ thanh khoản cao. Đàm phán lại điều khoản hợp đồng.",
            "📦 Nhà rang xay": "Giảm tồn kho xuống mức tối thiểu. Kích hoạt nhà cung cấp dự phòng. Xem xét điều chỉnh giá bán lẻ.",
        }
    return tone, summary, recs

def estimate_realtime_ssi(prices, dc_series):
    """
    Ước tính SSI hôm nay từ giá realtime bằng cách:
    1. Lấy giá trị chuẩn hóa [0,1] của VIX và Oil hiện tại
    2. So sánh với distribution lịch sử để scale
    3. Dùng trọng số PCA 2 tầng: macro×70% + stu_inv×30%
    Trả về dict: ssi_est, macro_est, components, confidence
    """
    if not prices:
        return None
    try:
        components = {}
        available  = []

        # VIX realtime → chuẩn hóa bằng rolling stats lịch sử
        if prices.get("vix_now"):
            vix_now  = prices["vix_now"]
            vix_hist = dc_series["vix"]  # đã normalize [0,1]
            # Dùng percentile rank: VIX_now so với phân phối lịch sử
            # (VIX thực vs VIX thực lịch sử)
            # Lấy lại giá VIX gốc bằng cách nhân ngược: không có gốc
            # → dùng heuristic: VIX < 15 = low, 15-25 = mid, 25-40 = high, >40 = extreme
            if vix_now <= 15:
                vix_norm = 0.15
            elif vix_now <= 20:
                vix_norm = 0.25 + (vix_now - 15) / 5 * 0.15
            elif vix_now <= 30:
                vix_norm = 0.40 + (vix_now - 20) / 10 * 0.30
            elif vix_now <= 45:
                vix_norm = 0.70 + (vix_now - 30) / 15 * 0.25
            else:
                vix_norm = 0.95
            components["VIX"] = min(1.0, max(0.0, vix_norm))
            available.append("VIX")

        # Arabica volatility → dùng % change ngày hôm nay làm proxy
        if prices.get("arabica_pct") is not None:
            ara_pct = abs(prices["arabica_pct"])
            # Biến động ngày > 3% là cao, > 5% là rất cao
            ara_norm = min(1.0, ara_pct / 5.0 * 0.8)
            components["Vol_Arabica"] = ara_norm
            available.append("Vol_Arabica")

        # Oil % change
        if prices.get("oil_pct") is not None:
            oil_pct  = abs(prices["oil_pct"])
            oil_norm = min(1.0, oil_pct / 4.0 * 0.7)
            components["Oil_Vol"] = oil_norm
            available.append("Oil_Vol")

        if not available:
            return None

        # Macro score = weighted average của các chỉ số có dữ liệu
        w_map = {"VIX": 0.45, "Vol_Arabica": 0.35, "Oil_Vol": 0.20}
        w_total = sum(w_map[k] for k in available)
        macro_est = sum(components[k] * w_map[k] / w_total for k in available)

        stu_last = float(dc_series["stu_inv"].iloc[-1])

        # SSI = 70% macro + 30% supply
        ssi_est = 0.70 * macro_est + 0.30 * stu_last

        # Confidence: càng nhiều chỉ số realtime → càng tin cậy
        confidence = len(available) / 3.0  # max 3 indicators

        return {
            "ssi_est":    round(float(ssi_est), 3),
            "macro_est":  round(float(macro_est), 3),
            "stu_last":   round(float(stu_last), 3),
            "components": components,
            "confidence": confidence,
            "n_signals":  len(available),
            "available":  available,
        }
    except Exception:
        return None


    """Thêm vrect sự kiện lịch sử — gọi từ Trang 3 khi show_ev=True."""
    for s, e, lbl, clr in EVENTS:
        if rows is None:
            fig.add_vrect(x0=s, x1=e, fillcolor=clr, layer="below", line_width=0)
            fig.add_annotation(x=s, y=1.07, xref="x", yref="paper",
                               text=lbl, showarrow=False,
                               font=dict(size=9, color="#8b949e"), xanchor="left")
        else:
            for r_ in rows:
                fig.add_vrect(x0=s, x1=e, fillcolor=clr, layer="below", line_width=0, row=r_, col=1)



def build_ticker_bar(prices):
    """Tạo ticker bar cuộn ngang kiểu Simplize với 6 chỉ số thị trường."""
    ok = prices and isinstance(prices, dict)

    def item(name, val_str, pct, unit=""):
        if pct is None:
            cls = "ticker-nc"; arr = ""
        elif pct > 0:
            cls = "ticker-up"; arr = f"▲{abs(pct):.2f}%"
        elif pct < 0:
            cls = "ticker-dn"; arr = f"▼{abs(pct):.2f}%"
        else:
            cls = "ticker-nc"; arr = "–"
        return (
            f"<div class='ticker-item'>"
            f"<span class='ticker-name'>{name}</span>"
            f"<span class='ticker-val'>{val_str}{unit}</span>"
            f"<span class='{cls}'>{arr}</span>"
            f"</div>"
        )

    items_html = ""
    # Robusta
    if ok and prices.get("robusta_usd"):
        rv = prices["robusta_usd"]
        items_html += item("ROBUSTA", f"${rv:,.0f}", prices.get("robusta_pct"), "/T")
    else:
        items_html += item("ROBUSTA", "–", None)
    # Arabica
    if ok and prices.get("arabica_usc"):
        items_html += item("ARABICA", f"{prices['arabica_usc']:.1f}", prices.get("arabica_pct"), "¢/lb")
    else:
        items_html += item("ARABICA", "–", None)
    # VIX
    if ok and prices.get("vix_now"):
        items_html += item("VIX", f"{prices['vix_now']:.1f}", prices.get("vix_pct"))
    else:
        items_html += item("VIX", "–", None)
    # Oil
    if ok and prices.get("oil_now"):
        items_html += item("DẦU WTI", f"${prices['oil_now']:.1f}", prices.get("oil_pct"))
    else:
        items_html += item("DẦU WTI", "–", None)
    # SSI tháng gần nhất
    last_ssi_val = float(ssi.iloc[-1])
    last_reg_val  = int(regime.iloc[-1])
    ssi_arrow = "▲" if float(ssi.iloc[-1]) > float(ssi.iloc[-2]) else "▼"
    ssi_color = "ticker-up" if last_reg_val == 2 else "ticker-nc" if last_reg_val == 1 else "ticker-dn"
    items_html += (
        f"<div class='ticker-item'>"
        f"<span class='ticker-name'>SSI</span>"
        f"<span class='ticker-val'>{last_ssi_val:.3f}</span>"
        f"<span class='{ssi_color}'>{REGIME_NAME[last_reg_val]}</span>"
        f"</div>"
    )
    # USD/VNĐ
    if ok and prices.get("usd_vnd_rate"):
        items_html += item("USD/VNĐ", f"{prices['usd_vnd_rate']:,}", None)
    else:
        items_html += item("USD/VNĐ", "≈26,111", None)

    # Nhân đôi để cuộn vô hạn
    doubled = items_html * 2
    return (
        "<div class='ticker-wrap'>"
        f"<div class='ticker-track'>{doubled}</div>"
        "</div>"
    )

def ts_ms(dt):
    """Chuyển Timestamp → milliseconds an toàn trên mọi OS (tránh timezone bug Windows)."""
    return int(pd.Timestamp(dt).value // 10**6)

# ─── NAV ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex;align-items:center;gap:16px;padding:8px 0 16px 0;border-bottom:1px solid #21262d;margin-bottom:20px;'>
  <span style='font-family:monospace;font-size:18px;font-weight:700;color:#e6edf3;'>☕ SSI · Cà phê Việt Nam</span>
  <span style='font-size:11px;color:#3fb950;background:#0d1f0d;border:1px solid #3fb950;border-radius:4px;padding:2px 8px;font-weight:600;'>2006–2024 · Dự báo 2025–2026</span>
</div>
""", unsafe_allow_html=True)

# Ticker bar — fetch prices early for ticker
_ticker_prices = fetch_realtime_prices()
st.markdown(build_ticker_bar(_ticker_prices), unsafe_allow_html=True)
st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

page = st.radio("", [
    "📡 Thị trường hiện tại",
    "🔮 Dự báo & Khuyến nghị",
    "📈 Lịch sử & Regime",
    "🌐 CSSI 5 Nhóm",
], horizontal=True, label_visibility="collapsed")

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TRANG 1: THỊ TRƯỜNG HIỆN TẠI
# ══════════════════════════════════════════════════════════════════════════════
# ─── GLOBAL SSI DATA LOAD  ────────────────────────
try:
    cssi_res, cssi_reg, cssi_mr, cssi_gc, cssi_ews, cssi_cc, cssi_vn = load_cssi_data()
    CSSI_OK = True
except Exception:
    CSSI_OK = False
    cssi_res = cssi_reg = cssi_mr = cssi_gc = cssi_ews = cssi_cc = cssi_vn = None

if page == "📡 Thị trường hiện tại":

    # ── Tính sẵn các biến cơ bản ngay đầu trang ─────────────────────────
    last_r    = int(regime.iloc[-1])
    last_ssi  = float(ssi.iloc[-1])
    delta_ssi = float(ssi.iloc[-1] - ssi.iloc[-2])
    last_p3   = float(post_s3.iloc[-1])
    last_date = ssi.index[-1].strftime("%B %Y")
    r_color   = REGIME_COLOR[last_r]


    # ── REGIME BADGE kiểu Simplize "Chu kỳ thị trường" ──────────────────
    _regime_labels = {0: "🟢 Tích lũy", 1: "🟡 Theo dõi", 2: "🔴 Căng thẳng"}
    _regime_descs  = {
        0: "Thị trường ổn định, có thể tích lũy và mở rộng hợp đồng dài hạn.",
        1: "Xuất hiện áp lực, theo dõi chặt. Giảm thiểu rủi ro dần.",
        2: "Căng thẳng hệ thống cao. Kích hoạt hedging, hạn chế đầu tư mới.",
    }
    _rb_cls = {0:"rb-green", 1:"rb-yellow", 2:"rb-red"}
    _cycle_label = _regime_labels[last_r]
    _cycle_cls   = _rb_cls[last_r]
    _cycle_desc  = _regime_descs[last_r]

    # Duration hiện tại
    _run = 0
    for _rv in reversed(regime.values):
        if int(_rv) == last_r: _run += 1
        else: break

    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:16px;margin-bottom:14px;flex-wrap:wrap;'>
      <div>
        <div style='font-size:10px;color:#555;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:4px;'>
          Chu kỳ thị trường hiện tại
        </div>
        <div class='regime-badge {_cycle_cls}'>{_cycle_label}</div>
      </div>
      <div style='font-size:10px;color:#555;'>Đã duy trì</div>
      <div style='font-family:monospace;font-size:22px;font-weight:700;color:{r_color};'>{_run}<span style='font-size:13px;color:#8b949e;'> tháng</span></div>
      <div style='flex:1;font-size:12px;color:#8b949e;border-left:1px solid #21262d;padding-left:14px;'>
        {_cycle_desc}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── GIÁ REALTIME ─────────────────────────────────────────────────────
    col_rt_hdr, col_rt_btn = st.columns([4, 1])
    with col_rt_hdr:
        st.markdown("<div class='section-header'>🟢 Giá thị trường thực tế — Cập nhật mỗi 5 phút</div>", unsafe_allow_html=True)
    with col_rt_btn:
        if st.button("🔄 Làm mới", key="refresh_prices", help="Xóa cache và tải giá mới"):
            fetch_realtime_prices.clear()
            load_data.clear()
            st.rerun()

    prices = fetch_realtime_prices()

    # Luôn hiển thị 5 card: 4 giá realtime + 1 VNĐ ước tính
    pc1, pc2, pc3, pc4, pc5 = st.columns(5)
    ok = prices and "error" not in prices

    def price_card(col, label, val_str, delta_str, delta_clr, sub_str=""):
        col.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>{label}</div>
          <div class='kpi-value' style='color:#e6edf3;font-size:19px;'>{val_str}</div>
          <div class='kpi-delta' style='color:{delta_clr};font-size:12px;'>{delta_str}</div>
          <div style='font-size:10px;color:#555;margin-top:3px;'>{sub_str}</div>
        </div>""", unsafe_allow_html=True)

    def offline_card(col, label):
        col.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>{label}</div>
          <div style='color:#d29922;font-size:13px;'>⚠️ Offline</div>
          <div style='font-size:10px;color:#555;'>Cài: pip install yfinance</div>
        </div>""", unsafe_allow_html=True)

    # Robusta — ưu tiên VNĐ nội địa từ giacaphe.com
    if ok and (prices.get("robusta_vnd") or prices.get("robusta_usd")):
        rob_vnd    = prices.get("robusta_vnd", 0)
        rob_usd    = prices.get("robusta_usd", 0)
        rchg       = prices.get("robusta_chg", 0)
        rpct       = prices.get("robusta_pct", 0)
        rsource    = prices.get("robusta_source", "Yahoo")
        rob_ticker = prices.get("robusta_ticker", "RC=F")
        rclr       = "#f85149" if rchg > 0 else "#3fb950" if rchg < 0 else "#8b949e"
        rarr       = "▲" if rchg > 0 else "▼" if rchg < 0 else "–"
        # Hiển thị VNĐ nếu có, USD nếu không
        if rob_vnd:
            main_val = f"{rob_vnd:,.0f} đ/kg"
            sub_val  = f"≈ ${rob_usd:,.0f}/T · {rsource}"
        else:
            main_val = f"${rob_usd:,.0f}/T"
            sub_val  = rsource
        chg_str = f"{rarr} {abs(rpct):.1f}%" if rpct != 0 else "Giá hôm nay"
        price_card(pc1, f"☕ ROBUSTA ({rob_ticker})", main_val,
                   chg_str, rclr,
                   f"{sub_val} · {prices.get('fetched_at','')}")
        # Card VNĐ/kg — nếu đã hiện ở card 1 thì card 5 hiện theo tỉnh
        usd_rate = prices.get("usd_vnd_rate", 26111)
        price_card(pc5, "TỶ GIÁ USD/VNĐ", f"{usd_rate:,}", "", "#8b949e",
                   "Nguồn: giacaphe.com")
    else:
        offline_card(pc1, "☕ ROBUSTA (RC=F)")
        price_card(pc5, "ROBUSTA ~VNĐ/kg", "N/A", "", "#8b949e")

    # Arabica
    if ok and prices.get("arabica_usc"):
        ara  = prices["arabica_usc"]; achg = prices["arabica_chg"]; apct = prices["arabica_pct"]
        aclr = "#f85149" if achg >= 0 else "#3fb950"; aarr = "▲" if achg >= 0 else "▼"
        price_card(pc2, "🫘 ARABICA (KC=F)", f"{ara:.1f}¢/lb",
                   f"{aarr} {abs(achg):.1f}¢ ({apct:+.1f}%)", aclr,
                   f"≈ ${prices.get('arabica_usd_kg',0):.2f}/kg")
    else:
        offline_card(pc2, "🫘 ARABICA (KC=F)")

    # VIX
    if ok and prices.get("vix_now"):
        vn = prices["vix_now"]; vchg = prices["vix_chg"]
        vclr = "#f85149" if vchg >= 0 else "#3fb950"; varr = "▲" if vchg >= 0 else "▼"
        vlv  = "🔴 Cao" if vn > 30 else "🟡 Vừa" if vn > 20 else "🟢 Thấp"
        price_card(pc3, "😱 VIX INDEX", f"{vn:.1f}",
                   f"{varr} {abs(vchg):.2f} · {vlv}", vclr,
                   f"VIX chuẩn hóa SSI: {float(dc['vix'].iloc[-1]):.2f}")
    else:
        offline_card(pc3, "😱 VIX INDEX")

    # Oil
    if ok and prices.get("oil_now"):
        on = prices["oil_now"]; ochg = prices["oil_chg"]
        oclr = "#f85149" if ochg >= 0 else "#3fb950"; oarr = "▲" if ochg >= 0 else "▼"
        price_card(pc4, "🛢️ DẦU WTI (CL=F)", f"${on:.1f}",
                   f"{oarr} ${abs(ochg):.2f} ({prices['oil_pct']:+.1f}%)", oclr,
                   "Tác động: logistics + phân bón")
    else:
        offline_card(pc4, "🛢️ DẦU WTI (CL=F)")

    # Info note + links
    rob_val = prices.get("robusta_usd") if ok else None
    note_ssi = f"SSI mô hình: {float(ssi.iloc[-1]):.3f} ({REGIME_NAME[int(regime.iloc[-1])]})"
    if rob_val:
        note_price = f"Robusta ${rob_val:,.0f}/T — " + ("🔴 Rất cao, áp lực cung" if rob_val>5000
                     else "🟡 Cao, theo dõi" if rob_val>4000
                     else "🟢 Bình thường" if rob_val>2500 else "🔵 Thấp, cẩn thận")
    else:
        note_price = "Giá realtime không khả dụng — kiểm tra kết nối internet"
    st.markdown(f"""
    <div style='font-size:11px;color:#555;text-align:right;margin-top:4px;'>
      {note_price} · {note_ssi} ·
      Giá nội địa chi tiết:
      <a href='https://giacaphe.com' target='_blank' style='color:#4d9de0;'>giacaphe.com</a>
      <a href='https://finance.yahoo.com/quote/RC=F' target='_blank' style='color:#4d9de0;'>Yahoo Finance RC=F</a>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown("---")

    # ── TÍNH SSI ƯỚC TÍNH HÔM NAY từ giá realtime ────────────────────────
    rt_ssi = estimate_realtime_ssi(prices if ok else None, dc)

    from datetime import date
    today_str = date.today().strftime("%d/%m/%Y")

    if rt_ssi:
        # Dùng SSI realtime làm giá trị chính
        display_ssi   = rt_ssi["ssi_est"]
        display_label = f"SSI Ước tính · {today_str}"
        # Phân loại regime từ SSI ước tính
        if display_ssi >= 0.65:
            display_r = 2
        elif display_ssi >= 0.40:
            display_r = 1
        else:
            display_r = 0
        display_color  = REGIME_COLOR[display_r]
        display_regime = REGIME_NAME[display_r]
        delta_val      = display_ssi - last_ssi  # so với Dec 2024
        conf_pct       = rt_ssi["confidence"]
        is_realtime    = True
    else:
        # Fallback về HMM Dec 2024
        display_ssi    = last_ssi
        display_label  = f"SSI Mô hình · {last_date} (Dec 2024)"
        display_r      = last_r
        display_color  = r_color
        display_regime = REGIME_NAME[last_r]
        delta_val      = delta_ssi
        conf_pct       = 0
        is_realtime    = False

    col_info, col_gauge = st.columns([1.4, 1])

    with col_info:
        if is_realtime:
            st.markdown(f"""
            <div style='margin-bottom:4px;'>
              <span style='font-size:12px;color:#3fb950;text-transform:uppercase;letter-spacing:1px;'>
                🟢 REALTIME · {today_str} · Từ VIX + Arabica + Oil ({rt_ssi["n_signals"]}/3 tín hiệu)
              </span>
            </div>
            <div style='font-size:48px;font-weight:700;font-family:monospace;color:{display_color};line-height:1.1;'>
              {display_ssi:.3f}
            </div>
            <div style='font-size:16px;font-weight:600;color:{display_color};margin-top:4px;'>{display_regime}</div>
            <div style='font-size:13px;color:#8b949e;margin-top:2px;'>
              So với Dec 2024 (SSI={last_ssi:.3f}):
              <span style='color:{"#f85149" if delta_val>0 else "#3fb950"};font-family:monospace;'>
                {"+" if delta_val>0 else ""}{delta_val:.3f}
              </span>
            </div>
            <div style='margin-top:8px;font-size:12px;background:#0a1f0a;border:1px solid #3fb950;
              border-radius:6px;padding:8px 14px;line-height:1.7;'>
              <b style='color:#3fb950;'>SSI ước tính hôm nay</b> (độ tin cậy {conf_pct:.0%}):<br>
              <span style='color:#8b949e;'>Macro: VIX={rt_ssi["components"].get("VIX",0):.2f}
              {("· Vol_Ara=" + str(round(rt_ssi["components"].get("Vol_Arabica",0),2))) if "Vol_Arabica" in rt_ssi["components"] else ""}
              {("· Oil=" + str(round(rt_ssi["components"].get("Oil_Vol",0),2))) if "Oil_Vol" in rt_ssi["components"] else ""}
              → macro={rt_ssi["macro_est"]:.3f}</span><br>
              <span style='color:#8b949e;'>Supply (stu_inv Dec 2024): {rt_ssi["stu_last"]:.3f} — chưa có realtime</span><br>
              <span style='color:#555;font-size:10px;'>⚠️ Đây là ước tính từ 3 chỉ số realtime, không phải SSI chính thức từ notebook</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style='margin-bottom:4px;'>
              <span style='font-size:12px;color:#8b949e;text-transform:uppercase;letter-spacing:1px;'>
                Dữ liệu mô hình cuối · {last_date} · Giá realtime không khả dụng
              </span>
            </div>
            <div style='font-size:48px;font-weight:700;font-family:monospace;color:{display_color};line-height:1.1;'>
              {display_ssi:.3f}
            </div>
            <div style='font-size:16px;font-weight:600;color:{display_color};margin-top:4px;'>{display_regime}</div>
            <div style='margin-top:8px;font-size:11px;background:#1a1200;border:1px solid #d29922;
              border-radius:6px;padding:8px 14px;color:#d29922;'>
              ⚠️ Cần kết nối internet + pip install yfinance để xem SSI ước tính hôm nay
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        # KPI row — dùng giá trị realtime nếu có, fallback HMM
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            p3_display = 1.0 if display_ssi >= 0.65 else 0.5 if display_ssi >= 0.55 else float(last_p3)
            p3_label   = "P(S3) Ước tính" if is_realtime else "P(Stress cao)"
            st.markdown(f"""<div class='kpi-card'>
              <div class='kpi-label'>{p3_label}</div>
              <div class='kpi-value' style='color:#f85149;font-size:22px;'>{p3_display:.1%}</div>
              {"<div style='font-size:10px;color:#555;'>Realtime</div>" if is_realtime else ""}
            </div>""", unsafe_allow_html=True)
        with k2:
            if is_realtime:
                macro_display = rt_ssi["macro_est"]
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-label'>Macro Score Hôm Nay</div>
                  <div class='kpi-value' style='color:#d29922;font-size:22px;'>{macro_display:.3f}</div>
                  <div style='font-size:10px;color:#555;'>VIX+Oil+Arabica</div>
                </div>""", unsafe_allow_html=True)
            else:
                p_s2 = float(hmm["P_S2"].iloc[-1])
                st.markdown(f"""<div class='kpi-card'>
                  <div class='kpi-label'>P(Căng vừa) Dec 2024</div>
                  <div class='kpi-value' style='color:#d29922;font-size:22px;'>{p_s2:.1%}</div>
                </div>""", unsafe_allow_html=True)
        with k3:
            n_s3 = int((regime == 2).sum())
            st.markdown(f"""<div class='kpi-card'>
              <div class='kpi-label'>Tháng S3 lịch sử</div>
              <div class='kpi-value' style='color:#8b949e;font-size:22px;'>{n_s3}/{len(regime)}</div>
            </div>""", unsafe_allow_html=True)
        with k4:
            p1m = float(np.linalg.matrix_power(A_MAT, 1)[display_r, 2])
            st.markdown(f"""<div class='kpi-card'>
              <div class='kpi-label'>P(S3) HMM 1t tới</div>
              <div class='kpi-value' style='color:#d29922;font-size:22px;'>{p1m:.1%}</div>
              <div style='font-size:10px;color:#555;'>Từ regime {REGIME_NAME[display_r].split()[0]}</div>
            </div>""", unsafe_allow_html=True)

    with col_gauge:
        gauge_title = f"SSI Hôm Nay · {today_str}" if is_realtime else f"SSI Mô hình · {last_date}"
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=display_ssi,
            delta={"reference": last_ssi, "valueformat":".3f",
                   "increasing":{"color":"#f85149"}, "decreasing":{"color":"#3fb950"}},
            number={"font":{"family":"IBM Plex Mono","size":36,"color":display_color}, "valueformat":".3f"},
            gauge={
                "axis":{"range":[0,1],"tickwidth":1,"tickcolor":"#30363d",
                        "tickvals":[0,0.2,0.4,0.6,0.8,1.0],
                        "tickfont":{"size":10,"color":"#8b949e"}},
                "bar":{"color":display_color,"thickness":0.25},
                "bgcolor":"#161b22","borderwidth":1,"bordercolor":"#30363d",
                "steps":[
                    {"range":[0,0.4],   "color":"#0d1f0d"},
                    {"range":[0.4,0.65],"color":"#1f1a0d"},
                    {"range":[0.65,1.0],"color":"#1f0d0d"},
                ],
                "threshold":{"line":{"color":"#f85149","width":2},"thickness":0.8,"value":0.65}
            },
            title={"text": gauge_title, "font":{"size":11,"color":"#8b949e"}},
        ))
        fig_g.update_layout(
            height=260, margin=dict(t=30,b=0,l=30,r=30),
            **dark_layout()
        )
        st.plotly_chart(fig_g, use_container_width=True)

    # ── Chart 24 tháng ────────────────────────────────────────────────────
    recent_start = ssi.iloc[-24:].index[0].strftime("%Y")
    recent_end   = today_str  
    st.markdown(f"<div class='section-header'>Diễn biến 24 tháng gần nhất ({recent_start}–{recent_end})</div>", unsafe_allow_html=True)

    ssi_r  = ssi.iloc[-24:]
    reg_r  = regime.iloc[-24:]
    post_r = post_s3.iloc[-24:]

    # Tạo điểm realtime hôm nay để thêm vào cuối chart
    today_ts = pd.Timestamp(date.today())
    has_rt   = rt_ssi is not None

    fig_r = make_subplots(rows=2, cols=1, shared_xaxes=True,
                          row_heights=[0.65, 0.35], vertical_spacing=0.04,
                          subplot_titles=["SSI theo trạng thái (● lịch sử  ★ hôm nay)",
                                          "P(Stress cao) mỗi tháng"])
    for r_id, clr in REGIME_COLOR.items():
        m = reg_r == r_id
        if m.sum() == 0: continue
        fig_r.add_trace(go.Scatter(
            x=ssi_r.index[m], y=ssi_r[m], mode="markers",
            marker=dict(color=clr, size=8, opacity=0.9),
            name=REGIME_NAME[r_id], legendgroup=str(r_id),
        ), row=1, col=1)

    # Đường nối lịch sử
    fig_r.add_trace(go.Scatter(
        x=ssi_r.index, y=ssi_r, mode="lines",
        line=dict(color="#4d9de0", width=2), showlegend=False, opacity=0.6,
    ), row=1, col=1)

    # ── Nếu có SSI realtime → vẽ đường nối từ Dec 2024 đến hôm nay ──
    if has_rt:
        rt_val   = rt_ssi["ssi_est"]
        rt_color = REGIME_COLOR[display_r]
        # Đường nét đứt nối Dec 2024 → hôm nay
        fig_r.add_trace(go.Scatter(
            x=[ssi_r.index[-1], today_ts],
            y=[float(ssi_r.iloc[-1]), rt_val],
            mode="lines",
            line=dict(color=rt_color, width=2, dash="dot"),
            showlegend=False, opacity=0.7,
        ), row=1, col=1)
        # Điểm ngôi sao ★ hôm nay
        fig_r.add_trace(go.Scatter(
            x=[today_ts], y=[rt_val],
            mode="markers+text",
            marker=dict(color=rt_color, size=16, symbol="star",
                        line=dict(color="#fff", width=1.5)),
            text=[f"★ {today_str}<br>SSI≈{rt_val:.3f}"],
            textposition="top right",
            textfont=dict(color=rt_color, size=10),
            name=f"Hôm nay (ước tính) · {rt_ssi['n_signals']}/3 tín hiệu",
            legendgroup="rt",
        ), row=1, col=1)
        # P(S3) ước tính hôm nay
        p3_rt = 1.0 if rt_val >= 0.65 else 0.3 if rt_val >= 0.55 else 0.05
        fig_r.add_trace(go.Bar(
            x=[today_ts], y=[p3_rt],
            marker_color=rt_color, opacity=0.7,
            name="P(S3) hôm nay", showlegend=False,
            width=25 * 24 * 3600 * 1000,
        ), row=2, col=1)

    bar_colors = ["#f85149" if v>0.5 else "#d29922" if v>0.2 else "#3fb950" for v in post_r]
    fig_r.add_trace(go.Bar(
        x=post_r.index, y=post_r, marker_color=bar_colors, name="P(S3)", opacity=0.85,
    ), row=2, col=1)
    fig_r.add_hline(y=0.65, line_dash="dash", line_color="#f85149", opacity=0.4, row=1, col=1)
    fig_r.add_hline(y=0.40, line_dash="dash", line_color="#d29922", opacity=0.4, row=1, col=1)
    fig_r.add_hline(y=0.5,  line_dash="dot",  line_color="#f85149", opacity=0.35, row=2, col=1)
    fig_r.update_layout(
        height=400, hovermode="x unified",
        legend=dict(orientation="h", y=-0.08, font=dict(size=11)),
        margin=dict(t=30, b=0),
        **dark_layout()
    )
    fig_r.update_yaxes(title_text="SSI",   row=1, col=1, range=[-0.02,1.05], **dark_axes())
    fig_r.update_yaxes(title_text="P(S3)", row=2, col=1, range=[0,1.05], tickformat=".0%", **dark_axes())
    fig_r.update_xaxes(**dark_axes())
    # Events trên 24-tháng chart
    for _ev_s, _ev_e, _ev_n, _ev_c in EVENTS:
        # Chỉ show events nằm trong range 24 tháng
        _ev_ts = pd.Timestamp(_ev_s)
        _ev_te = pd.Timestamp(_ev_e)
        if _ev_te >= ssi_r.index[0]:
            fig_r.add_vrect(x0=max(_ev_ts, ssi_r.index[0]), x1=min(_ev_te, pd.Timestamp("2025-12-31")),
                fillcolor=_ev_c, layer="below", line_width=0, row=1, col=1)
            if _ev_ts >= ssi_r.index[0]:
                fig_r.add_annotation(x=_ev_ts, y=1.0, xref="x", yref="paper",
                    text=_ev_n, showarrow=False, font=dict(size=9,color="#8b949e"),
                    xanchor="left", yanchor="bottom", row=1, col=1)

    st.plotly_chart(fig_r, use_container_width=True)

    # ── Component bars ────────────────────────────────────────────────────
    st.markdown(f"<div class='section-header'>Chỉ số thành phần tháng {last_date}</div>", unsafe_allow_html=True)

    comp_labels = {
        "vix":         "VIX (Sợ hãi toàn cầu)",
        "oil_vol_qoq": "Biến động dầu mỏ",
        "bdi_vol_qoq": "Biến động cước tàu",
        "vol_arabica": "Biến động Arabica",
        "macro_score": "Điểm Macro tổng hợp",
        "stu_inv":     "Căng thẳng tồn kho",
    }
    dc_last    = dc.iloc[-1]
    valid_comp = [c for c in comp_labels if c in dc_last.index]

    fig_comp = go.Figure()
    for c in valid_comp:
        v   = float(dc_last[c])
        clr = "#f85149" if v>0.65 else "#d29922" if v>0.40 else "#3fb950"
        fig_comp.add_trace(go.Bar(
            x=[comp_labels[c]], y=[v],
            marker_color=clr, opacity=0.85,
            text=[f"{v:.2f}"], textposition="outside",
            textfont=dict(color=clr, family="IBM Plex Mono", size=12),
            showlegend=False,
        ))
    fig_comp.add_hline(y=0.65, line_dash="dash", line_color="#f85149", opacity=0.45,
                       annotation_text="Nguy hiểm", annotation_position="top right",
                       annotation_font=dict(color="#f85149",size=10))
    fig_comp.add_hline(y=0.40, line_dash="dash", line_color="#d29922", opacity=0.45,
                       annotation_text="Theo dõi", annotation_position="top right",
                       annotation_font=dict(color="#d29922",size=10))
    fig_comp.update_layout(
        height=260,
        yaxis=dict(range=[0,1.2], tickformat=".0%", **dark_axes()),
        xaxis=dict(**dark_axes()),
        margin=dict(t=10,b=0),
        **dark_layout()
    )
    st.plotly_chart(fig_comp, use_container_width=True)


    # ── SSI vs Historical Band (P/E Simplize style) ───────────────────────
    st.markdown("<div class='section-header'>📊 SSI vs Band lịch sử — Vùng bình thường ±1σ</div>", unsafe_allow_html=True)

    ssi_mu  = float(ssi.mean())
    ssi_s1  = float(ssi.std())
    ssi_hi  = min(1.0, ssi_mu + ssi_s1)
    ssi_lo  = max(0.0, ssi_mu - ssi_s1)
    ssi_hi2 = min(1.0, ssi_mu + 2*ssi_s1)
    ssi_lo2 = max(0.0, ssi_mu - 2*ssi_s1)

    fig_band = go.Figure()

    # Band ±2σ (nhạt)
    fig_band.add_trace(go.Scatter(
        x=ssi.index.tolist() + ssi.index.tolist()[::-1],
        y=[ssi_hi2]*len(ssi) + [ssi_lo2]*len(ssi),
        fill="toself", fillcolor="rgba(77,157,224,0.05)",
        line=dict(width=0), showlegend=True, name="±2σ (ngoài thường)")
    )
    # Band ±1σ (đậm hơn)
    fig_band.add_trace(go.Scatter(
        x=ssi.index.tolist() + ssi.index.tolist()[::-1],
        y=[ssi_hi]*len(ssi) + [ssi_lo]*len(ssi),
        fill="toself", fillcolor="rgba(77,157,224,0.13)",
        line=dict(width=0), showlegend=True, name="±1σ (bình thường 68%)")
    )
    # Trung bình lịch sử
    fig_band.add_hline(y=ssi_mu, line_dash="dot", line_color="#4d9de0", opacity=0.6,
                       annotation_text=f"TB lịch sử {ssi_mu:.3f}",
                       annotation_font=dict(color="#4d9de0", size=10),
                       annotation_position="right")
    # SSI line chính — đổi màu theo regime
    shown_b = set()
    for t in range(len(ssi)-1):
        r = int(regime.iloc[t])
        fig_band.add_trace(go.Scatter(
            x=[ssi.index[t], ssi.index[t+1]],
            y=[ssi.iloc[t],  ssi.iloc[t+1]],
            mode="lines", line=dict(color=REGIME_COLOR[r], width=2.2),
            name=REGIME_NAME[r], legendgroup=str(r), showlegend=(r not in shown_b),
        ))
        shown_b.add(r)
    # Điểm hiện tại
    fig_band.add_trace(go.Scatter(
        x=[ssi.index[-1]], y=[float(ssi.iloc[-1])],
        mode="markers",
        marker=dict(color=REGIME_COLOR[int(regime.iloc[-1])], size=10,
                    line=dict(color="#e6edf3", width=2)),
        showlegend=False,
        hovertemplate=f"Tháng mới nhất<br>SSI={float(ssi.iloc[-1]):.3f}<extra></extra>"
    ))
    # Annotation vị trí hiện tại so với band
    _pos = float(ssi.iloc[-1])
    if _pos > ssi_hi:
        _band_txt = "⬆ Trên +1σ — stress cao hơn bình thường"
        _band_clr = "#f85149"
    elif _pos > ssi_mu:
        _band_txt = "Trong band — cao hơn trung bình nhẹ"
        _band_clr = "#d29922"
    elif _pos > ssi_lo:
        _band_txt = "Trong band — bình thường"
        _band_clr = "#3fb950"
    else:
        _band_txt = "⬇ Dưới -1σ — thị trường rất bình thường"
        _band_clr = "#3fb950"
    fig_band.add_annotation(
        x=ssi.index[-1], y=_pos + 0.07,
        text=_band_txt, showarrow=False,
        font=dict(color=_band_clr, size=10),
        bgcolor="#161b22", bordercolor=_band_clr, borderwidth=1,
        xanchor="right"
    )

    # Events trên band chart
    for _ev_s, _ev_e, _ev_n, _ev_c in EVENTS:
        fig_band.add_vrect(x0=_ev_s, x1=_ev_e, fillcolor=_ev_c, layer="below", line_width=0)
        fig_band.add_annotation(x=_ev_s, y=1.09, xref="x", yref="y",
            text=_ev_n, showarrow=False,
            font=dict(size=9, color="#8b949e"), xanchor="left")

    fig_band.update_layout(
        height=300, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15, font=dict(size=10)),
        margin=dict(t=10, b=0),
        yaxis=dict(range=[-0.02, 1.18], title="SSI", **dark_axes()),
        xaxis=dict(**dark_axes()),
        **dark_layout()
    )
    st.plotly_chart(fig_band, use_container_width=True)

    # ── CSSI 5 nhóm mini — cảnh báo ảnh hưởng lên cà phê ──────────────────
    if CSSI_OK and cssi_res is not None:
        st.markdown("<div class='section-header'>🌐 CSSI 5 Nhóm — Tín hiệu ảnh hưởng đến SSI Coffee hôm nay</div>", unsafe_allow_html=True)
        _c5 = st.columns(5)
        _latest_cssi = cssi_res.iloc[-1]
        _granger_sig = {"Beverages": True, "Energy": False, "Metals": False, "Agri_VN": False}  # từ kết quả p<0.05
        for _ci, _grp in enumerate(CSSI_GROUPS):
            _cv  = float(_latest_cssi.get(f"SSI_{_grp}", 0))
            _p60 = float(cssi_res[f"SSI_{_grp}"].quantile(0.60))
            _p85 = float(cssi_res[f"SSI_{_grp}"].quantile(0.85))
            _reg = 2 if _cv>_p85 else (1 if _cv>_p60 else 0)
            _clr = REGIME_COLOR[_reg]
            _gsig = _granger_sig.get(_grp, False)
            _arrow = "↑" if _cv > float(cssi_res[f"SSI_{_grp}"].iloc[-2]) else "↓"
            _badge = ("★ Granger→Coffee" if _gsig else "")
            _c5[_ci].markdown(
                f"<div class='kpi-card' style='border-top:2px solid {CSSI_COLORS[_grp]};'>"
                f"<div class='kpi-label' style='color:{CSSI_COLORS[_grp]};'>{_grp}</div>"
                f"<div style='font-family:monospace;font-size:20px;font-weight:700;color:{_clr};'>{_cv:.3f} {_arrow}</div>"
                f"<div class='kpi-delta' style='color:{'#f85149' if _reg==2 else '#d29922' if _reg==1 else '#3fb950'};'>"
                f"{REGIME_NAME[_reg]}</div>"
                f"{'<div style="font-size:10px;color:#f85149;margin-top:3px;">★ Granger→Coffee</div>' if _gsig else ''}"
                f"</div>", unsafe_allow_html=True)
        # Alert nếu có nhóm Granger-significant đang stress
        _alerts = []
        for _grp, _gsig in _granger_sig.items():
            if _gsig:
                _cv   = float(_latest_cssi.get(f"SSI_{_grp}", 0))
                _p85g = float(cssi_res[f"SSI_{_grp}"].quantile(0.85))
                if _cv > _p85g:
                    _alerts.append(f"<b style='color:#f85149;'>{_grp}</b> đang ở S2 (p=0.026★) — áp lực Granger lên SSI Coffee tháng tới")
        if _alerts:
            st.markdown(
                "<div style='background:#1f0d0d;border-left:3px solid #f85149;border-radius:6px;"
                "padding:8px 14px;font-size:12px;color:#8b949e;margin-top:6px;'>"
                "⚠️ Cảnh báo: " + " · ".join(_alerts) + "</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── Top Stress / Calm theo quý (Simplize Top tăng/giảm style) ─────────
    st.markdown("<div class='section-header'>📋 Top chỉ số stress cao nhất vs thấp nhất — Quý gần nhất</div>", unsafe_allow_html=True)

    dc_q_last = dc.resample("QS").mean().dropna(how="all")
    if len(dc_q_last) >= 2:
        q_now   = dc_q_last.iloc[-1]
        q_prev  = dc_q_last.iloc[-2]
        _qdt = dc_q_last.index[-1]
        q_label = f"Q{(_qdt.month-1)//3+1}/{_qdt.year}"

        comp_lbl = {
            "vix":         "VIX — Sợ hãi toàn cầu",
            "oil_vol_qoq": "Biến động dầu mỏ",
            "bdi_vol_qoq": "Biến động cước tàu",
            "vol_arabica": "Biến động Arabica",
            "macro_score": "Macro tổng hợp",
            "stu_inv":     "Căng thẳng tồn kho",
        }
        valid_q = [c for c in comp_lbl if c in q_now.index]
        if valid_q:
            rows_q = []
            for c in valid_q:
                v    = float(q_now[c])
                vp   = float(q_prev[c]) if c in q_prev.index else v
                chg  = v - vp
                rows_q.append({"col": c, "label": comp_lbl[c], "val": v, "chg": chg})
            rows_q.sort(key=lambda x: x["val"], reverse=True)

            col_hi, col_lo = st.columns(2)

            def render_top_table(rows, title, is_high):
                items = rows[:3] if is_high else rows[-3:][::-1]
                html = f"<div style='font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;letter-spacing:0.6px;margin-bottom:8px;'>{title} · {q_label}</div>"
                html += "<table class='top-table'><thead><tr><th>#</th><th>Chỉ số</th><th style='text-align:right;'>Mức độ</th><th style='text-align:right;'>Thay đổi</th></tr></thead><tbody>"
                for i, row in enumerate(items, 1):
                    v    = row["val"]
                    chg  = row["chg"]
                    bar_w = int(v * 100)
                    bar_c = "#f85149" if v > 0.65 else "#d29922" if v > 0.40 else "#3fb950"
                    chg_c = "#f85149" if chg > 0 else "#3fb950" if chg < 0 else "#8b949e"
                    chg_s = f"+{chg:.2f}" if chg > 0 else f"{chg:.2f}"
                    html += (
                        f"<tr>"
                        f"<td class='top-rank'>{i}</td>"
                        f"<td class='top-name' style='font-size:12px;'>{row['label']}</td>"
                        f"<td class='top-val'>"
                        f"<span style='color:{bar_c};font-size:13px;'>{v:.2f}</span>"
                        f"<span class='top-bar-wrap'><span class='top-bar-fill' style='width:{bar_w}%;background:{bar_c};'></span></span>"
                        f"</td>"
                        f"<td class='top-val' style='color:{chg_c};'>{chg_s}</td>"
                        f"</tr>"
                    )
                html += "</tbody></table>"
                return html

            with col_hi:
                st.markdown(
                    "<div style='background:#161b22;border:1px solid #21262d;border-radius:8px;padding:14px;'>"
                    + render_top_table(rows_q, "🔴 Stress cao nhất", True)
                    + "</div>",
                    unsafe_allow_html=True
                )
            with col_lo:
                st.markdown(
                    "<div style='background:#161b22;border:1px solid #21262d;border-radius:8px;padding:14px;'>"
                    + render_top_table(rows_q, "🟢 Stress thấp nhất", False)
                    + "</div>",
                    unsafe_allow_html=True
                )

# ══════════════════════════════════════════════════════════════════════════════
# TRANG 2: DỰ BÁO & KHUYẾN NGHỊ (Forward 2025–2026)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Dự báo & Khuyến nghị":
    st.markdown(
        "<div style='background:#0d1f0d;border-left:3px solid #3fb950;border-radius:6px;"
        "padding:8px 14px;font-size:12px;color:#8b949e;margin-bottom:12px;'>"
        "🧠 <b style='color:#3fb950;'>Dự báo SSI Cà phê</b> — Phương pháp: Weighted Pattern Matching + HMM Transition blending (α=0.5) "
        "· CSSI EWS 5 nhóm ở cuối trang để đối chiếu tín hiệu macro.</div>",
        unsafe_allow_html=True)

    last_r    = int(regime.iloc[-1])
    last_ssi  = float(ssi.iloc[-1])
    last_date = ssi.index[-1]

    # ── Model + Factor selector ─────────────────────────────────────────────
    _fc_r1, _fc_r2 = st.columns([2, 2])
    with _fc_r1:
        _fc_model = st.radio(
            "🧠 Phương pháp dự báo",
            ["Pattern Matching + HMM", "HMM thuần", "ARIMA baseline"],
            horizontal=True,
            help="Pattern+HMM: blending RMSE pattern với HMM transition (α=0.5)\nHMM thuần: chỉ ma trận chuyển trạng thái\nARIMA: tuyến tính, AUC < 0.28"
        )
    with _fc_r2:
        _fc_factors = st.multiselect(
            "📊 Overlay yếu tố ảnh hưởng",
            ["⚡ Energy stress","🍫 Beverages stress","🔩 Metals stress","🌾 Agri VN stress","📈 VIX","💵 USD/BRL"],
            default=["⚡ Energy stress","🍫 Beverages stress"],
            help="Hiển thị overlay trên biểu đồ để đối chiếu tác động từ 4 nhóm hàng hóa"
        )
    _note_map = {
        "Pattern Matching + HMM": ("✅","#3fb950","Blending Pattern RMSE + HMM α=0.5 — AUC h=1m: 0.965 — khuyến nghị"),
        "HMM thuần":              ("⚠️","#d29922","Chỉ dùng ma trận chuyển trạng thái Markov — không có pattern history"),
        "ARIMA baseline":         ("❌","#f85149","Baseline tuyến tính — AUC < 0.28, chỉ để so sánh"),
    }.get(_fc_model, ("✅","#3fb950",""))
    st.markdown(
        f"<div style='background:#161b22;border-left:3px solid {_note_map[1]};border-radius:6px;"
        f"padding:6px 14px;font-size:12px;color:#8b949e;margin-bottom:10px;'>"
        f"{_note_map[0]} <b style='color:{_note_map[1]};'>{_fc_model}</b> — {_note_map[2]}</div>",
        unsafe_allow_html=True)

    # Controls
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1,1,1])
    with col_ctrl1:
        n_window = st.select_slider("Cửa sổ nhận dạng pattern (tháng):", options=[2,3,4,5,6], value=3)
    with col_ctrl2:
        top_k = st.select_slider("Số pattern tương đồng top K:", options=[3,5,7,10], value=5)
    with col_ctrl3:
        horizon = st.select_slider("Tháng:", options=[3,6,9,12,18,24], value=12)

    # Run engines — cache_data yêu cầu hashable args → dùng tuple
    matches  = find_patterns(
        tuple(ssi.values), tuple(regime.values), ssi.index,
        n_window=n_window, top_k=top_k
    )
    forecast = build_forward_forecast(matches, n_window, ssi, horizon=horizon)

    pred_r   = int(forecast["regime"].iloc[0])
    pred_ssi = float(forecast["ssi_mean"].iloc[0])

    # Xác suất stress 1 tháng tới và 3 tháng tới (safe index)
    p_s3_1m = float(forecast["p_s3"].iloc[0])
    p_s3_3m = float(forecast["p_s3"].iloc[min(2, len(forecast)-1)])

    tone, summary, recs = generate_recommendation(last_r, pred_r)

    # ── Header summary ────────────────────────────────────────────────────
    st.markdown(f"""
    <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;padding:20px 24px;margin-bottom:16px;'>
      <div style='font-size:11px;color:#8b949e;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;'>
        Dự báo forward · Từ {last_date.strftime("%b %Y")} → {forecast.index[-1].strftime("%b %Y")} · Pattern {n_window}t × top {top_k}
      </div>
      <div style='font-size:22px;font-weight:700;color:{REGIME_COLOR[pred_r]};'>{summary}</div>
      <div style='font-size:13px;color:#8b949e;margin-top:4px;'>
        Phương pháp: Weighted Pattern Matching (RMSE) + HMM Transition Matrix blending (α=0.5)
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI 4 cột ─────────────────────────────────────────────────────────
    next_month_label = forecast.index[0].strftime("%b %Y")
    pred_r_prob = float(forecast[["p_s1","p_s2","p_s3"]].iloc[0].iloc[pred_r])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>Regime dự báo {next_month_label}</div>
          <div class='kpi-value' style='color:{REGIME_COLOR[pred_r]};font-size:18px;'>{REGIME_NAME[pred_r]}</div>
          <div class='kpi-delta' style='color:{REGIME_COLOR[pred_r]};'>Xác suất: {pred_r_prob:.0%}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        delta_clr = "#f85149" if pred_ssi > last_ssi else "#3fb950"
        st.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>SSI dự báo 1 tháng</div>
          <div class='kpi-value' style='font-size:24px;'>{pred_ssi:.3f}</div>
          <div class='kpi-delta' style='color:{delta_clr};'>{"↑" if pred_ssi>last_ssi else "↓"} {abs(pred_ssi-last_ssi):.3f}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        clr3 = "#f85149" if p_s3_1m>0.4 else "#d29922" if p_s3_1m>0.15 else "#3fb950"
        st.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>P(Stress cao) 1 tháng</div>
          <div class='kpi-value' style='color:{clr3};font-size:24px;'>{p_s3_1m:.1%}</div>
          <div class='kpi-delta' style='color:#8b949e;'>Pattern + HMM</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        clr4 = "#f85149" if p_s3_3m>0.35 else "#d29922" if p_s3_3m>0.15 else "#3fb950"
        st.markdown(f"""<div class='kpi-card'>
          <div class='kpi-label'>P(Stress cao) 3 tháng</div>
          <div class='kpi-value' style='color:{clr4};font-size:24px;'>{p_s3_3m:.1%}</div>
          <div class='kpi-delta' style='color:#8b949e;'>Pattern + HMM</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ═══ CHART 1: Forward forecast 12 tháng với confidence band ═══
    fwd_start = (ssi.index[-1]+pd.DateOffset(months=1)).strftime("%b %Y")
    fwd_end   = (ssi.index[-1]+pd.DateOffset(months=horizon)).strftime("%b %Y")
    st.markdown(f"<div class='section-header'>📈 Dự báo SSI {horizon} tháng tới ({fwd_start} → {fwd_end}) — Khoảng tin cậy 90%</div>", unsafe_allow_html=True)

    # Historical last 12m
    hist_n   = 18
    ssi_hist = ssi.iloc[-hist_n:]
    reg_hist = regime.iloc[-hist_n:]

    fig_fwd = go.Figure()

    # Historical colored segments
    shown_h = set()
    for t in range(len(ssi_hist)-1):
        r = int(reg_hist.iloc[t])
        fig_fwd.add_trace(go.Scatter(
            x=[ssi_hist.index[t], ssi_hist.index[t+1]],
            y=[ssi_hist.iloc[t], ssi_hist.iloc[t+1]],
            mode="lines", line=dict(color=REGIME_COLOR[r], width=2.5),
            name=REGIME_NAME[r], legendgroup=str(r), showlegend=(r not in shown_h),
        ))
        shown_h.add(r)

    # Confidence band (fill between)
    fwd_dates = forecast.index.tolist()
    fwd_high  = forecast["ssi_high"].tolist()
    fwd_low   = forecast["ssi_low"].tolist()
    fwd_mean  = forecast["ssi_mean"].tolist()
    fwd_color = [REGIME_COLOR[int(r)] for r in forecast["regime"]]

    # Connect last hist to first forecast
    bridge_x = [ssi_hist.index[-1], fwd_dates[0]]
    bridge_y = [float(ssi_hist.iloc[-1]), fwd_mean[0]]

    fig_fwd.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y, mode="lines",
        line=dict(color="#8b949e", width=1.5, dash="dot"),
        showlegend=False
    ))

    # Confidence band
    fig_fwd.add_trace(go.Scatter(
        x=fwd_dates + fwd_dates[::-1],
        y=fwd_high  + fwd_low[::-1],
        fill="toself", fillcolor="rgba(77,157,224,0.12)",
        line=dict(width=0), showlegend=True, name="Khoảng tin cậy 90%",
    ))

    # Forecast line colored by predicted regime
    for i in range(len(fwd_dates)-1):
        r = int(forecast["regime"].iloc[i])
        fig_fwd.add_trace(go.Scatter(
            x=[fwd_dates[i], fwd_dates[i+1]],
            y=[fwd_mean[i],  fwd_mean[i+1]],
            mode="lines", line=dict(color=REGIME_COLOR[r], width=2.5, dash="dash"),
            showlegend=False,
        ))

    # Forecast points
    for i, (d, y, r) in enumerate(zip(fwd_dates, fwd_mean, forecast["regime"])):
        clr = REGIME_COLOR[int(r)]
        fig_fwd.add_trace(go.Scatter(
            x=[d], y=[y], mode="markers",
            marker=dict(color=clr, size=9, line=dict(color="#0d1117", width=2)),
            showlegend=False,
            hovertemplate=f"{d.strftime('%b %Y')}<br>SSI dự báo: {y:.3f}<br>Regime: {REGIME_NAME[int(r)]}<br>P(S3): {forecast['p_s3'].iloc[i]:.1%}<extra></extra>"
        ))

    # Vertical line = data cutoff (dùng ts_ms() an toàn trên mọi OS)
    cutoff_ms = ts_ms(ssi_hist.index[-1])
    fig_fwd.add_shape(
        type="line", xref="x", yref="paper",
        x0=cutoff_ms, x1=cutoff_ms, y0=0, y1=1,
        line=dict(color="#8b949e", width=1.5, dash="solid"), opacity=0.6,
    )
    fig_fwd.add_annotation(
        x=cutoff_ms, y=1.04, xref="x", yref="paper",
        text="◄ Lịch sử | Dự báo ►", showarrow=False,
        font=dict(color="#8b949e", size=10), xanchor="center",
    )
    fig_fwd.add_hline(y=0.65, line_dash="dash", line_color="#f85149", opacity=0.35)
    fig_fwd.add_hline(y=0.40, line_dash="dash", line_color="#d29922", opacity=0.35)

    # ── Factor overlay theo lựa chọn ─────────────────────────────────────────
    _factor_map = {
        "⚡ Energy stress":   ("SSI_Energy",   "#e05020"),
        "🍫 Beverages stress":("SSI_Beverages","#8b5cf6"),
        "🔩 Metals stress":   ("SSI_Metals",   "#2ea043"),
        "🌾 Agri VN stress":  ("SSI_Agri_VN",  "#6e7681"),
    }
    if CSSI_OK and cssi_res is not None:
        for _fac in _fc_factors:
            _fac_col, _fac_clr = _factor_map.get(_fac, (None, None))
            if _fac_col and _fac_col in cssi_res.columns:
                _fs = cssi_res[_fac_col].dropna()
                _fs_tail = _fs[_fs.index >= ssi.index[max(0,len(ssi)-60)]]
                fig_fwd.add_trace(go.Scatter(
                    x=_fs_tail.index.tolist(), y=_fs_tail.tolist(),
                    name=_fac, line=dict(color=_fac_clr, width=1.2, dash="dot"), opacity=0.65,
                    hovertemplate=f"<b>{_fac}</b> %{{x|%Y-%m}}: %{{y:.3f}}<extra></extra>"))
        if "📈 VIX" in _fc_factors and "vix" in dc.columns:
            _vix = dc["vix"].dropna(); _vix_n = (_vix-_vix.min())/(_vix.max()-_vix.min())
            _vt = _vix_n[_vix_n.index >= ssi.index[max(0,len(ssi)-60)]]
            fig_fwd.add_trace(go.Scatter(x=_vt.index.tolist(),y=_vt.tolist(),
                name="VIX (norm)",line=dict(color="#e6c000",width=1.2,dash="dot"),opacity=0.5,
                hovertemplate="VIX norm %{x|%Y-%m}: %{y:.3f}<extra></extra>"))
        if "💵 USD/BRL" in _fc_factors and "usd_brl" in dc.columns:
            _brl = dc["usd_brl"].dropna(); _brl_n = (_brl-_brl.min())/(_brl.max()-_brl.min())
            _bt = _brl_n[_brl_n.index >= ssi.index[max(0,len(ssi)-60)]]
            fig_fwd.add_trace(go.Scatter(x=_bt.index.tolist(),y=_bt.tolist(),
                name="USD/BRL (norm)",line=dict(color="#3b82f6",width=1.2,dash="dot"),opacity=0.5,
                hovertemplate="USD/BRL norm %{x|%Y-%m}: %{y:.3f}<extra></extra>"))

    fig_fwd.update_layout(
        height=380, hovermode="x unified",
        legend=dict(orientation="h", y=-0.1, font=dict(size=11)),
        margin=dict(t=10,b=0),
        yaxis=dict(title="SSI [0→1]", range=[-0.02,1.05], **dark_axes()),
        xaxis=dict(**dark_axes()),
        **dark_layout()
    )
    st.plotly_chart(fig_fwd, use_container_width=True)

    # ═══ CHART 2: Regime probability stacked area ═══
    st.markdown("<div class='section-header'>📊 Xác suất Regime dự báo — 12 tháng tới</div>", unsafe_allow_html=True)

    fig_prob = go.Figure()
    fig_prob.add_trace(go.Scatter(
        x=forecast.index, y=forecast["p_s1"],
        name="S1 Bình thường", fill="tozeroy",
        line=dict(color="#3fb950", width=2),
        fillcolor="rgba(63,185,80,0.3)",
        hovertemplate="%{x|%b %Y}<br>P(S1)=%{y:.1%}<extra></extra>"
    ))
    fig_prob.add_trace(go.Scatter(
        x=forecast.index, y=(forecast["p_s1"]+forecast["p_s2"]),
        name="S2 Căng thẳng vừa", fill="tonexty",
        line=dict(color="#d29922", width=2),
        fillcolor="rgba(210,153,34,0.3)",
        hovertemplate="%{x|%b %Y}<br>P(S2)=%{customdata:.1%}<extra></extra>",
        customdata=forecast["p_s2"]
    ))
    fig_prob.add_trace(go.Scatter(
        x=forecast.index, y=forecast["p_s1"]+forecast["p_s2"]+forecast["p_s3"],
        name="S3 Căng thẳng cao", fill="tonexty",
        line=dict(color="#f85149", width=2),
        fillcolor="rgba(248,81,73,0.3)",
        hovertemplate="%{x|%b %Y}<br>P(S3)=%{customdata:.1%}<extra></extra>",
        customdata=forecast["p_s3"]
    ))
    fig_prob.add_hline(y=0.5, line_dash="dot", line_color="#8b949e", opacity=0.4)
    fig_prob.update_layout(
        height=280, hovermode="x unified",
        legend=dict(orientation="h", y=-0.2, font=dict(size=11)),
        margin=dict(t=0,b=0),
        yaxis=dict(title="Xác suất", range=[0,1.02], tickformat=".0%", **dark_axes()),
        xaxis=dict(**dark_axes()),
        **dark_layout()
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    # ═══ CHART 3: Pattern comparison overlay ═══
    st.markdown("<div class='section-header'>🔍 So sánh pattern hiện tại vs các giai đoạn lịch sử tương đồng nhất</div>", unsafe_allow_html=True)

    col_exp, col_chart = st.columns([1, 2.5])

    with col_exp:
        st.markdown("""
        <div style='background:#161b22;border:1px solid #21262d;border-radius:8px;padding:14px;font-size:12px;color:#8b949e;line-height:1.8;'>
          <b style='color:#e6edf3;'>Cách đọc biểu đồ này:</b><br>
          • <b style='color:#e6edf3;'>Đường trắng dày</b> = SSI thực tế {n_window} tháng vừa qua<br>
          • <b style='color:#4d9de0;'>★ Ngôi sao</b> = điểm dự báo 1 tháng tới<br>
          • <b style='color:#8b949e;'>Đường màu mờ</b> = các pattern lịch sử tương đồng và quỹ đạo tiếp theo của chúng<br><br>
          Nếu nhiều pattern lịch sử <b style='color:#f85149;'>đi lên</b> sau thời điểm này → khả năng stress tăng cao.
        </div>
        """.format(n_window=n_window), unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        max_dist = max(m["dist"] for m in matches) + 1e-6
        for i, m in enumerate(matches[:5]):
            sim_pct = 1.0 - m["dist"] / max_dist   # normalized 0→1, không bao giờ âm
            r_next  = m["next_regime"]
            st.markdown(f"""
            <div class='pattern-card'>
              <div class='pattern-date'>#{i+1} · {m["date"].strftime("%Y-%m")}</div>
              <div style='font-size:11px;color:#8b949e;'>Tương đồng ≈ {sim_pct:.0%}</div>
              <div style='margin-top:6px;font-size:12px;'>
                Tháng kế: <span style='color:{REGIME_COLOR[r_next]};font-weight:600;'>{REGIME_NAME[r_next]}</span><br>
                <span style='font-family:monospace;color:#e6edf3;'>SSI={m["next_ssi"]:.3f}</span>
              </div>
            </div>""", unsafe_allow_html=True)

    with col_chart:
        colors_pat = ["#d29922","#3fb950","#f85149","#a371f7","#4d9de0"]
        fig_pat = go.Figure()

        # Historical patterns + their trajectories
        for i, m in enumerate(matches[:5]):
            # Window (dashed)
            x_w = list(range(n_window))
            fig_pat.add_trace(go.Scatter(
                x=x_w, y=m["window_ssi"],
                mode="lines+markers",
                line=dict(color=colors_pat[i], width=1.5, dash="dot"),
                marker=dict(size=5), name=f"#{i+1} {m['date'].strftime('%Y-%m')}",
                opacity=0.55, legendgroup=f"pat{i}",
            ))
            # Trajectory (solid, same color)
            x_future = [n_window + j for j in range(len(m["future_ssi"]))]
            fig_pat.add_trace(go.Scatter(
                x=x_future, y=m["future_ssi"],
                mode="lines+markers",
                line=dict(color=colors_pat[i], width=1.2),
                marker=dict(size=4), showlegend=False,
                opacity=0.45, legendgroup=f"pat{i}",
                hovertemplate=f"#{i+1} · T+%{{x}}<br>SSI=%{{y:.3f}}<extra></extra>",
            ))

        # Current window (white)
        current_w = ssi.values[-n_window:].tolist()
        fig_pat.add_trace(go.Scatter(
            x=list(range(n_window)), y=current_w,
            mode="lines+markers",
            line=dict(color="#e6edf3", width=3),
            marker=dict(size=9, color="#e6edf3"),
            name=f"Hiện tại ({ssi.index[-1].strftime('%Y-%m')})",
        ))

        # Forecast star
        fig_pat.add_trace(go.Scatter(
            x=[n_window], y=[pred_ssi],
            mode="markers",
            marker=dict(size=16, color=REGIME_COLOR[pred_r], symbol="star",
                        line=dict(color="#fff", width=1.5)),
            name=f"Dự báo {next_month_label}: {pred_ssi:.3f} ({REGIME_NAME[pred_r]})",
        ))

        # Vertical divider
        fig_pat.add_vline(x=n_window-0.5, line_dash="solid", line_color="#30363d", opacity=0.8)
        fig_pat.add_annotation(x=n_window-0.5, y=1.05, xref="x", yref="paper",
                               text="◄ Quá khứ · Tương lai ►", showarrow=False,
                               font=dict(size=10, color="#8b949e"), xanchor="center")

        fig_pat.update_layout(
            height=400, hovermode="x unified",
            legend=dict(orientation="h", y=-0.18, font=dict(size=10)),
            xaxis=dict(
                tickvals=list(range(n_window+1)),
                ticktext=[f"T{-(n_window-i)}" if i < n_window else "T+1" for i in range(n_window+1)],
                **dark_axes()
            ),
            yaxis=dict(range=[0.15, 1.0], title="SSI", **dark_axes()),
            margin=dict(t=20,b=0),
            **dark_layout()
        )
        st.plotly_chart(fig_pat, use_container_width=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── CSSI EWS đối chiếu ─────────────────────────────────────────────────
    if CSSI_OK and cssi_ews is not None:
        st.markdown("<div class='section-header'>📡 Đối chiếu tín hiệu CSSI EWS — 5 nhóm hàng hóa</div>", unsafe_allow_html=True)
        _ew_last = cssi_ews.iloc[-1]
        _ep1,_ep2,_ep3,_ep4,_ep5 = st.columns(5)
        _ew_data = [
            ("CSSI h=1m", float(_ew_last.get("h1m",0)), "P(stress tháng tới)"),
            ("CSSI h=3m", float(_ew_last.get("h3m",0)), "P(stress 3 tháng)"),
            ("CSSI h=6m", float(_ew_last.get("h6m",0)), "P(stress 6 tháng)"),
            ("Beverages S2", float(cssi_reg["regime_Beverages"].eq(2).mean()) if cssi_reg is not None and "regime_Beverages" in cssi_reg.columns else 0, "Granger→Coffee p=0.026★"),
            ("Energy S2",   float(cssi_reg["regime_Energy"].eq(2).mean())   if cssi_reg is not None and "regime_Energy" in cssi_reg.columns else 0,   "Chi phí logistics↑"),
        ]
        for _col, (_kc,_kv,_kd) in zip([_ep1,_ep2,_ep3,_ep4,_ep5], _ew_data):
            _kl = "#f85149" if _kv>0.5 else ("#d29922" if _kv>0.25 else "#3fb950")
            _val_s = f"{_kv:.3f}" if _kv < 1 else f"{_kv:.0%}"
            _col.markdown(f"<div class='kpi-card'><div class='kpi-label'>{_kc}</div>"
                         f"<div class='kpi-value' style='color:{_kl};'>{_val_s}</div>"
                         f"<div class='kpi-delta'>{_kd}</div></div>", unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Khuyến nghị ───────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>💼 Khuyến nghị hành động theo đối tượng</div>", unsafe_allow_html=True)

    col_bar_r, col_rec = st.columns([1, 1.6])

    with col_bar_r:
        # Regime probability bars for first month
        p_vals = [float(forecast["p_s1"].iloc[0]),
                  float(forecast["p_s2"].iloc[0]),
                  float(forecast["p_s3"].iloc[0])]
        for r_id in [0,1,2]:
            p     = p_vals[r_id]
            clr   = REGIME_COLOR[r_id]
            name  = REGIME_NAME[r_id]
            bar_w = max(0, min(100, int(p * 100)))
            st.markdown(f"""
            <div style='margin-bottom:14px;'>
              <div style='display:flex;justify-content:space-between;margin-bottom:4px;'>
                <span style='font-size:13px;color:{clr};'>● {name}</span>
                <span style='font-family:monospace;font-size:13px;color:{clr};'>{p:.0%}</span>
              </div>
              <div style='background:#21262d;border-radius:4px;height:8px;overflow:hidden;'>
                <div style='background:{clr};width:{bar_w}%;height:100%;border-radius:4px;'></div>
              </div>
            </div>""", unsafe_allow_html=True)

        # Table: forecast months
        st.markdown("<div style='margin-top:12px;font-size:11px;'>", unsafe_allow_html=True)
        st.markdown("""
        <table style='width:100%;border-collapse:collapse;font-size:12px;'>
          <tr style='color:#8b949e;border-bottom:1px solid #21262d;'>
            <th style='text-align:left;padding:4px 6px;'>Tháng</th>
            <th style='padding:4px;'>SSI</th>
            <th style='padding:4px;'>Regime</th>
          </tr>
        """, unsafe_allow_html=True)
        for i in range(min(6, len(forecast))):
            row = forecast.iloc[i]
            r   = int(row["regime"])
            clr = REGIME_COLOR[r]
            st.markdown(f"""
          <tr style='border-bottom:1px solid #21262d;'>
            <td style='padding:4px 6px;color:#8b949e;font-family:monospace;font-size:11px;'>{forecast.index[i].strftime('%b %Y')}</td>
            <td style='padding:4px;text-align:center;font-family:monospace;font-size:11px;color:#e6edf3;'>{row['ssi_mean']:.3f}</td>
            <td style='padding:4px;text-align:center;'><span style='color:{clr};font-size:11px;font-weight:600;'>{"S"+str(r+1)}</span></td>
          </tr>""", unsafe_allow_html=True)
        st.markdown("</table></div>", unsafe_allow_html=True)

    with col_rec:
        for actor, rec_text in recs.items():
            st.markdown(f"""
            <div class='rec-box rec-{tone}'>
              <div style='font-weight:700;font-size:14px;margin-bottom:6px;'>{actor}</div>
              <div style='color:#c9d1d9;line-height:1.6;'>{rec_text}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TRANG 3: LỊCH SỬ & REGIME
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Lịch sử & Regime":

    col_d1, col_d2, _ = st.columns([1,1,2])
    with col_d1:
        date_from = st.date_input("Từ:", value=ssi.index[0].date(),
                                  min_value=ssi.index[0].date(), max_value=ssi.index[-1].date())
    with col_d2:
        date_to = st.date_input("Đến:", value=ssi.index[-1].date(),
                                min_value=ssi.index[0].date(), max_value=ssi.index[-1].date())

    mask     = (ssi.index>=pd.Timestamp(date_from)) & (ssi.index<=pd.Timestamp(date_to))
    ssi_f    = ssi[mask]; regime_f = regime[mask]; post_f = post_s3[mask]

    if len(ssi_f) < 2:
        st.warning("⚠️ Cần chọn khoảng thời gian ít nhất 2 tháng để hiển thị biểu đồ.")
        st.stop()
    show_ev  = st.checkbox("Hiện sự kiện lịch sử", value=True)


    # ── Heatmap xu hướng stress theo quý (Simplize "Xu hướng ngành") ─────
    st.markdown("<div class='section-header'>🔥 Heatmap stress theo quý — 5 SSI nhóm + SSI Coffee components</div>", unsafe_allow_html=True)

    # 5 SSI groups heatmap (nếu CSSI data có)
    if CSSI_OK and cssi_res is not None:
        _ssi_cols = [f"SSI_{g}" for g in CSSI_GROUPS if f"SSI_{g}" in cssi_res.columns]
        _hm_data  = cssi_res[_ssi_cols].resample("QS").mean().dropna(how="all")
        _hm_data.columns = CSSI_GROUPS[:len(_ssi_cols)]
        _hm_colors = [CSSI_COLORS.get(g,"#C17A2A") for g in _hm_data.columns]
    else:
        _ssi_cols = ["vix","oil_vol_qoq","bdi_vol_qoq","vol_arabica","macro_score","stu_inv"]
        _lbl_map  = {"vix":"VIX","oil_vol_qoq":"Dầu vol","bdi_vol_qoq":"BDI vol",
                     "vol_arabica":"Arabica vol","macro_score":"Macro","stu_inv":"Tồn kho"}
        _dc_hm    = dc[[c for c in _ssi_cols if c in dc.columns]].resample("QS").mean().dropna(how="all")
        _hm_data  = _dc_hm.rename(columns=_lbl_map)
        _hm_colors = ["#8b949e"]*len(_hm_data.columns)

    comp_lbl_h = {}
    dc_hm = _hm_data
    y_lbl_h = list(_hm_data.columns)

    fig_hm = go.Figure(go.Heatmap(
        z=dc_hm.values.T,
        x=dc_hm.index,
        y=y_lbl_h,
        colorscale=[
            [0.00, "#1a4a1e"], [0.30, "#3fb950"],
            [0.50, "#e6c000"], [0.70, "#d29922"],
            [0.85, "#e05020"], [1.00, "#7a0000"]
        ],
        zmin=0, zmax=1,
        showscale=True,
        colorbar=dict(
            title=dict(text="Stress", font=dict(size=10, color="#8b949e")),
            thickness=12, len=0.85,
            tickvals=[0, 0.2, 0.4, 0.65, 1.0],
            ticktext=["0 Calm", "0.2", "0.4 Vừa", "0.65 Nguy", "1.0"],
            tickfont=dict(size=9, color="#8b949e"),
            outlinewidth=0, bgcolor="rgba(0,0,0,0)"
        ),
        hovertemplate="%{y}<br>%{x|%Y Q%q}: <b>%{z:.3f}</b><extra></extra>",
        ygap=3, xgap=0,
    ))
    # Thêm event markers lên heatmap
    _n_rows = len(y_lbl_h)
    for _ev_s, _ev_e, _ev_n, _ev_c in EVENTS:
        fig_hm.add_vrect(x0=_ev_s, x1=_ev_e,
                         fillcolor=_ev_c, layer="below", line_width=0)
        fig_hm.add_annotation(
            x=_ev_s, y=1.0, xref="x", yref="paper",
            text=f"<b>{_ev_n}</b>", showarrow=False,
            font=dict(size=9, color="#8b949e"),
            xanchor="left", yanchor="bottom",
            bgcolor="rgba(22,27,34,0.7)", borderpad=2
        )

    fig_hm.update_layout(
        height=240,
        margin=dict(l=80, r=80, t=28, b=30),
        xaxis=dict(
            dtick="M12", tickformat="%Y",
            gridcolor="#21262d", tickfont=dict(size=10, color="#8b949e")
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)",
            tickfont=dict(size=11, color="#8b949e"),
            autorange="reversed"
        ),
        **dark_layout()
    )
    st.plotly_chart(fig_hm, use_container_width=True)
    st.caption("Đọc theo cột: quý nào cả hàng đều đỏ = stress toàn diện. Đọc theo hàng: nhóm nào luôn đỏ = driver chính. GFC 2008 · COVID 2020 · Lạm phát 2022 được đánh dấu.")

    # ── Chọn nhóm xem lịch sử ─────────────────────────────────────────────
    _p3c1, _p3c2 = st.columns([4, 3])
    with _p3c1:
        _p3_group = st.radio(
            "📊 Xem lịch sử regime:",
            ["☕ Coffee","⚡ Energy","🔩 Metals","🌾 Agri VN","🍫 Beverages","📊 CSSI"],
            horizontal=True
        )
    _p3_map = {
        "☕ Coffee":   (ssi, regime, "SSI Coffee", "#C17A2A"),
    }
    if CSSI_OK:
        _p3_map["⚡ Energy"]   = (cssi_res["SSI_Energy"],   cssi_reg["regime_Energy"].reindex(cssi_res.index,method="nearest"),   "SSI Energy",   "#e05020")
        _p3_map["🔩 Metals"]   = (cssi_res["SSI_Metals"],   cssi_reg["regime_Metals"].reindex(cssi_res.index,method="nearest"),   "SSI Metals",   "#2ea043")
        _p3_map["🌾 Agri VN"]  = (cssi_res["SSI_Agri_VN"],  cssi_reg["regime_Agri_VN"].reindex(cssi_res.index,method="nearest"),  "SSI Agri VN",  "#6e7681")
        _p3_map["🍫 Beverages"]= (cssi_res["SSI_Beverages"],cssi_reg["regime_Beverages"].reindex(cssi_res.index,method="nearest"),"SSI Beverages","#8b5cf6")
        _p3_map["📊 CSSI"]     = (cssi_res["CSSI"], cssi_reg.get("regime_CSSI", regime.reindex(cssi_res.index,method="nearest")), "CSSI Composite", "#e6edf3")
    _p3_ssi, _p3_reg, _p3_label, _p3_clr = _p3_map.get(_p3_group, (ssi, regime, "SSI Coffee", "#C17A2A"))
    _p3_mask2 = (_p3_ssi.index >= pd.Timestamp(date_from)) & (_p3_ssi.index <= pd.Timestamp(date_to))
    ssi_f     = _p3_ssi[_p3_mask2]
    regime_f  = _p3_reg[_p3_mask2]
    post_f    = post_s3[mask] if '☕' in _p3_group else pd.Series(0.5, index=ssi_f.index)

    st.markdown(f"<div class='section-header'>{_p3_label} — Đường theo trạng thái</div>", unsafe_allow_html=True)

    fig = go.Figure()
    shown = set()
    for t in range(len(ssi_f)-1):
        r = int(regime_f.iloc[t])
        fig.add_trace(go.Scatter(
            x=[ssi_f.index[t], ssi_f.index[t+1]],
            y=[ssi_f.iloc[t],  ssi_f.iloc[t+1]],
            mode="lines", line=dict(color=REGIME_COLOR[r], width=2.5),
            name=REGIME_NAME[r], legendgroup=str(r), showlegend=(r not in shown),
        ))
        shown.add(r)
    fig.add_hline(y=0.65, line_dash="dash", line_color="#f85149", opacity=0.4,
                  annotation_text="Ngưỡng nguy hiểm 0.65", annotation_position="top right",
                  annotation_font=dict(color="#f85149",size=10))
    fig.add_hline(y=0.40, line_dash="dash", line_color="#d29922", opacity=0.4,
                  annotation_text="Ngưỡng theo dõi 0.40", annotation_position="top right",
                  annotation_font=dict(color="#d29922",size=10))
    if show_ev:
        if show_ev:
            for _s, _e, _lbl, _clr in EVENTS:
                fig.add_vrect(x0=_s, x1=_e, fillcolor=_clr, layer="below", line_width=0)
                fig.add_annotation(x=_s, y=1.07, xref="x", yref="paper",
                                   text=_lbl, showarrow=False,
                                   font=dict(size=9, color="#8b949e"), xanchor="left")
    fig.update_layout(
        height=380, hovermode="x unified",
        legend=dict(orientation="h", y=-0.1, font=dict(size=12)),
        yaxis=dict(range=[-0.02,1.15], title="SSI [0→1]", **dark_axes()),
        xaxis=dict(**dark_axes()),
        margin=dict(t=20,b=0),
        **dark_layout()
    )
    st.plotly_chart(fig, use_container_width=True)

    # Timeline bar (stack height=1, bargap=0)
    st.markdown("<div class='section-header'>Timeline trạng thái — mỗi cột = 1 tháng</div>", unsafe_allow_html=True)

    MS_PER_MONTH = int(30.44 * 24 * 3600 * 1000)   # ~30.44 ngày/tháng tính bằng ms
    fig_tl = go.Figure()
    for r_id, clr in REGIME_COLOR.items():
        m = regime_f == r_id
        if m.sum() == 0: continue
        fig_tl.add_trace(go.Bar(
            x=ssi_f.index[m], y=[1]*m.sum(),
            name=REGIME_NAME[r_id], marker_color=clr,
            marker_line_width=0,
            width=MS_PER_MONTH,
        ))

    # Annotate long S3 runs
    s3_runs, run_start, run_len = [], None, 0
    for t, r in zip(regime_f.index, regime_f.values):
        if r == 2:
            if run_start is None: run_start, run_len = t, 0
            run_len += 1
        else:
            if run_start and run_len >= 3: s3_runs.append((run_start, run_len))
            run_start, run_len = None, 0
    if run_start and run_len >= 3: s3_runs.append((run_start, run_len))

    for rs, rl in s3_runs:
        idx   = list(regime_f.index).index(rs) + rl // 2
        mid_d = regime_f.index[min(idx, len(regime_f.index)-1)]
        fig_tl.add_annotation(x=mid_d, y=0.5, text=f"{rl}t",
                               showarrow=False, font=dict(size=11,color="#fff",weight=700))

    fig_tl.update_layout(
        height=100, barmode="stack", bargap=0, showlegend=False,
        yaxis=dict(visible=False, range=[0,1]),
        xaxis=dict(**dark_axes()),
        margin=dict(t=0,b=0,l=0,r=0),
        **dark_layout()
    )
    st.plotly_chart(fig_tl, use_container_width=True)

    # Stats
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        counts = regime_f.value_counts().sort_index()
        fig_pie = go.Figure(go.Pie(
            labels=[REGIME_NAME[int(i)] for i in counts.index],
            values=counts.values,
            marker_colors=[REGIME_COLOR[int(i)] for i in counts.index],
            hole=0.5, textinfo="percent",
        ))
        fig_pie.update_layout(
            height=220, title=dict(text="Phân bố regime",font=dict(size=12,color="#8b949e")),
            showlegend=True, legend=dict(font=dict(size=10),x=0.5,y=-0.15,orientation="h"),
            margin=dict(t=30,b=0),
            **dark_layout()
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    with col_b:
        st.markdown("<br>", unsafe_allow_html=True)
        for r_id in [0,1,2]:
            cnt = int((regime_f==r_id).sum())
            pct = cnt/len(regime_f)
            clr = REGIME_COLOR[r_id]
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #21262d;'>
              <span style='color:{clr};font-size:13px;'>● {REGIME_NAME[r_id]}</span>
              <span style='font-family:monospace;font-size:13px;color:#e6edf3;'>{cnt}t · {pct:.0%}</span>
            </div>""", unsafe_allow_html=True)
        avg_s3 = sum(rl for _,rl in s3_runs)/max(len(s3_runs),1) if s3_runs else 0
        st.markdown(f"""
        <div style='margin-top:12px;font-size:12px;color:#8b949e;'>
          Đợt S3 liên tiếp (≥3t): <b style='color:#e6edf3;'>{len(s3_runs)}</b><br>
          Thời gian S3 trung bình: <b style='color:#e6edf3;'>{avg_s3:.1f} tháng</b>
        </div>""", unsafe_allow_html=True)
    with col_c:
        st.markdown("<br>", unsafe_allow_html=True)
        for r_id in [0,1,2]:
            vals = ssi_f[regime_f==r_id]
            if len(vals)==0: continue
            st.markdown(f"""
            <div style='background:#161b22;border-left:3px solid {REGIME_COLOR[r_id]};padding:8px 12px;
              margin-bottom:8px;border-radius:0 6px 6px 0;'>
              <div style='font-size:11px;color:#8b949e;'>{REGIME_NAME[r_id]}</div>
              <div style='font-family:monospace;font-size:12px;color:#e6edf3;'>
                μ={vals.mean():.3f} · σ={vals.std():.3f} · max={vals.max():.3f}
              </div>
            </div>""", unsafe_allow_html=True)


elif page == "🌐 CSSI 5 Nhóm":
    if not CSSI_OK:
        st.error("⚠️ Cần files CSSI. Xem README.")
        st.stop()

    if CSSI_OK:
        # ── Metrics ──────────────────────────────────────────────────────────
        latest       = cssi_res.iloc[-1]
        cssi_val     = float(latest["CSSI"])
        p60_c        = float(cssi_res["CSSI"].quantile(0.60))
        p85_c        = float(cssi_res["CSSI"].quantile(0.85))
        regime_c     = 2 if cssi_val>p85_c else (1 if cssi_val>p60_c else 0)
        ews_latest   = cssi_ews.iloc[-1]
        mpc_val      = float(cssi_mr["MPC"].iloc[0])
        granger_sig  = sum(1 for r in cssi_gc.index for c in cssi_gc.columns
                           if r!=c and not pd.isna(cssi_gc.loc[r,c]) and cssi_gc.loc[r,c]<0.05)
        bev_s2       = float(cssi_reg["regime_Beverages"].eq(2).mean())
        last_date_str= cssi_res.index[-1].strftime("%m/%Y")
        auc_avg      = float(cssi_mr["HMM_AUC_h1m"].mean())
        r_name       = REGIME_NAME[regime_c]
        rb_cls       = "rb-green" if regime_c==0 else ("rb-yellow" if regime_c==1 else "rb-red")

        # ── Ticker bar ───────────────────────────────────────────────────────
        ticker_items = ""
        for _grp in CSSI_GROUPS:
            _col  = f"SSI_{_grp}"
            _val  = float(latest[_col]) if _col in latest else 0.0
            _p85  = float(cssi_res[_col].quantile(0.85))
            _p60  = float(cssi_res[_col].quantile(0.60))
            _reg  = 2 if _val>_p85 else (1 if _val>_p60 else 0)
            _badge= "🔴" if _reg==2 else ("🟡" if _reg==1 else "🟢")
            _chg  = _val - float(cssi_res[_col].iloc[-2]) if len(cssi_res)>1 else 0
            _cls  = "ticker-up" if _chg>=0 else "ticker-dn"
            ticker_items += (
                f"<div class=\'ticker-item\'>"
                f"<span class=\'ticker-name\'>{_badge} {_grp}</span>"
                f"<span class=\'ticker-val\'>{_val:.3f}</span>"
                f"<span class=\'{_cls}\'>{_chg:+.3f}</span>"
                f"</div>"
            )
        st.markdown(
            f"<div class=\'ticker-wrap\'><div class=\'ticker-track\'>"
            f"{ticker_items}{ticker_items}</div></div>",
            unsafe_allow_html=True
        )
        st.markdown("<div style=\'height:12px\'></div>", unsafe_allow_html=True)

        # ── KPI Row ──────────────────────────────────────────────────────────
        _k1,_k2,_k3,_k4,_k5,_k6 = st.columns(6)
        _k1.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>CSSI Tổng hợp</div>"
                     f"<div class=\'kpi-value\'>{cssi_val:.3f}</div>"
                     f"<div class=\'kpi-delta\'>Tháng {last_date_str}</div></div>", unsafe_allow_html=True)
        _k2.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>Trạng thái</div>"
                     f"<div style=\'margin-top:6px;\'><span class=\'regime-badge {rb_cls}\'>{r_name}</span></div>"
                     f"<div class=\'kpi-delta\'>p85={p85_c:.3f}</div></div>", unsafe_allow_html=True)
        _ews_col = "#f85149" if ews_latest["h1m"]>0.5 else "#3fb950"
        _k3.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>EWS h=1m</div>"
                     f"<div class=\'kpi-value\' style=\'color:{_ews_col};\'>{ ews_latest["h1m"]:.3f}</div>"
                     f"<div class=\'kpi-delta\'>P(Stress tháng tới)</div></div>", unsafe_allow_html=True)
        _k4.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>HMM AUC TB</div>"
                     f"<div class=\'kpi-value\' style=\'color:#3fb950;\'>{auc_avg:.3f}</div>"
                     f"<div class=\'kpi-delta\'>h=1m · 5 groups</div></div>", unsafe_allow_html=True)
        _k5.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>MPC Concordance</div>"
                     f"<div class=\'kpi-value\' style=\'color:#d29922;\'>{mpc_val:.3f}</div>"
                     f"<div class=\'kpi-delta\'>Random=0.333</div></div>", unsafe_allow_html=True)
        _k6.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>Beverages S2</div>"
                     f"<div class=\'kpi-value\' style=\'color:#f85149;\'>{bev_s2:.0%}</div>"
                     f"<div class=\'kpi-delta\'>Stress cao nhất</div></div>", unsafe_allow_html=True)

        st.markdown("<div style=\'height:10px\'></div>", unsafe_allow_html=True)

        # ── Pre-compute filtered views (full range default) ─────────────────
        cssi_res_f = cssi_res.copy()
        reg_f_mask = cssi_reg.copy()
        cssi_ews_f = cssi_ews.copy()

        # ── 5 Gauge overview ──────────────────────────────────────────────────
        st.markdown("<div class=\'section-header\'>📊 5 SSI Nhóm hàng hóa — Stress hiện tại</div>", unsafe_allow_html=True)
        _gcols = st.columns(5)
        for _ci, _grp in enumerate(CSSI_GROUPS):
            _col   = f"SSI_{_grp}"
            _val_g = float(latest[_col]) if _col in latest else 0.0
            _p60_g = float(cssi_res[_col].quantile(0.60))
            _p85_g = float(cssi_res[_col].quantile(0.85))
            _reg_g = 2 if _val_g>_p85_g else (1 if _val_g>_p60_g else 0)
            _col_g = REGIME_COLOR[_reg_g]
            _auc_g = float(cssi_mr.loc[_grp,"HMM_AUC_h1m"]) if _grp in cssi_mr.index else 0
            _s2_g  = float(cssi_reg[f"regime_{_grp}"].eq(2).mean()) if f"regime_{_grp}" in cssi_reg.columns else 0
            _wt_g  = CSSI_WEIGHTS[_grp]
            _fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=_val_g,
                number=dict(font=dict(size=26,color="#e6edf3",family="IBM Plex Mono")),
                gauge=dict(
                    axis=dict(range=[0,1],tickfont=dict(size=9,color="#8b949e"),
                              tickvals=[0,_p60_g,_p85_g,1],ticktext=["0","S1","S2","1"]),
                    bar=dict(color=_col_g,thickness=0.25), bgcolor="#161b22",
                    steps=[dict(range=[0,_p60_g],color="rgba(63,185,80,0.10)"),
                           dict(range=[_p60_g,_p85_g],color="rgba(210,153,34,0.10)"),
                           dict(range=[_p85_g,1],color="rgba(248,81,73,0.12)")],
                    threshold=dict(line=dict(color=_col_g,width=3),value=_val_g)),
                title=dict(
                    text=f"<b>{_grp}</b><br><span style=\'font-size:10px;color:#8b949e\'>w={_wt_g:.0%} · AUC={_auc_g:.3f}</span>",
                    font=dict(size=12,color=CSSI_COLORS[_grp]))))
            _fig_g.update_layout(height=210,margin=dict(l=15,r=15,t=55,b=5),
                                 paper_bgcolor="#161b22",plot_bgcolor="#161b22",font=dict(color="#8b949e"))
            with _gcols[_ci]:
                st.plotly_chart(_fig_g,use_container_width=True,config=dict(displayModeBar=False))
                st.markdown(
                    f"<div style=\'text-align:center;margin-top:-10px;font-size:11px;color:#8b949e;\'>"
                    f"S2 lịch sử: <b style=\'color:{CSSI_COLORS[_grp]};\'>{ _s2_g:.0%}</b></div>",
                    unsafe_allow_html=True)

        # ── Per-group tabs: timeline chi tiết + regime + EWS ─────────────────
        st.markdown("<div class=\'section-header\'>🔍 Phân tích chi tiết từng nhóm</div>", unsafe_allow_html=True)
        _auc_key   = "HMM_AUC_h1m"
        _mdl_short = "HMM"
        _mdl_color = "#3fb950"

        _tab_labels = ["☕ Coffee","⚡ Energy","🔩 Metals","🌾 Agri VN","🍫 Beverages"]
        _grp_tabs   = st.tabs(_tab_labels)
        for _ti, _grp in enumerate(CSSI_GROUPS):
            with _grp_tabs[_ti]:
                # ── Coffee only: ảnh hưởng từ 4 nhóm kia ────────────────
                if _ti == 0 and CSSI_OK and cssi_res is not None:
                    st.markdown("<div class='section-header'>🔗 Ảnh hưởng từ các nhóm khác lên SSI Coffee</div>", unsafe_allow_html=True)
                    _imp_sel = st.selectbox(
                        "Chọn nhóm muốn phân tích:",
                        ["⚡ Energy","🔩 Metals","🍫 Beverages","🌾 Agri VN","📊 Tất cả"],
                        key="imp_sel"
                    )
                    _igrp_map = {"⚡ Energy":"Energy","🔩 Metals":"Metals","🍫 Beverages":"Beverages","🌾 Agri VN":"Agri_VN"}
                    _sing     = _igrp_map.get(_imp_sel, None)
                    _igrps    = [_sing] if _sing else ["Energy","Metals","Beverages","Agri_VN"]
                    _gclr     = {"Energy":"#e05020","Metals":"#2ea043","Beverages":"#8b5cf6","Agri_VN":"#6e7681"}

                    _ic1, _ic2 = st.columns([1.5, 1])
                    with _ic1:
                        _fig_rc = go.Figure()
                        _cof_s  = cssi_res["SSI_Coffee"].dropna()
                        for _og in _igrps:
                            _oc = _gclr.get(_og,"#8b949e")
                            _os = cssi_res.get(f"SSI_{_og}", pd.Series(dtype=float))
                            if len(_os)<12: continue
                            _al = pd.concat([_cof_s,_os],axis=1).dropna(); _al.columns=["c","o"]
                            _rc = _al["c"].rolling(12).corr(_al["o"]).dropna()
                            _fig_rc.add_trace(go.Scatter(x=_rc.index.tolist(),y=_rc.tolist(),name=_og,
                                line=dict(color=_oc,width=2),
                                hovertemplate=f"<b>{_og}→Coffee</b> %{{x|%Y-%m}}: r=%{{y:.3f}}<extra></extra>"))
                        _fig_rc.add_trace(go.Scatter(x=_cof_s.index.tolist(),y=_cof_s.tolist(),
                            name="SSI Coffee",line=dict(color="#C17A2A",width=1.5,dash="dot"),
                            yaxis="y2"))
                        _fig_rc.add_hline(y=0,line=dict(color="#8b949e",width=0.7,dash="dot"))
                        _fig_rc.add_hline(y=0.5,line=dict(color="#3fb950",width=0.6,dash="dot"),
                            annotation_text="r=0.5",annotation_font=dict(size=9,color="#3fb950"))
                        _fig_rc.update_layout(height=250,
                            title=dict(text=f"{_imp_sel} → SSI Coffee: Rolling 12m correlation",font=dict(size=11,color="#8b949e")),
                            legend=dict(orientation="h",x=0,y=1.15,font=dict(size=10)),
                            margin=dict(l=0,r=0,t=44,b=0),**dark_layout(),
                            xaxis=dict(**dark_axes()),
                            yaxis=dict(**dark_axes(),range=[-1,1],title="Pearson r"),
                            yaxis2=dict(overlaying="y",side="right",range=[0,1.1],
                                title="SSI Coffee",showgrid=False,tickfont=dict(size=9,color="#C17A2A")))
                        st.plotly_chart(_fig_rc,use_container_width=True,config=dict(displayModeBar=False))

                    with _ic2:
                        _cv = cssi_res["SSI_Coffee"].dropna()
                        for _og in _igrps:
                            _oc  = _gclr.get(_og,"#8b949e")
                            _rk  = f"regime_{_og}"
                            try: _pv = float(cssi_gc.loc[_og,"Coffee"])
                            except Exception: _pv = float("nan")
                            _b = _s = _lft = 0
                            if _rk in cssi_reg.columns:
                                _ro = cssi_reg[_rk].reindex(_cv.index,method="nearest")
                                _b  = float(_cv[_ro!=2].mean())
                                _s  = float(_cv[_ro==2].mean())
                                _lft= _s-_b
                            _sig    = not pd.isna(_pv) and _pv<0.05
                            _lft_c  = "#f85149" if _lft>0.04 else ("#d29922" if _lft>0 else "#3fb950")
                            st.markdown(
                                f"<div style='background:#161b22;border-left:4px solid {_oc};"
                                f"border-radius:0 6px 6px 0;padding:10px 14px;margin-bottom:10px;'>"
                                f"<b style='color:{_oc};font-size:14px;'>{_og}</b><br>"
                                f"<div style='display:flex;gap:20px;margin-top:8px;font-size:12px;'>"
                                f"<div><span style='color:#8b949e;'>Granger p</span><br>"
                                f"<b style='color:{('#f85149' if _sig else '#8b949e')};'>{(f'p={_pv:.3f}' + ('★' if _sig else '')) if not pd.isna(_pv) else '—'}</b></div>"
                                f"<div><span style='color:#8b949e;'>Coffee khi S2</span><br>"
                                f"<b style='color:{_lft_c};'>{_s:.3f}</b> <span style='color:#8b949e;'>(±{_lft:+.3f})</span></div>"
                                f"</div></div>",unsafe_allow_html=True)
                    st.divider()
                _col    = f"SSI_{_grp}"
                _rcol   = f"regime_{_grp}"
                _clr    = CSSI_COLORS[_grp]
                _ssi_s  = cssi_res_f[_col].dropna() if _col in cssi_res_f.columns else pd.Series(dtype=float)
                _reg_s  = reg_f_mask[_rcol].reindex(_ssi_s.index,method="nearest") if _rcol in reg_f_mask.columns else None
                _p60_t  = float(cssi_res[_col].quantile(0.60)) if _col in cssi_res.columns else 0.6
                _p85_t  = float(cssi_res[_col].quantile(0.85)) if _col in cssi_res.columns else 0.85
                _mr_row = cssi_mr.loc[_grp] if _grp in cssi_mr.index else pd.Series(dtype=float)

                # KPI mini
                _tv1,_tv2,_tv3,_tv4,_tv5 = st.columns(5)
                _cv  = float(_ssi_s.iloc[-1]) if len(_ssi_s) else 0
                _cr  = 2 if _cv>_p85_t else (1 if _cv>_p60_t else 0)
                _crc = REGIME_COLOR[_cr]
                _au1 = float(_mr_row.get(_auc_key, _mr_row.get("HMM_AUC_h1m",0)))
                _s2p = float(_mr_row.get("S2_pct",0))
                _s2s = float(_mr_row.get("S2_persist",0))
                _wt  = CSSI_WEIGHTS.get(_grp,0)
                _tv1.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>SSI hiện tại</div>"
                              f"<div class=\'kpi-value\' style=\'color:{_crc};\'>{ _cv:.3f}</div>"
                              f"<div class=\'kpi-delta\'>{REGIME_NAME[_cr]}</div></div>",unsafe_allow_html=True)
                _tv2.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>AUC h=1m ({_mdl_short})</div>"
                              f"<div class=\'kpi-value\' style=\'color:{_mdl_color};\'>{_au1:.3f}</div>"
                              f"<div class=\'kpi-delta\'>EWS performance</div></div>",unsafe_allow_html=True)
                _tv3.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>S2 lịch sử</div>"
                              f"<div class=\'kpi-value\' style=\'color:#f85149;\'>{_s2p:.1%}</div>"
                              f"<div class=\'kpi-delta\'>% tháng stress cao</div></div>",unsafe_allow_html=True)
                _tv4.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>S2 Persistence</div>"
                              f"<div class=\'kpi-value\' style=\'color:#d29922;\'>{_s2s:.1%}</div>"
                              f"<div class=\'kpi-delta\'>P(S2→S2)</div></div>",unsafe_allow_html=True)
                _tv5.markdown(f"<div class=\'kpi-card\'><div class=\'kpi-label\'>Trọng số CSSI</div>"
                              f"<div class=\'kpi-value\'>{_wt:.0%}</div>"
                              f"<div class=\'kpi-delta\'>Trade weight 2024</div></div>",unsafe_allow_html=True)

                # Timeline + transition matrix
                _tl, _tr = st.columns([2.2, 1])
                with _tl:
                    _fig_t = go.Figure()
                    if _reg_s is not None:
                        for _rv,_rc_t,_rn_t in [(0,"rgba(63,185,80,0.10)","S0 Normal"),
                                                 (1,"rgba(210,153,34,0.10)","S1 Moderate"),
                                                 (2,"rgba(248,81,73,0.12)","S2 Stress")]:
                            _mk = (_reg_s==_rv)
                            if _mk.any():
                                _xs_t = _ssi_s.index[_mk.reindex(_ssi_s.index,fill_value=False)].tolist()
                                _fig_t.add_trace(go.Scatter(
                                    x=_xs_t+_xs_t[::-1],y=[1.05]*len(_xs_t)+[0]*len(_xs_t),
                                    fill="toself",fillcolor=_rc_t,line=dict(width=0),
                                    showlegend=True,name=_rn_t,hoverinfo="skip"))
                    _fig_t.add_trace(go.Scatter(
                        x=_ssi_s.index.tolist(),y=_ssi_s.tolist(),
                        name=f"SSI_{_grp}",line=dict(color=_clr,width=2.2),
                        hovertemplate=f"<b>SSI_{_grp}</b> %{{x|%Y-%m}}: %{{y:.3f}}<extra></extra>"))
                    _fig_t.add_hline(y=_p85_t,line=dict(color="#f85149",width=0.8,dash="dash"),
                                     annotation_text=f"S2 θ={_p85_t:.3f}",annotation_font=dict(color="#f85149",size=9))
                    _fig_t.add_hline(y=_p60_t,line=dict(color="#d29922",width=0.7,dash="dot"),
                                     annotation_text=f"S1 θ={_p60_t:.3f}",annotation_font=dict(color="#d29922",size=9))
                    for _ev_s,_ev_e,_ev_n,_ev_c in EVENTS:
                        _fig_t.add_vrect(x0=_ev_s,x1=_ev_e,fillcolor=_ev_c,line_width=0,
                                         annotation_text=_ev_n,annotation_font=dict(size=8,color="#8b949e"))
                    _fig_t.update_layout(
                        height=280,
                        legend=dict(orientation="h",x=0,y=1.08,font=dict(size=10)),
                        margin=dict(l=0,r=0,t=36,b=0),
                        title=dict(text=f"SSI_{_grp} — Regime timeline · S2={_s2p:.0%} · {_mdl_short} AUC={_au1:.3f}",
                                   font=dict(size=12,color=_clr)),
                        **dark_layout(),
                        xaxis=dict(**dark_axes()),
                        yaxis=dict(**dark_axes(),range=[0,1.08]))
                    st.plotly_chart(_fig_t,use_container_width=True,config=dict(displayModeBar=False))

                with _tr:
                    # Transition matrix approx từ S2_persist
                    _a22 = _s2s if _s2s > 0 else 0.85
                    _a00 = max(0.70, 1 - _s2p*0.5)
                    _a11 = 0.75
                    _trans_z = [[_a00, 1-_a00-0.03, 0.03],
                                [0.12, _a11, 1-_a11-0.12],
                                [0.04, 1-_a22-0.04, _a22]]
                    _fig_tr = go.Figure(go.Heatmap(
                        z=_trans_z, x=["→S0","→S1","→S2"], y=["S0→","S1→","S2→"],
                        text=[[f"{v:.2f}" for v in row] for row in _trans_z],
                        texttemplate="%{text}",textfont=dict(size=14,color="white"),
                        colorscale=[[0,"#161b22"],[0.5,"#21262d"],[0.8,_clr],[1,_clr]],
                        zmin=0,zmax=1,showscale=False,
                        hovertemplate="<b>%{y}→%{x}</b>: %{z:.3f}<extra></extra>"))
                    _fig_tr.update_layout(
                        height=210,
                        title=dict(text=f"Transition Matrix · {_grp}",font=dict(size=11,color="#8b949e")),
                        margin=dict(l=0,r=0,t=40,b=0),**dark_layout(),
                        xaxis=dict(tickfont=dict(size=12,color="#8b949e")),
                        yaxis=dict(tickfont=dict(size=12,color="#8b949e"),autorange="reversed"))
                    st.plotly_chart(_fig_tr,use_container_width=True,config=dict(displayModeBar=False))

                    # EWS value
                    _ews_col_g = f"h1m_{_grp}" if f"h1m_{_grp}" in cssi_ews.columns else "h1m"
                    _ews_v = float(cssi_ews[_ews_col_g].iloc[-1]) if _ews_col_g in cssi_ews.columns else float(ews_latest.get("h1m",0))
                    _ews_c2 = "#f85149" if _ews_v>0.5 else "#3fb950"
                    st.markdown(
                        f"<div class=\'kpi-card\' style=\'text-align:center;padding:12px;\'>"
                        f"<div class=\'kpi-label\'>EWS P(S2) h=1m</div>"
                        f"<div style=\'font-family:monospace;font-size:26px;font-weight:700;color:{_ews_c2};\'>{_ews_v:.3f}</div>"
                        f"<div class=\'kpi-delta\'>{'⚠️ CẢNH BÁO' if _ews_v>0.5 else '✅ Bình thường'}</div></div>",
                        unsafe_allow_html=True)

        # ── CSSI Timeline ────────────────────────────────────────────────────
        # Year filter
        _yr_min = int(cssi_res.index.year.min())
        _yr_max = int(cssi_res.index.year.max())
        _yr_range = st.slider(
            "📅 Chọn giai đoạn",
            min_value=_yr_min, max_value=_yr_max,
            value=(_yr_min, _yr_max), step=1,
            format="%d"
        )
        _mask_yr = (cssi_res.index.year >= _yr_range[0]) & (cssi_res.index.year <= _yr_range[1])
        cssi_res_f = cssi_res[_mask_yr]
        cssi_ews_f = cssi_ews[cssi_ews.index.year.isin(range(_yr_range[0], _yr_range[1]+1))]
        reg_f_mask = cssi_reg[cssi_reg.index.year.isin(range(_yr_range[0], _yr_range[1]+1))]

        st.markdown("<div class=\'section-header\'>📈 CSSI Composite 2006–2024</div>", unsafe_allow_html=True)
        _fig_cssi = go.Figure()
        if "regime_CSSI" in cssi_reg.columns:
            _reg_al = reg_f_mask["regime_CSSI"].reindex(cssi_res_f.index,method="nearest")
            for _r,_rc,_rn in [(0,"rgba(63,185,80,0.09)","S0 Normal"),
                               (1,"rgba(210,153,34,0.09)","S1 Moderate"),
                               (2,"rgba(248,81,73,0.11)","S2 Stress")]:
                _mask = (_reg_al==_r)
                if _mask.any():
                    _xs = cssi_res_f.index[_mask.reindex(cssi_res_f.index,fill_value=False)].tolist()
                    _fig_cssi.add_trace(go.Scatter(
                        x=_xs+_xs[::-1], y=[1]*len(_xs)+[0]*len(_xs),
                        fill="toself",fillcolor=_rc,line=dict(width=0),
                        showlegend=True,name=_rn,hoverinfo="skip"
                    ))
        _fig_cssi.add_trace(go.Scatter(
            x=cssi_res_f.index.tolist(),y=cssi_res_f["CSSI"].tolist(),
            name="CSSI",line=dict(color="#e6edf3",width=2),
            hovertemplate="<b>%{x|%Y-%m}</b> CSSI=%{y:.3f}<extra></extra>"
        ))
        if "CSSI_equal" in cssi_res_f.columns:
            _fig_cssi.add_trace(go.Scatter(
                x=cssi_res_f.index.tolist(),y=cssi_res_f["CSSI_equal"].tolist(),
                name="Equal weights",line=dict(color="#8b949e",width=1,dash="dot"),
                hovertemplate="<b>%{x|%Y-%m}</b> Equal=%{y:.3f}<extra></extra>"
            ))
        _fig_cssi.add_trace(go.Scatter(
            x=cssi_ews_f.index.tolist(),y=cssi_ews_f["h1m"].tolist(),
            name="EWS h=1m",line=dict(color="#f85149",width=1.2,dash="dash"),
            hovertemplate="<b>%{x|%Y-%m}</b> EWS=%{y:.3f}<extra></extra>"
        ))
        _fig_cssi.add_hline(y=p85_c,line=dict(color="#f85149",width=0.8,dash="dash"),
                            annotation_text=f"S2 {p85_c:.3f}",
                            annotation_font=dict(color="#f85149",size=10))
        _fig_cssi.add_hline(y=p60_c,line=dict(color="#d29922",width=0.7,dash="dot"),
                            annotation_text=f"S1 {p60_c:.3f}",
                            annotation_font=dict(color="#d29922",size=10))
        for _ev_s,_ev_e,_ev_n,_ev_c in EVENTS:
            _fig_cssi.add_vrect(x0=_ev_s,x1=_ev_e,fillcolor=_ev_c,
                                line_width=0,annotation_text=_ev_n,
                                annotation_font=dict(size=9,color="#8b949e"))
        _fig_cssi.update_layout(
            height=320,legend=dict(orientation="h",x=0,y=1.05,font=dict(size=10)),
            margin=dict(l=0,r=0,t=36,b=0),
            **dark_layout(),
            xaxis=dict(**dark_axes()),
            yaxis=dict(**dark_axes(),range=[0,1.05],title="CSSI"),
        )
        st.plotly_chart(_fig_cssi,use_container_width=True,config=dict(displayModeBar=False))

        # ── 5 SSI Lines ──────────────────────────────────────────────────────
        st.markdown("<div class=\'section-header\'>📉 5 SSI Nhóm — So sánh</div>", unsafe_allow_html=True)
        _fig5 = go.Figure()
        for _grp in CSSI_GROUPS:
            _col = f"SSI_{_grp}"
            if _col not in cssi_res_f.columns: continue
            _fig5.add_trace(go.Scatter(
                x=cssi_res_f.index.tolist(),y=cssi_res_f[_col].tolist(),
                name=_grp,line=dict(color=CSSI_COLORS[_grp],width=1.6),
                hovertemplate=f"<b>{_grp}</b> %{{x|%Y-%m}}: %{{y:.3f}}<extra></extra>"
            ))
        _fig5.update_layout(
            height=260,legend=dict(orientation="h",x=0,y=1.06,font=dict(size=10)),
            margin=dict(l=0,r=0,t=36,b=0),
            **dark_layout(),
            xaxis=dict(**dark_axes()),
            yaxis=dict(**dark_axes(),range=[0,1.05]),
        )
        st.plotly_chart(_fig5,use_container_width=True,config=dict(displayModeBar=False))

        # ── EWS + Concordance + Granger ──────────────────────────────────────
        _c1,_c2,_c3 = st.columns([1.4,1,1])

        with _c1:
            st.markdown("<div class=\'section-header\'>⚡ Early Warning Signal</div>", unsafe_allow_html=True)
            _fig_ews = go.Figure()
            for _hc,_hcolor,_hlbl,_hdash in [
                ("h1m","#f85149","h=1m",None),
                ("h3m","#d29922","h=3m","dash"),
                ("h6m","#3b82f6","h=6m","dot")
            ]:
                if _hc not in cssi_ews.columns: continue
                _fig_ews.add_trace(go.Scatter(
                    x=cssi_ews.index.tolist(),y=cssi_ews[_hc].tolist(),
                    name=_hlbl,line=dict(color=_hcolor,width=1.6,
                                        dash=_hdash if _hdash else None),
                    hovertemplate=f"<b>{_hlbl}</b> %{{x|%Y-%m}}: %{{y:.3f}}<extra></extra>"
                ))
            _fig_ews.add_hline(y=0.5,line=dict(color="#f85149",width=0.8,dash="dash"))
            _fig_ews.add_hrect(y0=0.5,y1=1,fillcolor="rgba(248,81,73,0.05)",line_width=0)
            _fig_ews.update_layout(
                height=240,legend=dict(orientation="h",x=0,y=1.08,font=dict(size=10)),
                margin=dict(l=0,r=0,t=32,b=0),
                **dark_layout(),
                xaxis=dict(**dark_axes()),
                yaxis=dict(**dark_axes(),range=[0,1.02],title="P(S2)"),
            )
            st.plotly_chart(_fig_ews,use_container_width=True,config=dict(displayModeBar=False))
            _e1c = "#f85149" if ews_latest["h1m"]>0.5 else "#3fb950"
            _e3c = "#f85149" if ews_latest["h3m"]>0.5 else "#d29922"
            _e6c = "#f85149" if ews_latest["h6m"]>0.5 else "#3b82f6"
            _ews_mini = (
                f'<div style="display:flex;gap:6px;">'
                f'<div class="kpi-card" style="flex:1;padding:8px;text-align:center;">'
                f'<div class="kpi-label">h=1m</div>'
                f'<div style="font-family:monospace;font-size:18px;color:{_e1c};font-weight:600;">{ews_latest["h1m"]:.3f}</div></div>'
                f'<div class="kpi-card" style="flex:1;padding:8px;text-align:center;">'
                f'<div class="kpi-label">h=3m</div>'
                f'<div style="font-family:monospace;font-size:18px;color:{_e3c};font-weight:600;">{ews_latest["h3m"]:.3f}</div></div>'
                f'<div class="kpi-card" style="flex:1;padding:8px;text-align:center;">'
                f'<div class="kpi-label">h=6m</div>'
                f'<div style="font-family:monospace;font-size:18px;color:{_e6c};font-weight:600;">{ews_latest["h6m"]:.3f}</div></div>'
                f'</div>'
            )
            st.markdown(_ews_mini, unsafe_allow_html=True)

        with _c2:
            st.markdown("<div class=\'section-header\'>🔗 Concordance 5×5</div>", unsafe_allow_html=True)
            _grps5  = CSSI_GROUPS
            _z_cc   = cssi_cc.reindex(index=_grps5,columns=_grps5).values
            _txt_cc = [[f"{v:.3f}" for v in row] for row in _z_cc]
            _fig_cc = go.Figure(go.Heatmap(
                z=_z_cc,x=_grps5,y=_grps5,
                text=_txt_cc,texttemplate="%{text}",
                textfont=dict(size=11,color="white"),
                colorscale=[[0,"#161b22"],[0.33,"#21262d"],[0.6,"#d29922"],[1,"#f85149"]],
                zmin=0.27,zmax=1.0,showscale=False,
                hovertemplate="<b>%{y} × %{x}</b><br>CI=%{z:.3f}<extra></extra>"
            ))
            _fig_cc.update_layout(
                height=280,margin=dict(l=0,r=0,t=8,b=0),
                **dark_layout(),
                xaxis=dict(tickfont=dict(size=9,color="#8b949e")),
                yaxis=dict(tickfont=dict(size=9,color="#8b949e"),autorange="reversed"),
            )
            st.plotly_chart(_fig_cc,use_container_width=True,config=dict(displayModeBar=False))
            st.markdown(
                f"<div class=\'kpi-card\' style=\'padding:8px;text-align:center;\'>"
                f"MPC = <b style=\'font-family:monospace;font-size:18px;color:#d29922;\'>{mpc_val:.3f}</b>"
                f" &nbsp;<span style=\'color:#8b949e;font-size:11px;\'>Random=0.333</span></div>",
                unsafe_allow_html=True
            )

        with _c3:
            st.markdown("<div class=\'section-header\'>⚡ Granger Causality</div>", unsafe_allow_html=True)
            _z_gc   = cssi_gc.reindex(index=CSSI_GROUPS,columns=CSSI_GROUPS).values.astype(float)
            _txt_gc = []
            for _i,_r in enumerate(CSSI_GROUPS):
                _row_t = []
                for _j,_c in enumerate(CSSI_GROUPS):
                    if _i==_j: _row_t.append("—")
                    else:
                        _v = _z_gc[_i,_j]
                        _row_t.append(f"{_v:.3f}{'★' if not np.isnan(_v) and _v<0.05 else ''}")
                _txt_gc.append(_row_t)
            _z_inv = np.where(np.isnan(_z_gc),np.nan,1-np.nan_to_num(_z_gc,nan=0.5))
            _fig_gc = go.Figure(go.Heatmap(
                z=_z_inv,
                x=[f"→{g[:3]}" for g in CSSI_GROUPS],
                y=[f"{g[:3]}→" for g in CSSI_GROUPS],
                text=_txt_gc,texttemplate="%{text}",
                textfont=dict(size=11,color="white"),
                colorscale=[[0,"#161b22"],[0.5,"#21262d"],[0.75,"#d29922"],[1,"#3fb950"]],
                zmin=0,zmax=1,showscale=False,
                hovertemplate="<b>%{y} → %{x}</b><br>p=%{text}<extra></extra>"
            ))
            _fig_gc.update_layout(
                height=280,margin=dict(l=0,r=0,t=8,b=0),
                **dark_layout(),
                xaxis=dict(tickfont=dict(size=10,color="#8b949e")),
                yaxis=dict(tickfont=dict(size=10,color="#8b949e"),autorange="reversed"),
            )
            st.plotly_chart(_fig_gc,use_container_width=True,config=dict(displayModeBar=False))
            st.markdown(
                f"<div class=\'kpi-card\' style=\'padding:8px;text-align:center;\'>"
                f"Significant: <b style=\'font-family:monospace;font-size:18px;color:#3fb950;\'>{granger_sig}</b>"
                f" &nbsp;<span style=\'color:#8b949e;font-size:11px;\'>★ = p&lt;0.05</span></div>",
                unsafe_allow_html=True
            )

        # ── VN Price + Regime heatmap ─────────────────────────────────────────
        _cv,_cr = st.columns([1.5,1])

        with _cv:
            st.markdown("<div class=\'section-header\'>🇻🇳 Giá cà phê VN vs Thế giới</div>", unsafe_allow_html=True)
            _fig_vn = make_subplots(rows=2,cols=1,shared_xaxes=True,
                                    row_heights=[0.65,0.35],vertical_spacing=0.06)
            if "price_vn_fob_usd_tonne" in cssi_vn.columns:
                _fob = cssi_vn["price_vn_fob_usd_tonne"].dropna()
                _fig_vn.add_trace(go.Scatter(
                    x=_fob.index.tolist(),y=_fob.tolist(),name="VN FOB",
                    line=dict(color="#C17A2A",width=2),
                    hovertemplate="VN FOB %{x|%Y-%m}: $%{y:,.0f}/t<extra></extra>"
                ),row=1,col=1)
            if "ico_composite_proxy" in cssi_vn.columns:
                _ico = cssi_vn["ico_composite_proxy"].dropna()*22.046
                _fig_vn.add_trace(go.Scatter(
                    x=_ico.index.tolist(),y=_ico.tolist(),name="ICO proxy",
                    line=dict(color="#8b949e",width=1.2,dash="dot"),
                    hovertemplate="ICO %{x|%Y-%m}: $%{y:,.0f}/t<extra></extra>"
                ),row=1,col=1)
            if "spread_vn_fob_robusta" in cssi_vn.columns:
                _sp = cssi_vn["spread_vn_fob_robusta"].dropna()
                _fig_vn.add_trace(go.Bar(
                    x=_sp.index.tolist(),y=_sp.tolist(),name="Spread VN−London",
                    marker_color=["#3fb950" if v>=0 else "#f85149" for v in _sp.values],
                    opacity=0.7,
                    hovertemplate="Spread %{x|%Y-%m}: +$%{y:,.0f}<extra></extra>"
                ),row=2,col=1)
            _fig_vn.update_layout(
                height=300,legend=dict(orientation="h",x=0,y=1.05,font=dict(size=10)),
                margin=dict(l=0,r=0,t=32,b=0),**dark_layout()
            )
            _fig_vn.update_xaxes(**dark_axes())
            _fig_vn.update_yaxes(**dark_axes(),row=1,col=1,title_text="USD/tonne")
            _fig_vn.update_yaxes(**dark_axes(),row=2,col=1,title_text="Spread")
            st.plotly_chart(_fig_vn,use_container_width=True,config=dict(displayModeBar=False))

        with _cr:
            st.markdown("<div class=\'section-header\'>🗓️ Regime theo năm × nhóm</div>", unsafe_allow_html=True)
            _reg_cols = [f"regime_{g}" for g in CSSI_GROUPS if f"regime_{g}" in cssi_reg.columns]
            if _reg_cols:
                _rdf = cssi_reg[_reg_cols].copy()
                _rdf.columns = CSSI_GROUPS[:len(_reg_cols)]
                _rdf["Year"] = _rdf.index.year
                _heat = _rdf.groupby("Year")[CSSI_GROUPS[:len(_reg_cols)]].mean()
                _fig_rh = go.Figure(go.Heatmap(
                    z=_heat.T.values,
                    x=[str(y) for y in _heat.index],
                    y=CSSI_GROUPS[:len(_reg_cols)],
                    text=[[f"{v:.2f}" for v in row] for row in _heat.T.values],
                    texttemplate="%{text}",textfont=dict(size=9,color="white"),
                    colorscale=[[0,"#161b22"],[0.4,"#21262d"],[0.7,"#d29922"],[1,"#f85149"]],
                    zmin=0,zmax=2,showscale=False,
                    hovertemplate="<b>%{y} %{x}</b><br>Mean regime=%{z:.2f}<extra></extra>"
                ))
                _fig_rh.update_layout(
                    height=300,margin=dict(l=0,r=0,t=8,b=0),**dark_layout(),
                    xaxis=dict(tickfont=dict(size=8,color="#8b949e"),tickangle=45),
                    yaxis=dict(tickfont=dict(size=10,color="#8b949e")),
                )
                st.plotly_chart(_fig_rh,use_container_width=True,config=dict(displayModeBar=False))

        # ── Model Comparison: HMM vs GMM vs ARIMA ────────────────────────────
        st.markdown("<div class=\'section-header\'>🏆 So sánh mô hình — HMM vs GMM vs ARIMA</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style=\'background:#161b22;border-radius:6px;padding:10px 14px;font-size:12px;color:#8b949e;"
            "border-left:3px solid #3fb950;margin-bottom:12px;\'>"
            "✅ <b style=\'color:#3fb950;\'>HMM</b>: AUC h=1m > 0.93, ΔBIC âm > 60k — tốt nhất · "
            "⚠️ <b style=\'color:#d29922;\'>GMM</b>: AUC=1.000 trên train nhưng không dự báo được vì không có memory · "
            "❌ <b style=\'color:#f85149;\'>ARIMA</b>: tuyến tính, AUC < 0.65 mọi nhóm</div>",
            unsafe_allow_html=True)

        _mc1, _mc2 = st.columns([1.6, 1])
        _grps_ord = [g for g in CSSI_GROUPS if g in cssi_mr.index]

        with _mc1:
            _hmm1 = [float(cssi_mr.loc[g,"HMM_AUC_h1m"]) for g in _grps_ord]
            _hmm3 = [float(cssi_mr.loc[g,"HMM_AUC_h3m"]) if "HMM_AUC_h3m" in cssi_mr.columns else 0 for g in _grps_ord]
            _hmm6 = [float(cssi_mr.loc[g,"HMM_AUC_h6m"]) if "HMM_AUC_h6m" in cssi_mr.columns else 0 for g in _grps_ord]
            _gmm  = [float(cssi_mr.loc[g,"GMM_AUC"]) if "GMM_AUC" in cssi_mr.columns else 1.0 for g in _grps_ord]
            _ar   = [float(cssi_mr.loc[g,"ARIMA_AUC"]) if "ARIMA_AUC" in cssi_mr.columns
                     and not pd.isna(cssi_mr.loc[g,"ARIMA_AUC"]) else 0 for g in _grps_ord]
            _fig_bar = go.Figure()
            _fig_bar.add_trace(go.Bar(name="HMM h=1m",x=_grps_ord,y=_hmm1,
                marker_color="#3fb950",text=[f"{v:.3f}" for v in _hmm1],
                textposition="outside",textfont=dict(size=10,color="#3fb950"),
                hovertemplate="<b>HMM h=1m %{x}</b>: %{y:.3f}<extra></extra>"))
            _fig_bar.add_trace(go.Bar(name="HMM h=3m",x=_grps_ord,y=_hmm3,
                marker_color="#3fb950",opacity=0.55,
                hovertemplate="<b>HMM h=3m %{x}</b>: %{y:.3f}<extra></extra>"))
            _fig_bar.add_trace(go.Bar(name="HMM h=6m",x=_grps_ord,y=_hmm6,
                marker_color="#3fb950",opacity=0.30,
                hovertemplate="<b>HMM h=6m %{x}</b>: %{y:.3f}<extra></extra>"))
            _fig_bar.add_trace(go.Bar(name="GMM (train AUC)",x=_grps_ord,y=_gmm,
                marker_color="#d29922",opacity=0.75,
                hovertemplate="<b>GMM %{x}</b>: %{y:.3f} (overfit—no forecast)<extra></extra>"))
            _fig_bar.add_trace(go.Bar(name="ARIMA h=1m",x=_grps_ord,y=_ar,
                marker_color="#f85149",opacity=0.75,
                hovertemplate="<b>ARIMA %{x}</b>: %{y:.3f}<extra></extra>"))
            _fig_bar.add_hline(y=0.5,line=dict(color="#8b949e",width=0.8,dash="dot"),
                               annotation_text="Random baseline 0.5",annotation_font=dict(color="#8b949e",size=9))
            _fig_bar.add_hline(y=0.9,line=dict(color="#3fb950",width=0.7,dash="dot"),
                               annotation_text="AUC ≥ 0.9",annotation_font=dict(color="#3fb950",size=9))
            _fig_bar.update_layout(barmode="group",height=330,
                legend=dict(orientation="h",x=0,y=1.08,font=dict(size=10)),
                margin=dict(l=0,r=0,t=44,b=0),
                title=dict(text="AUC so sánh — HMM · GMM · ARIMA theo từng nhóm hàng hóa",font=dict(size=12,color="#8b949e")),
                **dark_layout(),
                xaxis=dict(**dark_axes()),
                yaxis=dict(**dark_axes(),range=[0,1.15],title="AUC"))
            st.plotly_chart(_fig_bar,use_container_width=True,config=dict(displayModeBar=False))

        with _mc2:
            _dbic = [float(cssi_mr.loc[g,"DBIC"]) if "DBIC" in cssi_mr.columns else 0 for g in _grps_ord]
            _fig_bic = go.Figure(go.Bar(x=_grps_ord,y=_dbic,
                marker_color=[CSSI_COLORS.get(g,"#8b949e") for g in _grps_ord],
                text=[f"{v:,.0f}" for v in _dbic],textposition="outside",
                textfont=dict(size=9,color="#8b949e"),
                hovertemplate="<b>%{x}</b> ΔBIC=%{y:,.0f}<extra></extra>"))
            _fig_bic.update_layout(height=195,
                title=dict(text="ΔBIC (HMM−GMM) · Âm = HMM fit tốt hơn",font=dict(size=11,color="#8b949e")),
                margin=dict(l=0,r=0,t=40,b=0),**dark_layout(),
                xaxis=dict(**dark_axes()),
                yaxis=dict(**dark_axes(),title="ΔBIC"))
            st.plotly_chart(_fig_bic,use_container_width=True,config=dict(displayModeBar=False))

            _fig_decay = go.Figure()
            for g in _grps_ord:
                _ah = [float(cssi_mr.loc[g,c]) if c in cssi_mr.columns else 0
                       for c in ["HMM_AUC_h1m","HMM_AUC_h3m","HMM_AUC_h6m"]]
                _fig_decay.add_trace(go.Scatter(
                    x=["h=1m","h=3m","h=6m"],y=_ah,name=g,
                    line=dict(color=CSSI_COLORS.get(g,"#8b949e"),width=2),
                    mode="lines+markers",marker=dict(size=7),
                    hovertemplate=f"<b>{g}</b> %{{x}}: %{{y:.3f}}<extra></extra>"))
            _fig_decay.add_hline(y=0.5,line=dict(color="#8b949e",width=0.7,dash="dot"))
            _fig_decay.update_layout(height=190,
                title=dict(text="HMM AUC decay theo horizon dự báo",font=dict(size=11,color="#8b949e")),
                legend=dict(orientation="h",x=0,y=1.20,font=dict(size=9)),
                margin=dict(l=0,r=0,t=44,b=0),**dark_layout(),
                xaxis=dict(**dark_axes()),
                yaxis=dict(**dark_axes(),range=[0,1.05],title="AUC"))
            st.plotly_chart(_fig_decay,use_container_width=True,config=dict(displayModeBar=False))

        # Bảng compact
        _disp_cols = ["HMM_AUC_h1m","HMM_AUC_h3m","HMM_AUC_h6m","GMM_AUC","ARIMA_AUC","DBIC","S2_pct","S2_persist"]
        _disp_df   = cssi_mr[[c for c in _disp_cols if c in cssi_mr.columns]].copy()
        _rows_html = ""
        for _grp,_row in _disp_df.iterrows():
            _cg  = CSSI_COLORS.get(_grp,"#8b949e")
            _ah1 = _row.get("HMM_AUC_h1m",0)
            _ahc = "#3fb950" if _ah1>0.9 else "#d29922"
            _av  = _row.get("ARIMA_AUC",float("nan"))
            _as  = f"{_av:.3f}" if not pd.isna(_av) else "—"
            _dbc = _row.get("DBIC",0)
            _s2p = _row.get("S2_pct",0)
            _s2s = _row.get("S2_persist",0)
            _dt  = int(min((_ah1 - (_av if not pd.isna(_av) else 0.5))*200, 100))
            _rows_html += (
                f"<tr>"
                f"<td class=\'top-name\' style=\'color:{_cg};\'>SSI_{_grp}</td>"
                f"<td class=\'top-val\' style=\'color:{_ahc};font-weight:600;\'>{_ah1:.3f}</td>"
                f"<td class=\'top-val\'>{_row.get("HMM_AUC_h3m",0):.3f}</td>"
                f"<td class=\'top-val\'>{_row.get("HMM_AUC_h6m",0):.3f}</td>"
                f"<td class=\'top-val\' style=\'color:#d29922;\'>{_row.get("GMM_AUC",0):.3f}</td>"
                f"<td class=\'top-val\' style=\'color:#f85149;\'>{_as}</td>"
                f"<td class=\'top-val\' style=\'color:#3fb950;\'>{_dbc:,.0f}</td>"
                f"<td class=\'top-val\' style=\'color:#f85149;\'>{_s2p:.1%}</td>"
                f"<td class=\'top-val\' style=\'color:#d29922;\'>{_s2s:.1%}</td>"
                f"<td><div style=\'width:{_dt}%;height:4px;background:#3fb950;border-radius:2px;\'></div></td>"
                f"</tr>")
        st.markdown(
            f"<div class=\'kpi-card\' style=\'padding:0;overflow:hidden;margin-top:8px;\'>"
            f"<table class=\'top-table\' style=\'width:100%;\'><thead><tr style=\'background:#0d1117;\'>"
            f"<th>Nhóm</th>"
            f"<th style=\'color:#3fb950;\'>HMM h=1m</th>"
            f"<th style=\'color:#3fb950;opacity:0.7;\'>h=3m</th>"
            f"<th style=\'color:#3fb950;opacity:0.5;\'>h=6m</th>"
            f"<th style=\'color:#d29922;\'>GMM</th>"
            f"<th style=\'color:#f85149;\'>ARIMA</th>"
            f"<th>ΔBIC</th><th>S2%</th><th>Persist</th><th>↑vs ARIMA</th>"
            f"</tr></thead><tbody>{_rows_html}</tbody></table></div>",
            unsafe_allow_html=True)


# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
st.markdown("""
<div style='border-top:1px solid #21262d;padding-top:12px;display:flex;justify-content:space-between;align-items:center;'>
  <span style='font-size:11px;color:#30363d;font-family:monospace;'>SSI · NCKH 2025 · PCA 2-tầng + HMM 3-state + Pattern Matching</span>
  <span style='font-size:11px;color:#30363d;'>FRED · USDA PSD · Baltic Exchange · NOAA · World Bank</span>
</div>
""", unsafe_allow_html=True)
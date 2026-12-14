import math

import altair as alt
import pandas as pd
import streamlit as st

from core import FEATURES, LABELS, drivers, load_data, predict, train

st.set_page_config(page_title="SoleMate Return Radar", page_icon="👟", layout="wide")

INK, VOLT = "#16213E", "#C8F031"
LOW, MID, HIGH = "#1F9D8B", "#E9A23B", "#E4572E"
MUTED, GRID = "#6B7790", "#D5DBE6"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'DM Sans', sans-serif; }}
h1, h2, h3, .rr-display {{ font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.02em; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
.rr-hero {{ background: {INK}; color: #fff; border-radius: 22px; padding: 34px 38px; margin-bottom: 22px; }}
.rr-hero h1 {{ color: {VOLT}; font-size: 2.7rem; margin: 0 0 6px 0; font-weight: 800; }}
.rr-hero p {{ color: #C9D2E6; font-size: 1.05rem; margin: 0; max-width: 620px; line-height: 1.5; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: #fff; border-radius: 18px; border: 1px solid {GRID}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 700; font-size: 1rem; }}
.rr-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }}
.rr-kpi {{ background: #fff; border: 1px solid {GRID}; border-radius: 16px; padding: 18px 20px; }}
.rr-kpi b {{ display: block; font-family: 'Bricolage Grotesque'; font-size: 1.9rem; color: {INK}; }}
.rr-kpi span {{ color: {MUTED}; font-size: .9rem; }}
.rr-pill {{ display: inline-block; padding: 6px 16px; border-radius: 99px; font-weight: 700; color: #fff; }}
.rr-verdict {{ text-align: center; margin-top: -6px; }}
.rr-verdict p {{ color: {MUTED}; margin: 10px 0 0 0; }}
.rr-drv {{ display: grid; grid-template-columns: 1.3fr 2fr 1fr; gap: 10px; align-items: center; margin: 9px 0; font-size: .93rem; }}
.rr-track {{ position: relative; height: 10px; background: #EEF1F6; border-radius: 6px; }}
.rr-track i {{ position: absolute; top: 0; height: 10px; border-radius: 6px; }}
.rr-track em {{ position: absolute; left: 50%; top: -3px; width: 2px; height: 16px; background: {INK}; opacity: .35; }}
.rr-note {{ background: #F5F8E6; border-left: 4px solid {VOLT}; border-radius: 8px; padding: 12px 16px; color: {INK}; }}
@media (max-width: 760px) {{ .rr-kpis {{ grid-template-columns: repeat(2, 1fr); }} .rr-hero h1 {{ font-size: 2rem; }} }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_model(_df):
    return train(_df)


df = get_data()
info = get_model(df)
base = info["base_rate"]


def band(p):
    r = p / base
    if r < 0.7:
        return "Lower than usual", LOW
    if r > 1.5:
        return "High risk", HIGH
    return "Around average", MID


def gauge_svg(p, color):
    R, CX, CY, MAXP = 120, 150, 150, 0.30

    def pt(f, r):
        t = math.pi * min(max(f, 0), 1)
        return CX - r * math.cos(t), CY - r * math.sin(t)

    def arc(f1, f2, c):
        x1, y1 = pt(f1, R)
        x2, y2 = pt(f2, R)
        return f"<path d='M{x1:.1f} {y1:.1f} A{R} {R} 0 0 1 {x2:.1f} {y2:.1f}' stroke='{c}' stroke-width='20' fill='none'/>"

    lo, hi = 0.7 * base / MAXP, 1.5 * base / MAXP
    f = p / MAXP
    nx, ny = pt(f, R - 30)
    tx1, ty1 = pt(base / MAXP, R + 12)
    tx2, ty2 = pt(base / MAXP, R + 24)
    lx, ly = pt(base / MAXP, R + 38)
    return (
        "<svg viewBox='0 0 300 215' width='100%' style='max-width:360px;display:block;margin:0 auto'>"
        + arc(0, lo, LOW) + arc(lo, hi, MID) + arc(hi, 1, HIGH)
        + f"<line x1='{tx1:.1f}' y1='{ty1:.1f}' x2='{tx2:.1f}' y2='{ty2:.1f}' stroke='{INK}' stroke-width='2'/>"
        + f"<text x='{lx:.1f}' y='{ly:.1f}' font-size='11' fill='{MUTED}' text-anchor='middle'>avg {base:.0%}</text>"
        + f"<line x1='{CX}' y1='{CY}' x2='{nx:.1f}' y2='{ny:.1f}' stroke='{INK}' stroke-width='4' stroke-linecap='round'/>"
        + f"<circle cx='{CX}' cy='{CY}' r='9' fill='{INK}'/>"
        + f"<text x='{CX}' y='203' font-size='40' font-weight='800' fill='{color}' text-anchor='middle' "
          f"font-family='Bricolage Grotesque, sans-serif'>{p:.1%}</text>"
        + f"<text x='10' y='172' font-size='11' fill='{MUTED}'>0%</text>"
        + f"<text x='290' y='172' font-size='11' fill='{MUTED}' text-anchor='end'>30%</text>"
        + "</svg>"
    )


def driver_rows(items):
    rows = ""
    for feat, val, push in items:
        w = min(abs(push) / 1.0, 1.0) * 50
        if abs(push) < 0.05:
            bar, txt, col = "", "no effect", MUTED
        elif push > 0:
            bar, txt, col = f"<i style='left:50%;width:{w:.0f}%;background:{HIGH}'></i>", "raises risk", HIGH
        else:
            bar, txt, col = f"<i style='left:{50 - w:.0f}%;width:{w:.0f}%;background:{LOW}'></i>", "lowers risk", LOW
        rows += (f"<div class='rr-drv'><div><b>{LABELS[feat]}</b><br><span style='color:{MUTED}'>{val}</span></div>"
                 f"<div class='rr-track'><em></em>{bar}</div><div style='color:{col};font-weight:700'>{txt}</div></div>")
    return rows


def style_chart(c, h=300):
    return (c.properties(height=h)
             .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E6EAF2", domain=False, labelFont="DM Sans", titleFont="DM Sans")
             .configure_view(strokeWidth=0).configure(background="#FFFFFF"))


# ---------- Hero ----------
st.markdown(
    "<div class='rr-hero'><h1>SoleMate Return Radar</h1>"
    "<p>Pick a city, product and discount to see how likely an order is to be returned, before it ships.</p></div>",
    unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Check an order", "What the data shows", "About the model"])

# ---------- Tab 1 ----------
with tab1:
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Order details")
            city = st.selectbox("City", info["levels"]["city"])
            category = st.selectbox("Product category", info["levels"]["product_category"])
            disc_opts = [int(x[:-1]) for x in info["levels"]["discount_pct"]]
            discount = st.select_slider("Discount (%)", options=disc_opts, value=10)

        p = predict(info, city, discount, category)
        items = drivers(info, city, discount, category)
        with st.container(border=True):
            st.subheader("What is moving this score")
            st.markdown(driver_rows(items), unsafe_allow_html=True)
            st.caption("Compared with a typical SoleMate order. Based on past returns in this dataset.")

    with right:
        label, color = band(p)
        with st.container(border=True):
            st.subheader("Return risk")
            st.markdown(gauge_svg(p, color), unsafe_allow_html=True)
            st.markdown(
                f"<div class='rr-verdict'><span class='rr-pill' style='background:{color}'>{label}</span>"
                f"<p>{p / base:.1f}× the average return rate of {base:.0%}</p></div>", unsafe_allow_html=True)

        top = items[0]
        if p / base > 1.5:
            tip = {"discount_pct": f"A {discount}% discount goes with more returns. Test capping it at 10% for {city}.",
                   "city": f"Orders from {city} come back more often. Add size and fit guidance at checkout.",
                   "product_category": f"{category} is returned more often than other products. Check size charts and photos."}[top[0]]
        elif p / base < 0.7:
            tip = "No action needed. This combination has a low return history."
        else:
            tip = "Close to the store average. Keep monitoring this segment."
        st.markdown(f"<div class='rr-note' style='margin-top:14px'><b>Suggestion:</b> {tip}</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader(f"How discount changes risk in {city} for {category}")
        sc = pd.DataFrame({"Discount": [f"{d}%" for d in disc_opts],
                           "Risk": [predict(info, city, d, category) for d in disc_opts]})
        sc["chosen"] = sc["Discount"] == f"{discount}%"
        bars = alt.Chart(sc).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=54).encode(
            x=alt.X("Discount:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Risk:Q", axis=alt.Axis(format="%", title="Predicted return risk")),
            color=alt.condition("datum.chosen", alt.value(INK), alt.value("#B7C0D4")),
            tooltip=["Discount", alt.Tooltip("Risk:Q", format=".1%")])
        avg = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(color=HIGH, strokeDash=[5, 4]).encode(y="y:Q")
        st.altair_chart(style_chart(bars + avg, 260), width="stretch")
        st.caption(f"Dashed line: store average ({base:.0%}).")

# ---------- Tab 2 ----------
with tab2:
    ret = df[df["returned_flag"] == 1]
    kpis = [(f"{len(df):,}", "Orders"), (f"{len(ret):,}", "Returned orders"), (f"{base:.0%}", "Return rate"),
            (f"₹{ret['order_amount_inr'].sum():,.0f}", "Revenue in returned orders")]
    st.markdown("<div class='rr-kpis'>" + "".join(f"<div class='rr-kpi'><b>{a}</b><span>{b}</span></div>" for a, b in kpis) + "</div>",
                unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    def rate_chart(col, title, order=None):
        g = df.groupby(col)["returned_flag"].agg(rate="mean", orders="count").reset_index()
        g[col] = g[col].astype(str)
        ch = alt.Chart(g).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X(f"{col}:N", sort=order or "-y", axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("rate:Q", axis=alt.Axis(format="%", title="Return rate")),
            color=alt.Color("rate:Q", scale=alt.Scale(range=["#B7C0D4", HIGH]), legend=None),
            tooltip=[col, alt.Tooltip("rate:Q", format=".1%"), "orders"])
        return style_chart(ch, 280)
    with c1, st.container(border=True):
        st.subheader("Return rate by city")
        st.altair_chart(rate_chart("city", ""), width="stretch")
    with c2, st.container(border=True):
        st.subheader("Return rate by discount")
        st.altair_chart(rate_chart("discount_pct", "", order=sorted(df["discount_pct"].astype(str).unique(), key=int)), width="stretch")

    with st.container(border=True):
        st.subheader("City and discount together")
        h = df.groupby(["city", "discount_pct"])["returned_flag"].agg(rate="mean", orders="count").reset_index()
        h["discount_pct"] = h["discount_pct"].astype(str) + "%"
        h["label"] = (h["rate"] * 100).round(0).astype(int).astype(str) + "%"
        order_d = [f"{d}%" for d in sorted(df["discount_pct"].unique())]
        base_h = alt.Chart(h).encode(x=alt.X("discount_pct:N", sort=order_d, title="Discount", axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("city:N", title=None))
        rect = base_h.mark_rect(cornerRadius=6).encode(
            color=alt.Color("rate:Q", scale=alt.Scale(range=["#EEF1F6", HIGH]), legend=None),
            tooltip=["city", "discount_pct", alt.Tooltip("rate:Q", format=".1%"), "orders"])
        txt = base_h.mark_text(font="DM Sans", fontWeight="bold", color=INK).encode(text="label:N")
        st.altair_chart(style_chart(rect + txt, 280), width="stretch")
        st.caption("Each cell is small (often under 30 orders), so read the pattern, not single cells.")

# ---------- Tab 3 ----------
with tab3:
    a, b, c = st.columns(3)
    for col, big, small in [(a, f"{info['auc_mean']:.2f}", f"ROC-AUC (5×5 cross-validation, ±{info['auc_std']:.2f})"),
                            (b, f"{info['capture_top20']:.0%}", "of returns caught in the riskiest 20% of orders"),
                            (c, "20%", "would be 20% if we picked orders at random")]:
        col.markdown(f"<div class='rr-kpi'><b>{big}</b><span>{small}</span></div>", unsafe_allow_html=True)
    st.markdown("")
    with st.container(border=True):
        st.markdown(f"""
**Goal:** predict whether an order will be returned (Yes or No) and show the probability.

**Model:** logistic regression on three inputs: {", ".join(LABELS[f].lower() for f in FEATURES)}. It trains when the app starts, so no saved model file is needed.

**Why only three inputs:** channel, customer segment, quantity and month were tested. On 500 orders they added noise and lowered the cross-validated score.

**How to read it:** the score is a modest improvement over guessing, not a precise forecast. Only 50 orders were returned, so individual results can shift when new data arrives. Use it to rank segments and test discount rules, not to block single orders.

**Next step to improve it:** add fields known at order time, such as size, payment mode (COD or prepaid) and delivery days, and retrain on more orders.
""")
    with st.expander("View the data"):
        st.dataframe(df.drop(columns=["returned_flag"]).head(50), width="stretch")

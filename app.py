import json
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
from gtts import gTTS
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(page_title="SwiftCash Exchange", layout="wide")


@st.cache_data
def load_translations():
    with open("translations.json", "r", encoding="utf-8") as f:
        return json.load(f)


TRANSLATIONS = load_translations()

SAMPLE_INVOICES = [
    {
        "invoice_id": "INV-2026-101 (Textile Supply -> Metro Retail)",
        "supplier_name": "Sharma Handlooms & Textiles",
        "buyer_name": "Metro Hypermarkets Ltd",
        "amount_usd": 12000.0,
        "partial_paid_usd": 3600.0,
        "payment_terms_days": 60,
        "buyer_late_payment_rate": 0.03,
        "buyer_debt_to_equity": 0.75,
        "buyer_monthly_revenue_usd": 450000.0,
        "circular_trade_graph_score": 0.01,
    },
    {
        "invoice_id": "INV-2026-204 (Auto Parts -> Apex Motors)",
        "supplier_name": "Precision Gears Workshop",
        "buyer_name": "Apex Commercial Vehicles",
        "amount_usd": 45000.0,
        "partial_paid_usd": 0.0,
        "payment_terms_days": 45,
        "buyer_late_payment_rate": 0.07,
        "buyer_debt_to_equity": 1.35,
        "buyer_monthly_revenue_usd": 600000.0,
        "circular_trade_graph_score": 0.04,
    },
    {
        "invoice_id": "INV-2026-999 (SUSPICIOUS SHELL RING BILL)",
        "supplier_name": "Nova Shell Traders",
        "buyer_name": "Orbit Shell Corp",
        "amount_usd": 85000.0,
        "partial_paid_usd": 0.0,
        "payment_terms_days": 90,
        "buyer_late_payment_rate": 0.38,
        "buyer_debt_to_equity": 3.40,
        "buyer_monthly_revenue_usd": 90000.0,
        "circular_trade_graph_score": 0.82,
    },
]


@st.cache_resource
def train_ai_underwriter():
    rng = np.random.default_rng(42)
    n_samples = 1500
    late_rate = rng.beta(1.5, 8.0, n_samples)
    debt_equity = rng.lognormal(0.1, 0.5, n_samples)
    inv_rev_ratio = rng.uniform(0.05, 1.2, n_samples)
    circular_score = rng.beta(1.0, 12.0, n_samples)

    X = np.column_stack([late_rate, debt_equity, inv_rev_ratio, circular_score])
    risk_logit = (
        -4.2
        + 5.5 * late_rate
        + 0.9 * debt_equity
        + 2.4 * inv_rev_ratio
        + 6.0 * circular_score
    )
    prob_default = 1 / (1 + np.exp(-risk_logit))
    y = (rng.uniform(0, 1, n_samples) < prob_default).astype(int)

    model = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42
    )
    model.fit(X, y)
    return model


AI_MODEL = train_ai_underwriter()


def evaluate_and_auction(inv: dict, n_bidders: int = 8):
    net_unpaid = max(0.0, inv["amount_usd"] - inv.get("partial_paid_usd", 0.0))
    partial_ratio = (inv.get("partial_paid_usd", 0.0) / inv["amount_usd"]) if inv["amount_usd"] > 0 else 0.0

    features = np.array([[
        inv["buyer_late_payment_rate"],
        inv["buyer_debt_to_equity"],
        net_unpaid / inv["buyer_monthly_revenue_usd"],
        inv["circular_trade_graph_score"],
    ]])
    raw_pd = float(AI_MODEL.predict_proba(features)[0][1])
    # Partial upfront payment reduces default probability (buyer commitment signal)
    pd_score = round(raw_pd * (1.0 - 0.35 * partial_ratio), 5)

    lgd = 0.60
    expected_loss_apr = pd_score * lgd * (365 / inv["payment_terms_days"])
    floor_apr = round(0.045 + expected_loss_apr + 0.015, 4)

    if pd_score < 0.04:
        tier = "AAA - Prime"
    elif pd_score < 0.10:
        tier = "BBB - Investment Grade"
    elif pd_score < 0.20:
        tier = "High Yield - Escrow"
    else:
        tier = "REJECTED - High Fraud/Default Risk"

    if "REJECTED" in tier:
        return {"approved": False, "pd_score": pd_score, "tier": tier, "net_unpaid": net_unpaid}

    starting_apr = round(floor_apr + 0.065, 4)
    rng = np.random.default_rng(abs(hash(inv["invoice_id"])) % (2**32))
    hurdles = np.sort(rng.uniform(floor_apr * 0.98, starting_apr, size=n_bidders))

    winning_apr = round(max(floor_apr, float(hurdles[1]) - 0.0005), 4)
    term_fraction = inv["payment_terms_days"] / 365.0

    fee_usd = round(net_unpaid * winning_apr * term_fraction, 2)
    payout_usd = round(net_unpaid - fee_usd, 2)
    bank_fee_usd = round(net_unpaid * 0.048 * (inv["payment_terms_days"] / 60.0), 2)
    savings_usd = round(bank_fee_usd - fee_usd, 2)

    return {
        "approved": True,
        "net_unpaid": net_unpaid,
        "pd_score": pd_score,
        "tier": tier,
        "floor_apr": floor_apr,
        "starting_apr": starting_apr,
        "winning_apr": winning_apr,
        "bidder_aprs": [round(float(x) * 100, 2) for x in hurdles[::-1]],
        "fee_usd": fee_usd,
        "payout_usd": payout_usd,
        "bank_fee_usd": bank_fee_usd,
        "savings_usd": savings_usd,
    }


def generate_audio_bytes(text: str, lang: str) -> bytes:
    tts = gTTS(text=text, lang=lang, slow=False)
    audio_buffer = BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)
    return audio_buffer.read()


lang_choice = st.sidebar.selectbox("Language / भाषा", ["English", "हिन्दी (Hindi)"])
lang_code = "en" if lang_choice == "English" else "hi"
t = TRANSLATIONS[lang_code]

currency_choice = st.sidebar.radio(t["currency_label"], ["INR (₹)", "USD ($)"])
FX_RATE = 84.0 if currency_choice == "INR (₹)" else 1.0
SYM = "₹" if currency_choice == "INR (₹)" else "$"


def fmt_money(usd_val: float) -> str:
    val = usd_val * FX_RATE
    return f"{SYM}{val:,.0f}" if SYM == "₹" else f"{SYM}{val:,.2f}"


mode = st.sidebar.radio(t["mode_label"], [t["mode_seller"], t["mode_investor"]])

st.title(t["app_title"])
st.caption(t["app_subtitle"])

invoice_labels = [inv["invoice_id"] for inv in SAMPLE_INVOICES]
selected_label = st.selectbox(t["select_bill"], invoice_labels)
selected_inv = next(inv for inv in SAMPLE_INVOICES if inv["invoice_id"] == selected_label)

result = evaluate_and_auction(selected_inv)

st.divider()

if mode == t["mode_seller"]:
    if not result["approved"]:
        st.error(t["blocked_msg"])
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(t["bill_amount"], fmt_money(selected_inv["amount_usd"]))
        col2.metric(t["partial_paid"], fmt_money(selected_inv.get("partial_paid_usd", 0.0)))
        col3.metric(
            t["cash_today"],
            fmt_money(result["payout_usd"]),
            delta=t["savings_delta"].format(amount=fmt_money(result["savings_usd"])),
        )
        col4.metric(t["service_fee"], fmt_money(result["fee_usd"]))

        st.info(
            t["wait_warning"].format(
                days=selected_inv["payment_terms_days"],
                balance=fmt_money(result["net_unpaid"]),
            )
        )

        btn_col1, btn_col2 = st.columns([1, 2])
        with btn_col1:
            if st.button(t["listen_btn"], use_container_width=True):
                spoken_text = t["voice_summary"].format(
                    bill=fmt_money(selected_inv["amount_usd"]),
                    balance=fmt_money(result["net_unpaid"]),
                    cash=fmt_money(result["payout_usd"]),
                    savings=fmt_money(result["savings_usd"]),
                )
                try:
                    audio_bytes = generate_audio_bytes(spoken_text, lang_code)
                    st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                except Exception as e:
                    st.warning(f"Audio unavailable offline: {e}")

        with btn_col2:
            if st.button(t["cta_button"], type="primary", use_container_width=True):
                st.success(t["success_msg"].format(amount=fmt_money(result["payout_usd"])))
                st.balloons()

else:
    st.subheader(t["investor_header"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t["pd_metric"], f"{result['pd_score'] * 100:.2f}%")
    m2.metric(t["risk_tier"], result["tier"])

    if result["approved"]:
        m3.metric(t["apr_metric"], f"{result['winning_apr'] * 100:.2f}%")
        m4.metric(t["cash_today"], fmt_money(result["payout_usd"]))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{t['auction_chart_title']}**")
            bid_df = pd.DataFrame({
                "Investor Bid Rank": [f"Investor #{i+1}" for i in range(len(result["bidder_aprs"]))],
                "Offered APR (%)": result["bidder_aprs"],
            }).set_index("Investor Bid Rank")
            st.line_chart(bid_df)

        with c2:
            st.markdown(f"**{t['cashflow_chart_title']}**")
            comp_df = pd.DataFrame({
                "Financing Option": ["SwiftCash Exchange", "Traditional Bank"],
                f"Net Cash to Seller ({SYM})": [
                    round(result["payout_usd"] * FX_RATE, 2),
                    round((result["net_unpaid"] - result["bank_fee_usd"]) * FX_RATE, 2),
                ],
            }).set_index("Financing Option")
            st.bar_chart(comp_df)
    else:
        st.error(t["blocked_msg"])

    with st.expander("Inspect Raw E-Invoice JSON Payload"):
        st.json(selected_inv)

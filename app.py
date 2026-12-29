"""IPO Lens • Local Indian mainboard IPO RHP review dashboard.
Run: streamlit run app.py
"""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import io
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from extractor import extract_rhp
from model import FEATURES, fair_value, predict, screen_qib, train, training_template

st.set_page_config(page_title="IPO Lens | Listing research", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
  .block-container {padding-top:1.4rem; max-width:1460px}
  [data-testid="stMetric"] {background: #f4f8fd; border: 1px solid #dbe8f4; border-radius: 14px; padding: 14px;}
  h1,h2,h3 {letter-spacing:-.025em;}
  div[data-testid="stAlert"] {border-radius:12px}
  .eyebrow {color:#146c9e; font-size:0.82rem; font-weight:750; letter-spacing:0.11em; text-transform:uppercase}
  .lede {color:#526173; font-size:1.04rem}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Reading prospectus pages and extracting candidate fields…", max_entries=8)
def cached_extract(data: bytes):
    return extract_rhp(data)

@st.cache_resource(show_spinner="Training and evaluating chronological XGBoost model…", max_entries=4)
def cached_train(csv_bytes: bytes):
    return train(csv_bytes, today=date.today().isoformat())


def find_field(results: dict, key: str):
    return results.get("fields", {}).get(key, {})


def init_fields(result: dict, digest: str):
    if st.session_state.get("active_pdf_hash") != digest:
        st.session_state["active_pdf_hash"] = digest
        for key in ["company", "price_low", "price_high", "issue_size_cr", "fresh_cr", "ofs_cr", "lot_size", "post_issue_eps", "ipo_pe"]:
            obj = find_field(result, key)
            st.session_state[f"field_{key}"] = obj.get("value") if obj.get("value") is not None else ("" if key == "company" else (0 if key == "lot_size" else 0.0))
        st.session_state["peer_pe"] = 0.0


def field_input(label: str, key: str, result: dict, *, integer=False, help_text: str = ""):
    f = find_field(result, key)
    caption = f"Suggested from page {f['page']} · VERIFY" if f.get("page") else "Not found · enter manually"
    value = st.number_input(label, min_value=0 if integer else 0.0,
                            step=1 if integer else 0.01,
                            format="%d" if integer else "%.2f",
                            key=f"field_{key}", help=help_text)
    st.caption(caption)
    return value


with st.sidebar:
    st.markdown("### ◈ IPO Lens")
    st.caption("Prospectus → verified inputs → subscription → listing research")
    st.markdown("**1. Upload RHP**")
    pdf_upload = st.file_uploader("Red Herring Prospectus (PDF)", type=["pdf"], key="rhp")
    st.markdown("**2. Optional: upload your IPO history**")
    history_upload = st.file_uploader("Historical completed IPOs (CSV)", type=["csv"], key="history")
    st.download_button("↓ CSV template", training_template(), "ipo_history_template.csv", mime="text/csv", use_container_width=True)
    st.caption("The XGBoost forecast runs ONLY when you supply ≥60 valid completed IPOs, with chronological holdout validation. No historical data is bundled or invented.")
    st.divider()
    st.caption("🔐 Files are processed in this app's runtime. Don't deploy publicly without authentication, retention rules, and access controls. Uploaded documents may persist in server memory while the session is active.")

st.markdown('<div class="eyebrow">Indian equity research · IPO intelligence</div>', unsafe_allow_html=True)
st.title("IPO Listing-Gain Research Dashboard")
st.markdown('<div class="lede">Upload an RHP to extract candidate issue terms, verify them, enter exchange subscription multiples manually and evaluate listing scenarios.</div>', unsafe_allow_html=True)
st.info("A research aid, not an allotment recommendation. RHP values can be misread. The dashboard does not estimate or display unverified grey-market premium (GMP).")

if pdf_upload is None:
    st.markdown("### Start with your prospectus")
    l, r = st.columns(2)
    with l:
        st.markdown("**The dashboard will extract**")
        st.write("Issuer name, price band, issue/fresh/OFS size, lot size, EPS, P/E where explicitly disclosed, and references to risk/valuation sections — each with supporting page numbers when found.")
    with r:
        st.markdown("**You provide**")
        st.write("Final or interim QIB, NII, retail and total subscription multiples; comparable-company P/E; and your own historical training CSV if you want an XGBoost return forecast.")
    st.stop()

try:
    pdf_bytes = pdf_upload.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    result = cached_extract(pdf_bytes)
    init_fields(result, file_hash)
except ValueError as err:
    st.error(str(err))
    st.stop()
except Exception as err:
    st.error(f"PDF could not be processed: {err}")
    st.stop()

st.success(f"Opened {pdf_upload.name} · {result['page_count']:,} pages · text on {result['text_pages']:,} pages" +
           (f" · OCR on pages {', '.join(map(str, result['ocr_pages']))}" if result['ocr_pages'] else ""))
if result["page_count"] - result["text_pages"] > 10:
    st.warning("Some PDF pages contain no extracted text. Financial tables or risk disclosures on those pages may be missed; review the source PDF.")

issuer_tab, demand_tab, analysis_tab, sources_tab = st.tabs(["① Verify RHP data", "② Enter subscription", "③ Listing analysis", "④ Extraction evidence"])

with issuer_tab:
    st.subheader("Verify extracted details against the RHP")
    st.caption("Each suggested figure is unverified until you check the cited PDF page. Zero means unavailable/not supplied, not a real reported zero.")
    company = st.text_input("Company / issuer", key="field_company", placeholder="Enter issuer name")
    c1, c2, c3 = st.columns(3)
    with c1:
        price_low = field_input("Price band floor (₹)", "price_low", result)
        price_high = field_input("Issue price / band cap (₹)", "price_high", result,
                                 help_text="The cap price is used for the screen and XGBoost estimation.")
        lot_size = field_input("Minimum lot size (shares)", "lot_size", result, integer=True)
    with c2:
        issue_size = field_input("Total issue size (₹ crore)", "issue_size_cr", result)
        fresh_size = field_input("Fresh issue (₹ crore)", "fresh_cr", result)
        ofs_size = field_input("Offer for sale (₹ crore)", "ofs_cr", result)
    with c3:
        eps = field_input("Post-issue diluted EPS (₹)", "post_issue_eps", result,
                          help_text="Do not substitute pre-issue EPS for post-issue EPS; confirm the denominator and fiscal period.")
        ipo_pe = field_input("Disclosed IPO P/E (×)", "ipo_pe", result)
        peer_pe = st.number_input("Comparable peer median P/E (×) — manual", min_value=0.0, step=0.1,
                                  format="%.2f", key="peer_pe", help="Use genuinely comparable listed companies and consistent earnings periods.")
        st.caption("Not sourced automatically; use your own researched peers.")
    if price_low and price_high and price_low > price_high:
        st.warning("Price band floor exceeds cap: correct the issue terms.")
    if fresh_size and ofs_size and issue_size and abs(fresh_size + ofs_size - issue_size) > max(1, 0.02 * issue_size):
        st.warning("Fresh + OFS differs materially from issue size. Check units, partial components, and PDF extraction.")
    if eps and ipo_pe and price_high and abs(price_high / eps - ipo_pe) > max(2, 0.12 * ipo_pe):
        st.warning("Issue price ÷ EPS differs from the reported IPO P/E. Check EPS period, diluted shares and disclosed ratios.")

with demand_tab:
    st.subheader("Subscription multiples — manual inputs")
    st.caption("Copy the figures from official NSE/BSE subscription disclosures. Use the final day whenever possible; interim data can change substantially.")
    a, b, c, d = st.columns(4)
    qib = a.number_input("QIB (×)", min_value=0.0, step=0.1, format="%.2f", key="qib")
    nii = b.number_input("NII/HNI (×)", min_value=0.0, step=0.1, format="%.2f", key="nii")
    retail = c.number_input("Retail (×)", min_value=0.0, step=0.1, format="%.2f", key="retail")
    total = d.number_input("Total subscription (×)", min_value=0.0, step=0.1, format="%.2f", key="total")
    left, right = st.columns(2)
    final_day = left.checkbox("Figures are FINAL (after issue close)", value=False)
    data_as_of = right.date_input("Subscription snapshot date", value=date.today())
    if data_as_of > date.today():
        st.warning("The snapshot date is in the future.")
    if total and qib and nii and retail:
        st.caption("Note: total subscription is a weighted result by reserved shares, not a simple average of the category multiples.")
    df_sub = pd.DataFrame({"Category": ["QIB", "NII", "Retail", "Overall"], "Subscription ×": [qib, nii, retail, total]})
    chart = go.Figure(go.Bar(x=df_sub["Category"], y=df_sub["Subscription ×"], marker_color=["#0e7490", "#2563eb", "#14b8a6", "#64748b"]))
    chart.update_layout(height=275, margin=dict(l=0, r=0, t=8, b=0), yaxis_title="Subscription (×)", template="plotly_white")
    st.plotly_chart(chart, use_container_width=True)

with analysis_tab:
    st.subheader("Listing-gain screening")
    if price_high <= 0:
        st.warning("Enter a valid issue price on the first tab before viewing valuation or model results.")
    metrics = st.columns(4)
    metrics[0].metric("IPO price", f"₹{price_high:,.2f}" if price_high else "Missing")
    metrics[1].metric("QIB subscription", f"{qib:.2f}×", help="Manually entered; not validated against the exchange")
    metrics[2].metric("Retail lot value", f"₹{price_high * lot_size:,.0f}" if lot_size and price_high else "Missing")
    metrics[3].metric("Issue size", f"₹{issue_size:,.2f} Cr" if issue_size else "Missing")
    st.info("**QIB demand screen:** " + screen_qib(qib, final_day) + ". Thresholds are exploratory historical heuristics, not guaranteed predictors.")

    st.markdown("#### Comparable-company valuation scenarios")
    valuation = fair_value(price_high, eps, peer_pe)
    if valuation:
        row = st.columns(3)
        row[0].metric("Peer P/E less 20%", f"₹{valuation['discount_20_price']:,.2f}")
        row[1].metric("Peer P/E base value", f"₹{valuation['base_price']:,.2f}", delta=f"{valuation['base_upside_pct']:+.1f}% vs IPO price")
        row[2].metric("Peer P/E plus 20%", f"₹{valuation['premium_20_price']:,.2f}")
        st.caption("Sensitivity illustration = post-issue diluted EPS × assumed peer P/E. NOT a listing-day forecast, market quotation or statistical confidence interval.")
    else:
        st.caption("Enter positive IPO price, confirmed post-issue EPS, and a peer median P/E to calculate valuation sensitivities.")

    st.markdown("#### XGBoost listing-return forecast")
    fitted = None
    if history_upload:
        try:
            fitted = cached_train(history_upload.getvalue())
        except ValueError as exc:
            st.error(f"Historical data validation: {exc}")
        except Exception as exc:
            st.error(f"Could not train model: {exc}")
    if fitted:
        m = fitted.metrics
        st.success(f"Chronological holdout: {m['train_n']} IPOs trained through {m['train_end']}; "
                   f"{m['test_n']} tested from {m['test_start']}. "
                   f"MAE {m['mae_pp']:.2f} percentage points vs historical-mean baseline {m['baseline_mae_pp']:.2f} pp.")
        if m["mae_pp"] >= m["baseline_mae_pp"]:
            st.warning("XGBoost did not outperform the historical-average baseline on the holdout. Treat the forecast with particular caution.")
        if m["dropped"]:
            st.warning(f"{m['dropped']} of {m['original']} history rows were excluded because values were missing/invalid, future-dated or duplicate.")
        st.caption("Model uses only six fields (price, issue size, QIB, NII, retail and total subscription). Uploaded values must reflect information available before the application deadline. Holdout error is not a guarantee of future accuracy.")
        valid = price_high > 0 and issue_size > 0 and final_day and all(x >= 0 for x in (qib, nii, retail, total)) and any(x > 0 for x in (qib, nii, retail, total))
        if valid:
            values = {"Issue_Price": price_high, "Issue_Size_Cr": issue_size,
                      "QIB_Subscription": qib, "NII_Subscription": nii,
                      "Retail_Subscription": retail, "Total_Subscription": total}
            prediction = predict(fitted, values)
            cols = st.columns(2)
            cols[0].metric("XGBoost estimated listing return", f"{prediction['gain_pct']:+.1f}%")
            cols[1].metric("XGBoost implied listing price", f"₹{prediction['listing_price']:,.2f}")
            low, high = prediction["historical_residual_range_pct"]
            st.caption(f"Exploratory range from 10th–90th percentile of holdout residuals: {low:+.1f}% to {high:+.1f}%. This is NOT a calibrated 80% prediction interval.")
            st.warning("The model does not estimate probability of positive listing, allotment probability, GMP or net profit. Do not interpret the central forecast as a recommendation.")
        else:
            st.info("To predict, enter a positive issue price and issue size, at least one positive subscription figure, and mark subscriptions FINAL on the second tab.")
        with st.expander("View holdout performance and export test predictions"):
            x = fitted.holdout.copy()
            x["Listing_Date"] = x["Listing_Date"].dt.strftime("%Y-%m-%d")
            st.dataframe(x, use_container_width=True, hide_index=True)
            st.download_button("Download holdout predictions CSV", x.to_csv(index=False).encode(), "ipo_holdout_predictions.csv", mime="text/csv")
    elif not history_upload:
        st.info("Upload a real historical IPO CSV in the sidebar to enable an evaluated XGBoost forecast. Without it, the dashboard intentionally reports no numeric prediction.")

    snapshot = {
        "issuer": company, "pdf_name": pdf_upload.name,
        "pdf_sha256": file_hash, "pdf_pages": result["page_count"],
        "issue_terms": {"floor_price_inr": price_low, "cap_price_inr": price_high,
                        "issue_size_crore": issue_size, "fresh_issue_crore": fresh_size,
                        "ofs_crore": ofs_size, "lot_shares": lot_size,
                        "post_issue_eps_inr": eps, "reported_ipo_pe": ipo_pe, "peer_pe_manual": peer_pe},
        "subscription": {"qib": qib, "nii": nii, "retail": retail, "total": total,
                         "final": final_day, "as_of": str(data_as_of)},
        "qib_screen": screen_qib(qib, final_day),
        "peer_valuation": valuation,
        "xgboost": predict(fitted, {"Issue_Price": price_high, "Issue_Size_Cr": issue_size,
                           "QIB_Subscription": qib, "NII_Subscription": nii,
                           "Retail_Subscription": retail, "Total_Subscription": total})
                    if fitted and price_high > 0 and issue_size > 0 and final_day and any(x > 0 for x in (qib, nii, retail, total)) else None,
        "model_holdout_metrics": fitted.metrics if fitted else None,
        "pdf_field_evidence": result["fields"],
        "disclaimer": "All PDF values require verification. Model forecasts are exploratory and not investment advice. No GMP estimate.",
    }
    st.download_button("↓ Download IPO research snapshot (JSON)", data=json.dumps(snapshot, indent=2, ensure_ascii=False).encode("utf-8"),
                       file_name="ipo_research_snapshot.json", mime="application/json", use_container_width=True)

with sources_tab:
    st.subheader("Original PDF extraction evidence")
    st.caption("These are pattern-matched candidates, not confirmed facts. Compare every extracted value with the displayed PDF page.")
    rows = []
    labels = {"company": "Issuer", "price_low": "Price floor ₹", "price_high": "Price cap ₹", "issue_size_cr": "Issue size ₹ Cr",
              "fresh_cr": "Fresh ₹ Cr", "ofs_cr": "OFS ₹ Cr", "lot_size": "Lot shares", "post_issue_eps": "Post-issue EPS ₹", "ipo_pe": "Disclosed IPO P/E ×"}
    for field, label in labels.items():
        item = find_field(result, field)
        rows.append({"Field": label, "Extracted candidate": item.get("value"),
                     "PDF page (1-based)": item.get("page"), "Status": item.get("confidence"),
                     "Source excerpt": item.get("excerpt")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=370)
    st.markdown("#### Disclosures to review in the source PDF")
    for section, entries in result["sections"].items():
        with st.expander(f"{section} · {len(entries)} candidate excerpt(s)"):
            if not entries:
                st.write("Not located in searchable text; inspect the original PDF.")
            for item in entries:
                st.markdown(f"**PDF page {item['page']}**")
                st.write(item["excerpt"])
    st.warning("Some RHPs omit final pricing, which may instead appear in the final prospectus or exchange disclosures. The parser does not fully interpret financial tables, footnotes, management statements, or litigation. A source-page reference is mandatory for extracted values; absence of extraction is not absence of disclosure.")

st.caption("Built for research and education · RHP text stays in application memory · Subscription numbers are user-supplied · No live market feeds · No GMP data")

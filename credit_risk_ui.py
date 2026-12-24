"""Streamlit interface for the credit risk API (investor loans, rule set RB-2.0)."""

import os
from datetime import date
from html import escape
from typing import Any

import requests
import streamlit as st
from pydantic import ValidationError

from app.schemas import (
    TRAINED_MODEL_FEATURES_EXAMPLE,
    BondoraFourFeatureResponse,
    BondoraPredictionResponse,
    PredictionResponse,
    RuleLimits,
)

API_URL = os.environ.get("CREDIT_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")

EXAMPLE = TRAINED_MODEL_FEATURES_EXAMPLE
SURVIVAL = "Model ghép (survival)"

# Values the investor model was trained on; labels are specific to the Vietnamese interface.
COUNTRIES = {
    "Finland": "Phần Lan",
    "Estonia": "Estonia",
    "Netherlands": "Hà Lan",
    "Latvia": "Latvia",
    "Denmark": "Đan Mạch",
    "Lithuania": "Litva",
    "Spain": "Tây Ban Nha",
}
RATINGS = ["AA", "A", "B", "C", "D", "E", "F", "G", "HR"]
DECISIONS = {
    "approve": "Phê duyệt",
    "refer": "Chuyển chuyên viên thẩm định",
    "reject": "Từ chối",
}

# Browser tab icon: the result ring with its threshold mark, on a tile that shows on light and dark tabs.
ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
<rect width="32" height="32" rx="7" fill="#264d9a"/>
<g fill="none" stroke-width="5"><circle cx="16" cy="16" r="9" stroke="#7f9bd1"/>
<path d="M16 7a9 9 0 0 1 0 18" stroke="#fff"/></g>
<path d="M19.5 12.5 25.5 6.5" stroke="#264d9a" stroke-width="2.5"/></svg>"""

# "\3c " is "<": Streamlit's sanitizer drops a whole style block that contains a tag-like "<name".
STYLE = """
<style>
@property --sweep { syntax: "\\3c percentage>"; inherits: false; initial-value: 0%; }
@keyframes sweep { from { --sweep: 0%; } }
@media (prefers-reduced-motion: reduce) { .sheet .arc { animation: none !important; } }
.sheet { color: #1b1f24; font-size: 0.95rem; line-height: 1.5; font-variant-numeric: tabular-nums; }
.sheet.approve { --tone: #1d6b45; }
.sheet.refer { --tone: #9a5b00; }
.sheet.reject { --tone: #a62b22; }
.sheet .verdict { margin-bottom: 1.75rem; }
.sheet .verdict strong { display: block; color: var(--tone); font-size: 1.6rem; font-weight: 600; line-height: 1.25; }
.sheet .verdict p { margin: 0.35rem 0 0; }
.sheet .step { display: flex; justify-content: space-between; gap: 1rem; font-weight: 600;
  border-bottom: 1px solid #1b1f24; padding-bottom: 0.35rem; }
.sheet table { width: 100%; border-collapse: collapse; margin-bottom: 1.75rem; }
.sheet th, .sheet td { text-align: left; font-weight: 400; padding: 0.45rem 0.75rem 0.45rem 0;
  border: 0; border-bottom: 1px solid #dfe1e4; }
.sheet td:last-child { text-align: right; padding-right: 0; white-space: nowrap; }
.sheet .muted { color: #5b626b; }
.sheet tr.hit th, .sheet tr.hit td { font-weight: 600; color: var(--tone); }
.sheet .risk { display: flex; align-items: center; gap: 2rem; margin-top: 1.25rem; }
.sheet .ring { flex: none; position: relative; width: 192px; height: 192px; display: grid; place-items: center;
  font-size: 2.1rem; font-weight: 600; }
.sheet .arc { position: absolute; inset: 0; border-radius: 50%;
  --sweep: var(--probability); background: conic-gradient(var(--tone) var(--sweep), #e4e6e9 0);
  animation: sweep 0.9s cubic-bezier(0.22, 1, 0.36, 1);
  mask: radial-gradient(closest-side, transparent 80%, #000 81%); }
.sheet .mark { position: absolute; inset: -6px 0; transform: rotate(calc(var(--threshold) * 3.6deg)); }
.sheet .mark::before { content: ""; display: block; width: 3px; height: 30px; margin: 0 auto; background: #1b1f24;
  outline: 2px solid #fff; }
.sheet .key { display: flex; align-items: center; gap: 0.6rem; font-weight: 600; }
.sheet .key::before { content: ""; width: 3px; height: 1.2rem; background: #1b1f24; }
.sheet .risk p { margin: 0.5rem 0 0; }
@media (max-width: 640px) { .sheet .risk { flex-direction: column; align-items: flex-start; gap: 1rem; } }
</style>
"""


def loan_fields() -> dict[str, Any]:
    """The seven inputs of the investor model, in the API's units (EUR, months, fraction)."""
    features: dict[str, Any] = {}
    st.markdown("**Khoản vay**")
    date_col, amount_col = st.columns(2)
    with date_col:
        issued = st.date_input("Ngày giải ngân", value=date.today(), format="DD/MM/YYYY")
        features["loan_issued_at"] = issued.isoformat()
    with amount_col:
        features["issued_amount"] = st.number_input(
            "Số tiền vay (EUR)",
            min_value=1.0,
            max_value=1_000_000.0,
            value=float(EXAMPLE["issued_amount"]),
            step=100.0,
        )
    duration_col, rate_col = st.columns(2)
    with duration_col:
        features["initial_loan_duration"] = st.number_input(
            "Thời hạn vay (tháng)", min_value=1, max_value=180, value=EXAMPLE["initial_loan_duration"], step=1
        )
    with rate_col:
        rate = st.number_input(
            "Lãi suất (%/năm)",
            min_value=0.1,
            max_value=99.9,
            value=EXAMPLE["initial_interest_rate"] * 100,
            step=0.5,
        )
        features["initial_interest_rate"] = round(rate / 100, 6)

    st.markdown("**Khách hàng**")
    country_col, rating_col = st.columns(2)
    with country_col:
        features["country"] = st.selectbox("Quốc gia", list(COUNTRIES), format_func=COUNTRIES.get)
    with rating_col:
        features["customer_risk_rating"] = st.selectbox(
            "Hạng rủi ro khách hàng", RATINGS, index=RATINGS.index(EXAMPLE["customer_risk_rating"])
        )
    income_unknown = st.checkbox("Chưa rõ thu nhập", help="Mô hình tự ước lượng; hồ sơ sẽ được chuyển thẩm định.")
    income = st.number_input(
        "Tổng thu nhập hằng tháng (EUR)",
        min_value=1.0,
        value=float(EXAMPLE["combined_income"]),
        step=100.0,
        disabled=income_unknown,
    )
    features["combined_income"] = None if income_unknown else income
    return features


def predict(features: dict[str, Any], model_url: str) -> None:
    st.session_state.pop("prediction", None)
    payload = {"features": features}

    try:
        with st.spinner("Đang gửi hồ sơ…"):
            response = requests.post(f"{model_url}/predict", json=payload, timeout=10)

        if response.status_code == 503:
            st.warning("Mô hình chưa sẵn sàng. Hãy thử lại sau ít phút.")
            return
        if response.status_code == 422:
            st.error("API báo dữ liệu hồ sơ không hợp lệ.")
            try:
                st.json(response.json())
            except ValueError:
                st.text(response.text)
            return
        response.raise_for_status()
        result = PredictionResponse.model_validate(response.json())
    except requests.HTTPError as exc:
        st.error(f"API trả về HTTP {exc.response.status_code}.")
        return
    except (requests.RequestException, ValidationError, ValueError):
        st.error("Không nhận được kết quả từ hệ thống chấm điểm. Hãy thử lại sau.")
        return

    st.session_state["prediction"] = (features, result, model_url)


def vn_number(value: float) -> str:
    """12500.5 -> 12.500,5 (Vietnamese separators, no trailing zeros)."""
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    return text.translate(str.maketrans(",.", ".,"))


def vn_percent(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def rule_rows(features: dict[str, Any], limits: RuleLimits) -> list[tuple[str, str, str, str, str]]:
    """Per rule, in policy order: code, name, the applicant's value, the limit, and why it needs a person."""
    amount, months = features["issued_amount"], features["initial_loan_duration"]
    rating, income = features["customer_risk_rating"], features["combined_income"]
    max_amount, max_months = f"{vn_number(limits.max_auto_amount)} EUR", f"{limits.max_auto_term_months} tháng"
    return [
        (
            "HIGH_LOAN_AMOUNT",
            "Số tiền vay",
            f"{vn_number(amount)} EUR",
            f"tối đa {max_amount}",
            f"Số tiền vay {vn_number(amount)} EUR vượt mức {max_amount}.",
        ),
        (
            "LONG_TERM_LOAN",
            "Thời hạn",
            f"{months} tháng",
            f"tối đa {max_months}",
            f"Thời hạn {months} tháng vượt mức {max_months}.",
        ),
        (
            "HIGH_RISK_RATING",
            "Hạng rủi ro",
            rating,
            f"không thuộc {', '.join(limits.high_risk_ratings)}",
            f"Hạng rủi ro {rating} thuộc nhóm phải có người xem xét.",
        ),
        (
            "INCOME_UNKNOWN",
            "Thu nhập tháng",
            "Chưa rõ" if income is None else f"{vn_number(income)} EUR",
            "phải có",
            "Chưa rõ thu nhập, cần người xác minh.",
        ),
    ]


def result_sheet(features: dict[str, Any], result: PredictionResponse) -> str:
    """The decision, then the two steps behind it in the order the policy applies them."""
    rows = rule_rows(features, result.rule_limits)
    referred = result.decision == "refer"
    below = result.probability < result.threshold
    probability, threshold = vn_percent(result.probability), vn_percent(result.threshold)
    side = "thấp hơn" if below else "bằng" if result.probability == result.threshold else "cao hơn"
    versus = f"{side} ngưỡng {threshold}"

    if referred:
        known = {code: reason for code, *_, reason in rows}
        verdict_reason = " ".join(known.get(code, code) for code in result.reason_codes)
        alone = "được phê duyệt" if below else "bị từ chối"
        note = f"Xác suất {versus}. Nếu chỉ xét xác suất, hồ sơ sẽ {alone}."
    else:
        verdict_reason = f"Hồ sơ không chạm quy tắc nào và xác suất vỡ nợ {probability} {versus}."
        note = "Dưới ngưỡng thì phê duyệt, từ ngưỡng trở lên thì từ chối."

    body = []
    for code, name, value, limit, _ in rows:
        hit = code in result.reason_codes
        state = "Cần người xem" if hit else "Chưa xét" if code in result.rules_not_evaluated else "Đạt"
        body.append(
            f'<tr class="{"hit" if hit else ""}"><th scope="row">{name}</th><td>{escape(value)}</td>'
            f'<td class="muted">{escape(limit)}</td><td>{state}</td></tr>'
        )
    hits = len(result.reason_codes)
    hit_count = f"Chạm {hits}/{len(rows)}" if hits else "Không chạm"
    for_reference = " (để tham khảo)" if referred else ""
    ring = f"--probability:{result.probability:.2%};--threshold:{result.threshold * 100:.2f}"
    return f"""
<div class="sheet {result.decision}">
  <div class="verdict">
    <strong>{DECISIONS[result.decision]}</strong><p>{escape(verdict_reason)}</p>
  </div>
  <div class="step"><span>1. Quy tắc bắt buộc</span><span>{hit_count}</span></div>
  <table>{"".join(body)}</table>
  <div class="step"><span>2. Xác suất vỡ nợ{for_reference}</span></div>
  <div class="risk">
    <div class="ring" style="{ring}" role="img" aria-label="Xác suất {probability}, ngưỡng {threshold}">
      <span class="arc"></span><span class="mark"></span>{probability}
    </div>
    <div><div class="key">Ngưỡng {threshold}</div><p>{note}</p></div>
  </div>
</div>
"""


def render_bondora_form(api_url: str) -> None:
    st.caption(
        "Ước lượng xác suất vỡ nợ trong 12 tháng cho khoản vay Bondora đã giải ngân, "
        "dựa trên thông tin tại thời điểm giải ngân."
    )
    with st.form("bondora_applicant", border=True):
        left, right = st.columns(2)
        with left:
            issued_amount = st.number_input("Số tiền giải ngân", min_value=0.01, value=1000.0, step=100.0)
            initial_interest_rate = st.number_input(
                "Lãi suất ban đầu (%)", min_value=0.01, value=15.0, step=0.5
            )
            country = st.selectbox("Quốc gia", ["Estonia", "Finland", "Spain", "Latvia", "Netherlands"], format_func={
                "Estonia": "Estonia", "Finland": "Phần Lan", "Spain": "Tây Ban Nha",
                "Latvia": "Latvia", "Netherlands": "Hà Lan",
            }.__getitem__)
        with right:
            initial_loan_duration = st.number_input(
                "Kỳ hạn ban đầu (tháng)", min_value=1, value=36, step=1
            )
            customer_risk_rating = st.selectbox(
                "Xếp hạng rủi ro Bondora khi giải ngân",
                ["Không biết rating", "AA", "A", "B", "C", "D", "E", "F", "G"],
                index=None,
                placeholder="Chọn rating hoặc Không biết rating",
                help=(
                    "Chọn mã xếp hạng đã có trong dữ liệu khoản vay Bondora. "
                    "AA là nhóm rủi ro tương đối thấp nhất và G là nhóm cao nhất trong thang này."
                ),
            )
            st.caption(
                "Chọn rating Bondora tại thời điểm giải ngân nếu có. Nếu không biết, chọn Không biết rating "
                "để dùng XGBoost 4 biến. Thứ tự rủi ro tương đối tăng từ AA đến G."
            )
        submitted = st.form_submit_button(
            "Ước lượng PD12", type="primary", icon=":material/arrow_forward:", width="stretch"
        )

    if not submitted:
        return
    if customer_risk_rating is None:
        st.error(
            "Chọn rating Bondora có sẵn hoặc chọn Không biết rating để tiếp tục."
        )
        return
    features = {
        "issued_amount": issued_amount,
        "initial_loan_duration": initial_loan_duration,
        "initial_interest_rate": initial_interest_rate / 100,
        "country": country,
    }
    has_rating = customer_risk_rating != "Không biết rating"
    if has_rating:
        features["customer_risk_rating"] = customer_risk_rating
    endpoint = "/bondora/predict" if has_rating else "/bondora/predict-without-rating"
    try:
        response = requests.post(f"{api_url}{endpoint}", json={"features": features}, timeout=10)
        if response.status_code == 503:
            st.error("Model Bondora chưa sẵn sàng trên API.")
            return
        if response.status_code == 422:
            st.error("Thông tin Bondora không hợp lệ.")
            st.json(response.json())
            return
        response.raise_for_status()
        if has_rating:
            result = BondoraPredictionResponse.model_validate(response.json())
        else:
            result = BondoraFourFeatureResponse.model_validate(response.json())
    except (requests.RequestException, ValidationError, ValueError):
        st.error("Không nhận được kết quả PD12 hợp lệ từ API.")
        return

    st.subheader("Xác suất vỡ nợ trong 12 tháng")
    if isinstance(result, BondoraFourFeatureResponse):
        st.metric("XGBoost 4 biến", f"{result.probability:.2%}")
        st.caption(
            "Không có rating. Model 4 biến chưa hiệu chỉnh xác suất và có AUC 0,594 trên tập test Bondora."
        )
    else:
        raw_pd12 = result.raw_pd12
        calibrated_pd12 = result.calibrated_pd12
        raw_column, calibrated_column = st.columns(2)
        raw_column.metric("CatBoost gốc", f"{raw_pd12:.2%}")
        calibrated_column.metric(
            "Sau hiệu chỉnh theo rating", f"{calibrated_pd12:.2%}", f"{calibrated_pd12 - raw_pd12:+.2%}"
        )
        if result.calibration_method == "raw":
            calibration_description = "Nhóm này giữ xác suất gốc theo lựa chọn trên tập validation."
        else:
            calibration_description = "Xác suất đã được hiệu chỉnh theo rating bằng phương pháp chọn trên validation."
        st.caption(calibration_description)
    st.info(
        "Đây là PD12 cho khoản vay đã giải ngân trong nghiên cứu Bondora. "
        "Kết quả không phải quyết định duyệt hồ sơ vay mới."
    )
    with st.expander("Dữ liệu gửi và phản hồi API"):
        st.code(f"POST {api_url}{endpoint}", language=None)
        st.json({"request": {"features": features}, "response": result.model_dump()})


def main() -> None:
    st.set_page_config(page_title="Thẩm định hồ sơ vay", page_icon=ICON, layout="wide")
    st.html(STYLE)
    st.header("Thẩm định hồ sơ vay", anchor=False)
    product = st.radio(
        "Bộ mô hình",
        ["Investor", SURVIVAL, "Bondora PD12"],
        horizontal=True,
        help=(
            "Model ghép dùng cùng bảy thông tin như Investor, kết hợp XGBoost survival và Logistic. "
            "Bondora dự đoán PD12 từ năm biến có tại thời điểm giải ngân."
        ),
    )
    if product == "Bondora PD12":
        render_bondora_form(API_URL)
        return
    model_url = f"{API_URL}/survival" if product == SURVIVAL else API_URL
    form_column, result_column = st.columns([1, 1.15], gap="xlarge")

    with form_column, st.form("applicant", border=False):
        features = loan_fields()
        submitted = st.form_submit_button("Đánh giá hồ sơ", type="primary")

    with result_column:
        if submitted:
            predict(features, model_url)

        prediction = st.session_state.get("prediction")
        if prediction is None or prediction[2] != model_url:  # a result of another model is not shown here
            if not submitted:
                st.markdown("**Kết quả**")
                st.markdown(
                    "Hồ sơ được xét theo hai bước:\n\n"
                    "1. **Quy tắc bắt buộc.** Chạm một quy tắc thì chuyển chuyên viên, dù xác suất cao hay thấp.\n"
                    "2. **Xác suất vỡ nợ.** Nếu không chạm quy tắc, xác suất dưới ngưỡng được phê duyệt, "
                    "từ ngưỡng trở lên bị từ chối."
                )
            return

        st.html(result_sheet(*prediction[:2]))


if __name__ == "__main__":
    main()

"""Streamlit interface for the credit risk API (investor loans, rule set RB-2.0)."""

import os
from datetime import date
from typing import Any

import altair as alt
import requests
import streamlit as st
from pydantic import ValidationError

from app.schemas import (
    TRAINED_MODEL_FEATURES_EXAMPLE,
    BondoraFourFeatureResponse,
    BondoraPredictionResponse,
    ModelInfo,
    PredictionResponse,
)

DEFAULT_API_URL = os.environ.get("CREDIT_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")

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
    "approve": ("Phê duyệt", "success"),
    "refer": ("Chuyển chuyên viên thẩm định", "warning"),
    "reject": ("Từ chối", "error"),
}
REASONS = {
    "HIGH_LOAN_AMOUNT": "Số tiền vay vượt 10.000 EUR",
    "LONG_TERM_LOAN": "Thời hạn vay trên 120 tháng",
    "HIGH_RISK_RATING": "Hạng rủi ro F, G hoặc HR",
    "INCOME_UNKNOWN": "Chưa rõ thu nhập",
}


def loan_fields() -> dict[str, Any]:
    """The seven inputs of the investor model, in the API's units (EUR, months, fraction)."""
    features: dict[str, Any] = {}
    st.markdown("**Khoản vay**")
    date_col, amount_col = st.columns(2)
    with date_col:
        features["loan_issued_at"] = st.date_input("Ngày giải ngân", value=date.today()).isoformat()
    with amount_col:
        features["issued_amount"] = st.number_input(
            "Số tiền vay (EUR)", min_value=1.0, max_value=1_000_000.0, value=float(EXAMPLE["issued_amount"]), step=100.0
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


def show_api_status(api_url: str, model_url: str, bondora: bool = False) -> str | None:
    with st.sidebar:
        st.subheader("Kết nối")
        st.button("Kiểm tra kết nối", icon=":material/refresh:", width="stretch")
        st.link_button(
            "Tài liệu Swagger",
            f"{api_url}/docs",
            icon=":material/open_in_new:",
            width="stretch",
            disabled=not api_url,
        )

        if not api_url:
            st.error("Nhập địa chỉ API để kết nối.")
            return
        try:
            response = requests.get(f"{api_url}/health", timeout=3)
            response.raise_for_status()
            if response.json().get("status") != "ok":
                raise ValueError("Unexpected health response")
        except (requests.RequestException, ValueError, AttributeError):
            st.error("API chưa kết nối")
            return

        st.success("API đang hoạt động")
        st.divider()
        if bondora:
            for label, path in (
                ("CatBoost 5 biến", "/bondora/model/info"),
                ("XGBoost 4 biến", "/bondora/model-without-rating/info"),
            ):
                try:
                    response = requests.get(f"{api_url}{path}", timeout=10)
                    response.raise_for_status()
                    model = ModelInfo.model_validate(response.json())
                    if model.ready:
                        st.success(f"{label} đã sẵn sàng")
                    else:
                        st.warning(f"{label} chưa sẵn sàng")
                except (requests.RequestException, ValidationError):
                    st.warning(f"{label} chưa sẵn sàng")
            return
        try:
            response = requests.get(f"{model_url}/model/info", timeout=10)  # the first call may load the model
            response.raise_for_status()
            model = ModelInfo.model_validate(response.json())
        except (requests.RequestException, ValidationError):
            st.warning("Chưa lấy được trạng thái mô hình.")
            return

        if not model.ready:
            st.warning("Mô hình chưa sẵn sàng.")
        elif model.version != "mock":
            st.success("Mô hình đã sẵn sàng")
            st.text(model.name or "Mô hình tín dụng")
            if model.version:
                st.text(model.version)
        return model.name


def predict(features: dict[str, Any], api_url: str, model_url: str) -> None:
    st.session_state.pop("prediction", None)
    payload = {"features": features}

    if not api_url:
        st.error("Nhập địa chỉ API để gửi hồ sơ.")
        return

    try:
        with st.spinner("Đang gửi hồ sơ…"):
            response = requests.post(f"{model_url}/predict", json=payload, timeout=10)

        if response.status_code == 503:
            st.warning("Mô hình chưa sẵn sàng. Kiểm tra trạng thái mô hình rồi thử lại.")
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
        st.error("Không nhận được phản hồi dự đoán hợp lệ. Hãy kiểm tra kết nối và thử lại.")
        return

    st.session_state["prediction"] = (payload, result, model_url)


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


def probability_chart(probability: float) -> alt.LayerChart:
    ring = (
        alt.Chart(
            alt.Data(
                values=[
                    {"label": "Xác suất vỡ nợ", "value": probability},
                    {"label": "Phần còn lại", "value": 1 - probability},
                ]
            )
        )
        .mark_arc(innerRadius=78, outerRadius=96, cornerRadius=6)
        .encode(
            theta=alt.Theta("value:Q", stack=True),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=["Xác suất vỡ nợ", "Phần còn lại"],
                    range=["#264D9A", "#E9EEF5"],
                ),
                legend=None,
            ),
            order=alt.Order("value:Q", sort="descending"),
        )
        .properties(width=220, height=220)
    )
    center_label = (
        alt.Chart(alt.Data(values=[{"value": f"{probability:.1%}"}]))
        .mark_text(fontSize=38, fontWeight=600, color="#172D48")
        .encode(text="value:N")
        .properties(width=220, height=220)
    )
    return alt.layer(ring, center_label).configure_view(stroke=None)


def main() -> None:
    st.set_page_config(page_title="Đánh giá rủi ro tín dụng", layout="wide", initial_sidebar_state="collapsed")
    with st.sidebar:
        st.subheader("Cấu hình kết nối")
        api_url = (
            st.text_input(
                "Địa chỉ API",
                value=DEFAULT_API_URL,
                help="Ví dụ: http://127.0.0.1:8000",
            )
            .strip()
            .rstrip("/")
        )
        product = st.radio(
            "Bộ mô hình",
            ["Investor", SURVIVAL, "Bondora PD12"],
            help=(
                "Model ghép dùng cùng bảy thông tin như Investor, kết hợp XGBoost survival và Logistic. "
                "Bondora dự đoán PD12 từ năm biến có tại thời điểm giải ngân."
            ),
        )
    model_url = f"{api_url}/survival" if product == SURVIVAL else api_url
    show_api_status(api_url, model_url, bondora=product == "Bondora PD12")

    st.markdown(":material/account_balance: **CREDIT RISK**  ·  Hệ thống thẩm định tín dụng", anchors=False)
    st.divider()
    st.title("Đánh giá hồ sơ vay")
    if product == "Bondora PD12":
        render_bondora_form(api_url)
        return
    st.caption("Nhập thông tin khách hàng và khoản vay để nhận kết quả phân tích.")
    st.space("small")

    form_column, result_column = st.columns([2.15, 1], gap="large")

    with form_column, st.container(border=True):
        st.subheader("Thông tin hồ sơ")
        st.caption("Điền đầy đủ các thông tin bên dưới.")
        st.divider()
        with st.form("applicant", border=False):
            features = loan_fields()

            st.space("small")
            submitted = st.form_submit_button(
                "Đánh giá hồ sơ",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
            )

    with result_column, st.container(border=True):
        st.subheader("Kết quả đánh giá")
        st.caption("Xác suất vỡ nợ ước tính từ mô hình")
        st.divider()
        if submitted:
            predict(features, api_url, model_url)

        prediction = st.session_state.get("prediction")
        if prediction is None or prediction[2] != model_url:  # a result of another model is not shown here
            if not submitted:
                st.space("medium")
                st.subheader("Chưa có kết quả")
                st.caption("Hoàn tất thông tin hồ sơ và chọn Đánh giá hồ sơ.")
                st.space("medium")
            return

        request, result, _ = prediction
        st.altair_chart(
            probability_chart(result.probability),
            width="content",
            theme=None,
        )
        st.markdown("**Xác suất vỡ nợ**")
        if result.model_version != "mock":
            st.caption(f"Phiên bản mô hình · {result.model_version}")
        label, kind = DECISIONS[result.decision]
        getattr(st, kind)(f"Quyết định: {label}")
        for code in result.reason_codes:
            st.markdown(f"- {REASONS.get(code, code)}")
        st.caption(f"Bộ quy tắc {result.rule_set_version}")

        st.divider()
        with st.expander("Dữ liệu gửi và phản hồi API"):
            st.code(f"POST {model_url}/predict", language=None)
            st.json({"request": request, "response": result.model_dump()})


if __name__ == "__main__":
    main()

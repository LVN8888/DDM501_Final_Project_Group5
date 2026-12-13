"""Streamlit interface for the credit risk API."""

import os
from typing import Any

import altair as alt
import requests
import streamlit as st
from pydantic import ValidationError

from app.schemas import OPENML_FEATURES_EXAMPLE, TRAINED_MODEL_FEATURES_EXAMPLE, ModelInfo, PredictionResponse

DEFAULT_API_URL = os.environ.get("CREDIT_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")

# Keys match the API values. Labels are specific to the Vietnamese interface.
OPTIONS = {
    "purpose": {
        "others": "Lý do khác",
        "car (new)": "Mua ô tô mới",
        "car (used)": "Mua ô tô cũ",
        "furniture/equipment": "Nội thất hoặc thiết bị",
        "radio/television": "Radio hoặc TV",
        "domestic appliances": "Thiết bị gia dụng",
        "repairs": "Sửa chữa",
        "education": "Giáo dục",
        "vacation": "Du lịch",
        "retraining": "Đào tạo lại",
        "business": "Kinh doanh",
    },
    "housing": {"for free": "Ở miễn phí", "rent": "Thuê nhà", "own": "Sở hữu nhà"},
    "employment": {
        "unemployed": "Chưa có việc làm",
        "<1": "Dưới 1 năm",
        "1<=X<4": "Từ 1 đến dưới 4 năm",
        "4<=X<7": "Từ 4 đến dưới 7 năm",
        ">=7": "Từ 7 năm trở lên",
    },
    "checking_status": {
        "no account": "Không có tài khoản",
        "< 0 DM": "Dưới 0 DM",
        "0-200 DM": "Từ 0 đến dưới 200 DM",
        ">= 200 DM / salary": "Từ 200 DM hoặc có lương chuyển khoản",
    },
    "savings_status": {
        "unknown / none": "Không có hoặc chưa rõ",
        "< 100 DM": "Dưới 100 DM",
        "100-500 DM": "Từ 100 đến dưới 500 DM",
        "500-1000 DM": "Từ 500 đến dưới 1.000 DM",
        ">= 1000 DM": "Từ 1.000 DM trở lên",
    },
    "credit_history": {
        "delay in the past": "Từng trả chậm",
        "critical account": "Tài khoản tín dụng có vấn đề",
        "no credits / all paid back": "Chưa vay hoặc đã trả hết",
        "existing paid back so far": "Khoản vay hiện tại trả đúng hạn",
        "all paid back at this bank": "Đã trả hết các khoản vay tại ngân hàng này",
    },
    "other_parties": {"none": "Không có", "co applicant": "Đồng vay", "guarantor": "Bảo lãnh"},
    "property_magnitude": {
        "unknown / none": "Không có hoặc chưa rõ",
        "car or other": "Ô tô hoặc tài sản khác",
        "building society / life insurance": "Tiết kiệm nhà ở hoặc bảo hiểm nhân thọ",
        "real estate": "Bất động sản",
    },
    "other_payment_plans": {"bank": "Ngân hàng", "stores": "Cửa hàng", "none": "Không có"},
}


def notebook_fields() -> dict[str, str]:
    accounts = {"unknown": "Chưa rõ", "little": "Ít", "moderate": "Trung bình", "rich": "Nhiều"}
    purposes = {
        "radio/TV": "Radio hoặc TV",
        "car": "Mua ô tô",
        "vacation/others": "Du lịch hoặc mục đích khác",
        **{key: OPTIONS["purpose"][key] for key in (
            "business", "domestic appliances", "education", "furniture/equipment", "repairs"
        )},
    }

    def choose(key, label, labels):
        values = list(labels)
        return st.selectbox(
            label, values, index=values.index(TRAINED_MODEL_FEATURES_EXAMPLE[key]),
            format_func=labels.__getitem__, key=f"notebook_{key}",
        )

    fields = {"purpose": choose("purpose", "Mục đích vay", purposes)}
    left, right = st.columns(2)
    with left:
        fields["job"] = choose("job", "Nhóm nghề nghiệp", {
            "0": "Không có việc làm hoặc lao động phổ thông không cư trú",
            "1": "Lao động phổ thông có cư trú",
            "2": "Lao động có kỹ năng",
            "3": "Chuyên gia hoặc quản lý",
        })
        fields["checking_account"] = choose("checking_account", "Tài khoản thanh toán", accounts)
    with right:
        fields["housing"] = choose("housing", "Tình trạng nhà ở", {
            "own": "Sở hữu nhà", "rent": "Thuê nhà", "free": "Ở miễn phí",
        })
        fields["saving_accounts"] = choose(
            "saving_accounts", "Tài khoản tiết kiệm", {**accounts, "quite rich": "Khá nhiều"}
        )
    return fields


def openml_fields() -> dict[str, Any]:
    features = {}
    purpose_col, installment_col = st.columns(2)
    with purpose_col:
        features["purpose"] = select_feature("purpose", "Mục đích vay")
    with installment_col:
        features["installment_commitment"] = st.selectbox(
            "Nhóm tỷ lệ trả góp",
            options=[1, 2, 3, 4],
            index=1,
            format_func=lambda value: f"Nhóm {value}",
            key="installment_commitment",
            help="Mã nhóm tỷ lệ trả góp trong bộ dữ liệu German Credit.",
        )

    st.divider()
    st.markdown("**Người vay**")
    age_col, employment_col = st.columns(2)
    with age_col:
        features["age"] = number_feature("age", "Tuổi")
    with employment_col:
        features["employment"] = select_feature("employment", "Thời gian làm việc")
    housing_col, property_col = st.columns(2)
    with housing_col:
        features["housing"] = select_feature("housing", "Tình trạng nhà ở")
    with property_col:
        features["property_magnitude"] = select_feature("property_magnitude", "Tài sản sở hữu")

    st.divider()
    st.markdown("**Tài chính và tín dụng**")
    checking_col, savings_col = st.columns(2)
    with checking_col:
        features["checking_status"] = select_feature("checking_status", "Tài khoản thanh toán")
    with savings_col:
        features["savings_status"] = select_feature("savings_status", "Tài khoản tiết kiệm")
    history_col, payment_col = st.columns(2)
    with history_col:
        features["credit_history"] = select_feature("credit_history", "Lịch sử tín dụng")
    with payment_col:
        features["other_payment_plans"] = select_feature("other_payment_plans", "Kế hoạch thanh toán khác")
    features["other_parties"] = select_feature("other_parties", "Bên đồng vay hoặc bảo lãnh")
    return features


def select_feature(key: str, label: str) -> str:
    labels = OPTIONS[key]
    values = list(labels)
    return st.selectbox(
        label,
        values,
        index=values.index(OPENML_FEATURES_EXAMPLE[key]),
        format_func=labels.__getitem__,
        key=key,
    )


def number_feature(key: str, label: str, step: int = 1) -> int:
    return st.number_input(label, min_value=1, value=OPENML_FEATURES_EXAMPLE[key], step=step, key=key)


def show_api_status(api_url: str) -> str | None:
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
        try:
            response = requests.get(f"{api_url}/model/info", timeout=3)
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


def predict(features: dict[str, Any], api_url: str) -> None:
    st.session_state.pop("prediction", None)
    payload = {"features": features}

    if not api_url:
        st.error("Nhập địa chỉ API để gửi hồ sơ.")
        return

    try:
        with st.spinner("Đang gửi hồ sơ…"):
            response = requests.post(f"{api_url}/predict", json=payload, timeout=10)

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

    st.session_state["prediction"] = (payload, result, api_url)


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
    model_name = show_api_status(api_url)

    st.markdown(":material/account_balance: **CREDIT RISK**  ·  Hệ thống thẩm định tín dụng", anchors=False)
    st.divider()
    st.title("Đánh giá hồ sơ vay")
    st.caption("Nhập thông tin khách hàng và khoản vay để nhận kết quả phân tích.")
    st.space("small")

    form_column, result_column = st.columns([2.15, 1], gap="large")

    with form_column, st.container(border=True):
        st.subheader("Thông tin hồ sơ")
        st.caption("Điền đầy đủ các thông tin bên dưới.")
        st.divider()
        currency = st.radio("Đơn vị khoản vay", ["DM", "VND"], horizontal=True)
        with st.form("applicant", border=False):
            features = {}

            st.markdown("**Khoản vay**")
            amount_col, duration_col = st.columns(2)
            with amount_col:
                if currency == "VND":
                    amount_vnd = st.number_input("Số tiền vay (VND)", min_value=1, value=50_000_000, step=1_000_000)
                    vnd_per_dm = st.number_input(
                        "Tỷ lệ quy đổi (VND / DM)",
                        min_value=0,
                        value=0,
                        step=100,
                        help="Nhập số VND tương ứng với 1 DM để quy đổi đầu vào cho mô hình.",
                    )
                    st.caption("DM là đơn vị gốc của bộ dữ liệu German Credit. Nhập tỷ lệ quy đổi để đánh giá.")
                else:
                    features["credit_amount"] = number_feature("credit_amount", "Số tiền vay (DM)", step=100)
            with duration_col:
                features["duration"] = number_feature("duration", "Thời hạn vay (tháng)")
            if model_name == "random_forest":
                features.update(openml_fields())
            else:
                features.update(notebook_fields())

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
            if currency == "VND" and vnd_per_dm <= 0:
                st.session_state.pop("prediction", None)
                st.error("Nhập tỷ lệ quy đổi VND / DM lớn hơn 0.")
            else:
                if currency == "VND":
                    features["credit_amount"] = max(1, round(amount_vnd / vnd_per_dm))
                    st.caption(f"Số tiền gửi đến mô hình: {features['credit_amount']:,} DM")
                predict(features, api_url)

        prediction = st.session_state.get("prediction")
        if prediction is None:
            if not submitted:
                st.space("medium")
                st.subheader("Chưa có kết quả")
                st.caption("Hoàn tất thông tin hồ sơ và chọn Đánh giá hồ sơ.")
                st.space("medium")
            return

        request, result, prediction_api_url = prediction
        st.altair_chart(
            probability_chart(result.probability),
            width="content",
            theme=None,
        )
        st.markdown("**Xác suất vỡ nợ**")
        if result.model_version != "mock":
            st.caption(f"Phiên bản mô hình · {result.model_version}")

        st.divider()
        with st.expander("Dữ liệu gửi và phản hồi API"):
            st.code(f"POST {prediction_api_url}/predict", language=None)
            st.json({"request": request, "response": result.model_dump()})


if __name__ == "__main__":
    main()

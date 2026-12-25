"""The result sheet of the Streamlit page: it must explain the decision the API returned."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

if not all(importlib.util.find_spec(name) for name in ("streamlit", "requests")):
    raise unittest.SkipTest("requirements-ui.txt not installed")

import requests
from streamlit.testing.v1 import AppTest

from app.rules import decide, evaluate_rules, load_rule_set
from app.schemas import TRAINED_MODEL_FEATURES_EXAMPLE, PredictionResponse
from credit_risk_ui import STYLE, result_sheet, vn_number

PAGE = Path(__file__).resolve().parents[1] / "credit_risk_ui.py"


def response(probability, threshold=0.103, explanation=None, **changes):
    features = {**TRAINED_MODEL_FEATURES_EXAMPLE, **changes}
    rules = load_rule_set()
    outcome = evaluate_rules(features, rules)
    policy = decide(probability, threshold, outcome.hits)
    return features, PredictionResponse(
        probability=probability,
        model_version="test",
        decision=policy.decision,
        reason_codes=list(policy.reason_codes),
        rules_not_evaluated=outcome.not_evaluated,
        rule_set_version=rules.version,
        threshold=threshold,
        rule_limits=rules.model_dump(exclude={"version"}),
        explanation=explanation,
    )


# The champion's explanation of a made-up rejected applicant (docs/responsible-ai.md, section 2.3).
RISKY = dict(
    issued_amount=6000.0,
    initial_loan_duration=60,
    initial_interest_rate=0.32,
    combined_income=900.0,
    country="Spain",
    customer_risk_rating="E",
)
EXPLANATION = {
    "reference_probability": 0.0765,
    "top_factors": [
        {"field": "customer_risk_rating", "value": "E", "reference_value": "B", "contribution": 0.1705},
        {"field": "country", "value": "Spain", "reference_value": "Finland", "contribution": 0.1135},
        {"field": "issued_amount", "value": 6000.0, "reference_value": 1036.0, "contribution": 0.0892},
    ],
    "other_contribution": 0.0936,
}


def sheet(*args, **changes):
    return result_sheet(*response(*args, **changes))


class ResultSheetTests(unittest.TestCase):
    def test_referral_names_the_rule_and_what_the_probability_alone_would_decide(self):
        page = sheet(0.4, customer_risk_rating="F")
        self.assertIn("Chuyển chuyên viên thẩm định", page)
        self.assertIn("Hạng rủi ro F thuộc nhóm phải có người xem xét.", page)
        self.assertIn("Chạm 1/4", page)
        self.assertIn("Nếu chỉ xét xác suất, hồ sơ sẽ bị từ chối.", page)
        self.assertIn("hồ sơ sẽ được phê duyệt.", sheet(0.05, customer_risk_rating="F"))

    def test_rejection_and_approval_name_the_threshold(self):
        self.assertIn("xác suất vỡ nợ 20,0% cao hơn ngưỡng 10,3%", sheet(0.2))
        self.assertIn("xác suất vỡ nợ 5,0% thấp hơn ngưỡng 10,3%", sheet(0.05))
        self.assertIn('class="sheet reject"', sheet(0.103))  # at the threshold

    def test_every_reason_is_listed(self):
        page = sheet(0.4, issued_amount=15000, initial_loan_duration=150, combined_income=None)
        for reason in ("15.000 EUR vượt mức 10.000 EUR", "150 tháng vượt mức 120 tháng", "Chưa rõ thu nhập"):
            self.assertIn(reason, page)
        self.assertIn("Chạm 3/4", page)

    def test_the_page_renders_and_shows_the_result_after_submit(self):
        answer = Mock(status_code=200, json=lambda: response(0.4, customer_risk_rating="F")[1].model_dump())
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        self.assertFalse(page.exception)
        with patch("requests.post", return_value=answer):
            page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertIn("prediction", page.session_state)

        with patch("requests.post", side_effect=requests.ConnectionError):
            page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.error), 1)
        self.assertNotIn("prediction", page.session_state)  # no stale result beside the error

    def test_rejection_shows_the_fields_that_raised_the_risk(self):
        page = sheet(0.5433, explanation=EXPLANATION, **RISKY)
        self.assertIn('class="sheet reject"', page)
        self.assertIn("3. Yếu tố làm tăng rủi ro", page)
        self.assertIn("Hồ sơ điển hình có xác suất vỡ nợ 7,7%, hồ sơ này 54,3%.", page)
        for label, value, typical, points in [
            ("Hạng rủi ro", "E", "điển hình B", "+17,1 điểm"),
            ("Quốc gia", "Tây Ban Nha", "điển hình Phần Lan", "+11,4 điểm"),
            ("Số tiền vay", "6.000 EUR", "điển hình 1.036 EUR", "+8,9 điểm"),
            ("Các trường còn lại", "", "", "+9,4 điểm"),
        ]:
            for text in filter(None, (label, value, typical, points)):
                self.assertIn(text, page)
        # Bars are scaled to the largest contribution, in the order the API ranked them.
        widths = [page.index(f"width:{w}%") for w in ("100", "66.6", "52.3")]
        self.assertEqual(widths, sorted(widths))

    def test_explanation_values_are_formatted_and_escaped(self):
        factors = [
            {"field": "combined_income", "value": None, "reference_value": 2342.885, "contribution": 0.05},
            {"field": "initial_interest_rate", "value": 0.32, "reference_value": 0.1805, "contribution": 0.02},
            {"field": "initial_loan_duration", "value": 84.0, "reference_value": 60.0, "contribution": 0.01},
            {"field": "country", "value": "<b>Mars</b>", "reference_value": "Finland", "contribution": 0.004},
        ]
        explanation = {"reference_probability": 0.0765, "top_factors": factors, "other_contribution": -0.021}
        page = sheet(0.3, explanation=explanation)
        for text in ("Chưa rõ", "2.343 EUR", "32%", "18,05%", "84 tháng", "60 tháng", "−2,1 điểm"):
            self.assertIn(text, page)
        self.assertIn("&lt;b&gt;Mars&lt;/b&gt;", page)
        self.assertNotIn("<b>Mars</b>", page)

    def test_no_explanation_no_third_step(self):
        self.assertNotIn("3. Yếu tố", sheet(0.2))  # the API could not explain this rejection
        self.assertNotIn("3. Yếu tố", sheet(0.05))

    def test_style_has_no_tag_like_text(self):
        """Streamlit's sanitizer drops the whole style block when its CSS contains "<" and a letter."""
        css = STYLE.replace("<style>", "").replace("</style>", "")
        self.assertNotIn("<", css)

    def test_vietnamese_numbers(self):
        self.assertEqual([vn_number(v) for v in (100, 2500.0, 12500.5)], ["100", "2.500", "12.500,5"])


if __name__ == "__main__":
    unittest.main()

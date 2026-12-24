"""The Streamlit page: it explains the decision the API returned and calls the model chosen at the top."""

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
from credit_risk_ui import API_URL, STYLE, SURVIVAL, result_sheet, vn_number

PAGE = Path(__file__).resolve().parents[1] / "credit_risk_ui.py"


def response(probability, threshold=0.103, **changes):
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
    )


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

    def test_style_has_no_tag_like_text(self):
        """Streamlit's sanitizer drops the whole style block when its CSS contains "<" and a letter."""
        css = STYLE.replace("<style>", "").replace("</style>", "")
        self.assertNotIn("<", css)

    def test_vietnamese_numbers(self):
        self.assertEqual([vn_number(v) for v in (100, 2500.0, 12500.5)], ["100", "2.500", "12.500,5"])


class ModelChoiceTests(unittest.TestCase):
    def test_each_choice_calls_its_own_model_and_hides_other_results(self):
        def sheets(page):
            return [h for h in page.get("html") if 'class="sheet' in h.proto.body]

        answer = Mock(status_code=200, json=lambda: response(0.05)[1].model_dump())
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        with patch("requests.post", return_value=answer) as post:
            for product, url in (("Investor", API_URL), (SURVIVAL, f"{API_URL}/survival")):
                page.radio[0].set_value(product).run()
                self.assertFalse(page.exception)
                self.assertEqual(sheets(page), [])
                page.button[0].click().run()
                self.assertFalse(page.exception)
                self.assertEqual(post.call_args.args[0], f"{url}/predict")
                self.assertEqual(len(post.call_args.kwargs["json"]["features"]), 7)
                self.assertIn("Phê duyệt", sheets(page)[0].proto.body)

    def test_bondora_has_its_own_form(self):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.radio[0].set_value("Bondora PD12").run()
        self.assertFalse(page.exception)
        self.assertEqual([b.label for b in page.button], ["Ước lượng PD12"])


if __name__ == "__main__":
    unittest.main()

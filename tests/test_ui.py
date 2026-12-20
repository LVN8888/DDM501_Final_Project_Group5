"""The Streamlit form sends the loan to the model chosen in the sidebar."""

import importlib.util
import unittest
from unittest.mock import Mock, patch

API = "http://127.0.0.1:8000"


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "requirements-ui.txt is not installed")
class ModelChoiceTests(unittest.TestCase):
    def test_each_choice_calls_its_own_model_and_hides_other_results(self):
        from streamlit.testing.v1 import AppTest

        from credit_risk_ui import SURVIVAL

        answer = {"probability": 0.25, "model_version": "v1", "decision": "approve", "rule_set_version": "RB-2.0"}
        answer |= {"reason_codes": [], "rules_not_evaluated": []}
        info = Mock(json=lambda: {"status": "ok", "ready": True, "name": "test", "version": "v1"})
        with (
            patch("requests.get", return_value=info) as get,
            patch("requests.post", return_value=Mock(status_code=200, json=lambda: answer)) as post,
        ):
            app = AppTest.from_file("../credit_risk_ui.py", default_timeout=30).run()
            for product, url in (("Investor", API), (SURVIVAL, f"{API}/survival")):
                app.radio[0].set_value(product).run()
                self.assertFalse(app.exception)
                self.assertEqual(get.call_args.args[0], f"{url}/model/info")
                self.assertIn("Chưa có kết quả", [s.value for s in app.subheader])
                next(b for b in app.button if b.label == "Đánh giá hồ sơ").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(post.call_args.args[0], f"{url}/predict")
                self.assertEqual(len(post.call_args.kwargs["json"]["features"]), 7)
                self.assertIn("Quyết định: Phê duyệt", [s.value for s in app.success])


if __name__ == "__main__":
    unittest.main()

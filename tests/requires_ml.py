"""Import first in a test module that needs requirements-ml.txt.

The "API and monitoring checks" CI job installs requirements.txt only and discovers every test
module; importing this module there skips the whole module instead of failing on its imports.
"""

import importlib.util
import unittest

PACKAGES = ("numpy", "pandas", "sklearn", "joblib")

if not all(importlib.util.find_spec(name) for name in PACKAGES):
    raise unittest.SkipTest("requirements-ml.txt not installed")

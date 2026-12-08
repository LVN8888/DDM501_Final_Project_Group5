"""Entry point reserved for future model evaluation.

CI runs it after pulling the registered model from R2 into models/ (`make ci-model`).
Contract:
- read the model files from models/ and evaluate them on the held-out test split;
- write the results to reports/ (CI uploads that folder as an artifact);
- exit with a non-zero code when a quality or fairness gate fails, so CI blocks the release.
"""


def main() -> None:
    # TODO: Define evaluation metrics, fairness checks and interpretation.
    raise NotImplementedError("Model evaluation has not been implemented yet.")


if __name__ == "__main__":
    main()

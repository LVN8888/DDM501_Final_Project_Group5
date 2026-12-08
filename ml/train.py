"""Entry point reserved for the future training pipeline.

Run it with `make train` (checks that the training code is committed first).
Contract with the model registry (ml/registry.py) and CI:
- save every file the API and ml.evaluate need into models/ (for example model.joblib
  and metadata.json with the decision threshold and CV metrics);
- `make push-model` then uploads everything in models/ to R2 and writes models/manifest.json.
"""


def main() -> None:
    # TODO: Load German Credit, validate data and split train/validation/test.
    # TODO: Train Random Forest, choose the threshold and save the approved bundle into models/.
    raise NotImplementedError("Training pipeline has not been implemented yet.")


if __name__ == "__main__":
    main()

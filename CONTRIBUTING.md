# Contributing to `RMT-GLS`

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Install dependencies: `pip install -e ".[dev]"` (or `pip install -r requirements.txt`).
3. Run the verification test suite before submitting a PR:
   ```bash
   python -m pytest tests/test_suite.py -v
   ```
4. Preserve strict zero-label-leakage guarantees across all preprocessing, feature screening, batch detection, and clustering pipelines (never pass ground-truth `y` into `run_method()`).

## Contributors

- [RockingRupankar](https://github.com/RockingRupankar)
- [iamtrinankur](https://github.com/iamtrinankur)
- [TechieAnubhab](https://github.com/TechieAnubhab)

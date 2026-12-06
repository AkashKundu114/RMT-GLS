# Contributing to `DMSC-GLS`

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Install dependencies: `pip install -e ".[dev]"`.
3. Run the test suite before submitting a PR:
   ```bash
   python -m pytest tests/test_suite.py -v
   ```
4. Keep all algorithm implementations strictly zero-label-leakage (never pass ground-truth `y` into `run_method()`).

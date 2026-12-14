# Contributing to `RMT-GLS`

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Install dependencies: `pip install -e ".[dev]"` (or `pip install -r requirements.txt`).
3. Run the verification test suite before submitting a PR:
   ```bash
   python -m pytest tests/test_suite.py -v
   ```
4. Preserve strict zero-label-leakage guarantees across all preprocessing, feature screening, batch detection, and clustering pipelines (never pass ground-truth `y` into `run_method()`).
5. **Co-Author Sign-Off:** Co-authors wishing to register their GitHub account in the repository's Contributors list can add their sign-off entry in [`AUTHORS.md`](AUTHORS.md), commit with their GitHub-linked email (`git commit -s`), and push or open a pull request.

## Contributors

- [RockingRupankar](https://github.com/RockingRupankar)
- [iamtrinankur](https://github.com/iamtrinankur)

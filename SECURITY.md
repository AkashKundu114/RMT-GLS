# Security Policy

## Supported Versions

Security fixes and dependency updates are applied to the latest release and `main` branch:

| Version | Supported |
| --- | --- |
| `v1.0.x` (`main`) | Yes |

## Scope and Data Handling

`RMT-GLS` is an offline scientific benchmarking and clustering library. It does not run a network service, collect telemetry, or require API credentials.

When reproducing the 47 real-world cohorts via `python data/download_cohorts.py`, datasets are fetched from public academic repositories (such as OpenML, UCI, and scikit-learn) and cached locally under `data/cohorts/`.

## Reporting a Vulnerability

If you discover a security issue (for example, in dependency handling, dataset parsing, or pickle/parquet deserialization), please report it privately rather than opening a public issue:

- **Email:** `akashkundu1152@gmail.com`
- **GitHub Private Reporting:** Use the repository's **Security -> Advisories -> Report a vulnerability** tab if enabled.

Please include a clear description of the issue, steps to reproduce, and the affected file paths or versions. You can expect an initial acknowledgment within 5 business days.

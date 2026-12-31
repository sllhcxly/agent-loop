# Dependency and provenance review

Agent Loop V6 is distributed under Apache-2.0. See LICENSE.
The package declares no third-party runtime dependencies. CPython is supplied by
the user under the Python Software Foundation license. Neither Python nor the
external packages below are bundled in the wheel.

## Development dependencies

Versions observed during the clean Windows CPython 3.12 install. License identifiers
were checked against package metadata or included license files. The lock file
covers the development group. Build isolation may resolve newer build tools.

| Package | Version | License | Use |
| --- | --- | --- | --- |
| pytest | 9.2.0 | MIT | tests |
| colorama | 0.4.6 | BSD-3-Clause | Windows console |
| iniconfig | 2.3.1 | MIT | test configuration |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | tests and build |
| pluggy | 1.7.0 | MIT | tests and build |
| Pygments | 2.21.1 | BSD-2-Clause | test output |
| Hatchling | 1.33.0 | MIT | build backend |
| editables | 0.6 | MIT | editable install |
| pathspec | 1.1.1 | MPL-2.0 | build file selection |
| tomlkit | 0.15.3 | MIT | build configuration |
| trove-classifiers | 2026.9.21.13 | Apache-2.0 | build metadata |

## Exclusions and scope

The research checkout referenced a sibling tau2-bench checkout (MIT, copyright
2025 Sierra Research). Its package, adapter, retail seed data and scenarios are
excluded. Some project-authored baseline code retains retail-specific branches.
No weights, remote services, third-party task datasets, raw run archives or model
responses are distributed. M5 generates synthetic files locally.

This inventory covers declared dependencies and the selected source tree. It
does not establish ownership of every historical contribution. Confirm authorship
and redistribution rights before publication, especially for prompts and fixtures.

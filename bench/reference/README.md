# Frozen Python benchmark reference

`python_reference.json` contains the final live Python (`nv_broadcast`)
benchmark numbers captured before the Python backend was removed.

- Captured: 2026-12-06T13:32:55Z (git `ce58834`, branch `feat/rust-port`)
- Profile: `full`, suites: all
- Command:
  `/home/.../.venv/bin/python bench/run_suite.py --targets baseline,python,rust --suites all --profile full --rust-release --python-bin <venv-python>`
  (venv path intentionally not recorded in the JSON; see `meta` for host/Python version)
- Host: 13th Gen Intel Core i7-13700HX, NVIDIA GeForce RTX 4050 Laptop GPU

The Python engine is no longer shipped, so these numbers are frozen.
The bench harness replays them via `PythonReferenceAdapter`
(`bench/adapters/python_reference_adapter.py`) for Rust-vs-Python gates
and comparison tables. Do not regenerate this file from a live Python
target; to refresh Rust numbers, run the harness and update
`bench/RESULTS.md` — the frozen Python column stays as captured here.
Absolute temp paths and WAV paths were stripped when this file was created.

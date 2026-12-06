# Rust test fixtures (frozen)

These JSON/conf files are frozen golden outputs of the retired Python
backend (`nv_broadcast/`), captured by `scripts/generate_oracle_fixtures.py`
before that backend was deleted.

They are test oracles only: the Rust crates compare their behavior
against these expected values (config sanitization/conflicts, API
contract, CLI flags, DSP, PipeWire filter configs).

**Do not regenerate these fixtures.** The generator script was removed
together with the Python backend. If a fixture is wrong, fix the Rust
test expectation deliberately in a commit explaining why — do not
re-run a generator.

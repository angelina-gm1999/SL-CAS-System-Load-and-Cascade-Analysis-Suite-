Test & Validation Suite
  
  This directory contains the full verification and validation suite for SL-CAS.
  
  The test structure is intentionally layered to distinguish between:
    - mathematical correctness
    - system assembly integrity
    - behavioral dynamics
    - real-world proxy demonstrations

Test Structure

`unit/`
  Low-level unit tests covering:
  - node state evolution
  - threshold logic
  - propagation operators
  - filtering and noise models
  - deterministic numerical behavior
  
These tests validate internal correctness in isolation.



`system/`
  System-level tests covering:
    - engine assembly (`build_engine`)
    - end-to-end execution
    - cascade activation
    - determinism under fixed seeds
    - error handling for malformed configurations
    - small-scale stress and performance sanity

  These tests validate correct behavior of the fully assembled engine.

 `examples/`
  Runnable scenario demonstrations intended for inspection and manual execution.
  These scripts are *not assertions-based tests*, but controlled validation scenarios that:
    - inject structured stress signals
    - demonstrate causal propagation and lag
    - show threshold-based state transitions
    - illustrate recovery and stabilization dynamics

Included examples:
  - Gradual stress accumulation (synthetic)
  - Shock injection scenarios
  - Feedback loop stability
  - Real-world public data proxy (Port of Los Angeles TEU throughput)

Data Sources

  - Port of Los Angeles – Monthly Container Statistics (public)
    Used as a logistics stress proxy in validation examples.

Running Tests

Run all tests:

```bash
pytest -q

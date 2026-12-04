# Agent Guidelines for Strata

Instructions for AI coding agents contributing to Strata. Also read [`CONTRIBUTING.md`](./CONTRIBUTING.md), [`README.md`](./README.md), and [`pixi.toml`](./pixi.toml) before making changes.

---

## 1. Recommended Skills

Before writing or editing Mojo code, pull Modular's official Mojo agent skills from [`modular/skills`](https://github.com/modular/skills) so syntax, ownership patterns, and standard library imports match Mojo 1.0+:

- **`mojo-syntax`** *(strongly recommended for all code edits)*: Modern Mojo syntax, lifetimes/ownership conventions, and anti-pattern fixes.
- **`mojo-python-interop`**: When working on `strata/core/interop.mojo`, NumPy/SciPy conversions, or Python-backed scripts/benchmarks.
- **`mojo-gpu-fundamentals`**: When writing or optimizing GPU kernels.

Install or update via the Skills CLI (`.agents/` and `skills-lock.json` are already in `.gitignore`):

```bash
npx skills add modular/skills --skill mojo-syntax
npx skills add modular/skills        # Install the full Modular skill set
npx skills update                    # Keep installed skills up to date
```

---

## 2. Implementation & Edit Workflow

Follow this workflow when implementing features or non-trivial changes:

1. **Understand the feature first**: Study the mathematical specification, scikit-learn API/numerical parity requirements, edge cases, and existing patterns in sibling `strata/` modules before writing code.
2. **Implement incrementally**: Work one function or logical chunk at a time, stopping at clean, self-contained commit boundaries (e.g., math/kernel helpers → estimator → exports/docs).
3. **Write high-signal tests**: Add unit and integration tests in `tests/test_<name>.mojo` for each chunk following **Section 5 (Testing Standards)**, and register the test task in `pixi.toml` (`test-<name>` and `test-all`).
4. **Aggressively self-audit**: Review every line of your diff for bugs, numerical instability, overflow/underflow, `NaN`/`Inf` edge cases, ownership/aliasing mistakes, compiler warnings, and docstring formatting issues.
5. **Commit cadence & contributor preference**: Follow the contributor's preferred review cadence—if they want to review each chunk before committing, pause and present the diff, test results, and self-audit notes first; otherwise commit clean logical chunks following **Section 7 (Git & Commit Style)**. Never push or rewrite history unless explicitly asked.
6. **Finalize once the entire feature is complete**:
   - Update documentation (`scripts/generate_docs.py`, `README.md`, `CONTRIBUTING.md`).
   - Run `pixi run pre-pr` and verify 100% of test suites pass with zero compiler errors/warnings and clean generated docs.

### PRs

Keep PRs small, focused, and easy to review. Each pull request should address a single issue or feature (e.g. one bug or one estimator). If a change touches unrelated parts of the codebase, split it into separate PRs.

Before opening a PR:
* **Link the issue:** Reference the relevant issue number (e.g., `Fixes #123`) in the description.
* **Include tests:** Add or update unit tests covering your changes, and verify the full test suite passes locally.
* **Keep the diff clean:** Run the linter and formatter, and avoid unrelated whitespace or styling changes.
* **Write a clear description:** Explain *what* changed and *why*, including screenshots or logs for UI or behavior updates.

Draft PRs are welcome early if you want feedback on your approach before finishing implementation.

---

## 3. Codebase Architecture & Conventions

- **Module layout**: Estimators and utilities live under `strata/<module>/` (`base`, `core`, `exceptions`, `utils`, `preprocessing`, `model_selection`, `metrics`, `linear_model`, `svm`, `naive_bayes`, `cluster`, `mixture`, `tree`, `ensemble`, `decomposition`, `neighbors`, `compose`, `io`).
- **Exports**: Re-export every public struct/function in `strata/<module>/__init__.mojo` and top-level `strata/__init__.mojo`.
- **Pure Mojo vs. LAPACK/BLAS**: Prefer pure Mojo implementations (zero external dependencies) whenever practical so estimators run directly with `mojo run`. Only rely on LAPACK/BLAS routines in `strata/core/linalg.mojo` when justified; add `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas` to the `pixi.toml` test task if the test links LAPACK/BLAS.
- **Internal helpers & doc generation**: Put private helper structs (e.g., `_GMMState`, `_SMOResult`) in `_`-prefixed internal modules (e.g., `_gmm_math.mojo`, `_smo.mojo`, `_kernels.mojo`) rather than in public estimator files listed in `scripts/generate_docs.py`'s `MODULE_METADATA`, since `generate_docs.py` generates a reference page for every `struct` declared in documented files.

---

## 4. Coding Standards

### Memory, Ownership, & Copy Semantics
- **Non-owning views**: Use `MatrixView` for strided reads and sub-matrix slices to avoid unnecessary allocations.
- **Explicit moves & copies**: Use `^` when transferring ownership into struct fields or returns, and call `.copy()` explicitly when duplicating buffers.
- **Copy/Move constructors**: Public estimators must implement `__init__(out self, *, copy: Self)`, `__init__(out self, *, deinit move: Self)`, and `copy(self) -> Self`, deep-copying nested containers (such as `List[Matrix[...]]`).
- **Avoid partial moves across `raises`**: Do not move a sub-field out of a multi-field struct (`s.field^`) while sibling fields remain live across a `raises` call; copy or destructure cleanly.

### Data Types & Numerical Precision
- **Low-level kernels**: Parameterize by `DType` and operate homogeneously.
- **Estimators**: Parameterize by `compute_dtype: DType = DType.float64` and assert floating-point precision in `__init__` via `check_floating_dtype[Self.compute_dtype, "EstimatorName"]()`.
- **Intermediate precision**: Cast inputs at entry points via `X.cast[Self.compute_dtype]()`, and accumulate numerically sensitive reductions (log-sum-exp, centered scatter/covariance, Cholesky) in `Float64` before casting back to `Scalar[Self.compute_dtype]`.
- **Numerical tolerances**: Note that Mojo's `std.math.log` has ~`1e-10` `Float64` precision; keep this in mind when writing tight log-space test assertions.

### Trait Contracts (`strata.base` & `strata.io`)
Implement the applicable traits cleanly:
- `Transformer`: `fit[in_dtype](mut self, X)`, `transform[in_dtype](self, X) -> Matrix[in_dtype]`, `fit_transform[in_dtype](mut self, X) -> Matrix[in_dtype]`
- `Regressor`: `fit[feat_dtype, target_dtype](mut self, X, y)`, `predict[feat_dtype](self, X) -> List[Scalar[feat_dtype]]`
- `Classifier`: `fit[feat_dtype, target_dtype](mut self, X, y)`, `predict[feat_dtype](self, X) -> List[Int]`, `predict_proba[feat_dtype](self, X) -> Matrix[feat_dtype]`
- `Clusterer`: `fit[in_dtype](mut self, X)`, `predict[in_dtype](self, X) -> List[Int]`, `fit_predict[in_dtype](mut self, X) -> List[Int]`
- `Serializable`: `serialize(self, mut writer: BufferWriter)` and `@staticmethod def deserialize(mut reader: BufferReader) raises -> Self` using `write_header`/`check_header`. Validate non-negative lengths and fitted/unfitted shape invariants in `deserialize`.

### Input Validation, Errors, & Exception Safety
- Validate inputs at entry points with `check_array`, `check_X_y`, `check_sparse`, `check_finite`, and `check_is_fitted("EstimatorName", self.is_fitted)`.
- Guard `isnan`/`isinf` explicitly alongside inequality checks (`NaN < 0` evaluates to `False`).
- Raise domain-specific errors from `strata.exceptions` (`InvalidParameterError`, `DimensionMismatchError`, `NotFittedError`, `ConvergenceError`, `DataConversionError`).
- **Strong exception safety**: In `fit()`, validate hyperparameters/data and compute fitted parameters into local variables first, committing to `self.*` and setting `self.is_fitted = True` atomically only on success.
- Use trailing underscores (`coef_`, `classes_`, `n_features_in_`, etc.) on all fitted attributes for scikit-learn parity.

---

## 5. Testing Standards

Write tests that actively try to break the implementation rather than repeating trivial variations of the same happy path.

### Principles
- **Quality over quantity**: Every test function should cover a distinct code path, mathematical invariant, or failure mode. Do not pad test files with near-duplicate tests that only swap dataset numbers while exercising the exact same branches.
- **Assert real values and invariants**: Verify exact outputs and algebraic properties rather than merely checking output shapes or non-crashing execution.
- **Never loosen tolerances to hide bugs**: Only relax an assertion tolerance when justified by known floating-point limits (e.g., `DType.float32` precision or `std.math.log` ~`1e-10` accuracy) and verify the underlying math independently.

### What Every Feature Test Suite Should Cover
1. **Analytical parity & mathematical invariants**: Compare against closed-form formulas or scikit-learn reference outputs, and check structural invariants (e.g., probability rows sum to `1.0`, symmetry, shift invariance to prevent catastrophic cancellation, $A A^{-1} = I$, cross-mode equivalence such as `full` vs. `diag` on diagonal covariances).
2. **Boundary & degenerate inputs**:
   - Single sample (`N = 1` where valid) or `N = K`, single feature (`D = 1`), constant / zero-variance features
   - Extreme scales (very large offsets, tiny variances, extreme logits like `±10000` for log-sum-exp stability)
   - Zero/boundary hyperparameters (e.g., `alpha=0.0`, `tol=0.0`, `max_iter=1`, `reg_covar=0.0` where allowed)
   - Non-contiguous, unsorted, or negative class labels (`[-1, 5, 10]`), and sparse/unseen category gaps
   - `NaN`, `Inf`, negative counts, fractional category codes, and out-of-range inputs
3. **Dtypes & ecosystem integration**: Test `DType.float64`, `DType.float32`, and integer matrices where supported (and verify floating-only methods reject integer inputs cleanly). Test `Dataset` free functions, `Pipeline` composition, and trait conformance.
4. **Isolation & persistence**: Verify `.copy()` deep-copy isolation across refits with different dimensions/labels, and test `dumps`/`loads` round-trips for fitted models, unfitted models, and truncated/corrupted buffers.
5. **Error handling & strong exception safety**: Test every invalid parameter and dimension mismatch, and verify a failing second `fit()` preserves the previously fitted model state intact.

### Runner & Registration
- Place tests in `tests/test_<name>.mojo` using `std.testing.TestSuite` (`TestSuite.discover_tests[__functions_in_module()]().run()`).
- Register `test-<name>` in `pixi.toml` (adding `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas` only if LAPACK/BLAS is linked) and add it to `test-all`.

---

## 6. Docstring & Documentation Standards

All public structs, traits, constructors, methods, and functions must follow the format parsed by `scripts/generate_docs.py`:

1. **Summary line**: Concise imperative sentence on line 1 (max 80 chars, e.g., `"Compute mean squared error..."`).
2. **Spacing**: Single blank line after the summary before details or sections.
3. **Google-style sections**:
   - `Parameters:` — compile-time parameters (`compute_dtype`)
   - `Args:` — runtime constructor/function arguments
   - `Attributes:` — public fitted fields (trailing `_`)
   - `Returns:` — return type and description
   - `Raises:` — exception types and trigger conditions
   - `Examples:` — fenced Mojo block (` ```mojo ... ``` `)
4. **LaTeX math**: Use `$ ... $` inline and `$$ ... $$` for display equations, escaping backslashes as `\\` inside Mojo string literals (`\\sum`, `\\mid`, `\\|w\\|_2`). Never use raw ASCII `||...||` bars (they break Markdown tables).
5. **Doc generator registration**: When adding a public file or module, register it in `MODULE_METADATA` inside `scripts/generate_docs.py`, run `pixi run -e docs build-docs` (or `pixi run generate-docs`), and inspect the generated pages under `website/src/content/docs/reference/` to verify signatures, tables, LaTeX, and examples render cleanly. For adding guides or editing the homepage, see [`website/README.md`](./website/README.md).

---

## 7. Git & Commit Style

- **Topic branches**: Work on a descriptive branch (`feat/<name>`, `fix/<name>`, `docs/<name>`) rather than committing directly to `main`.
- **Conventional Commits**: Format subjects as `<type>(<scope>): <imperative summary>`:
  - **Types**: `feat` (new feature), `fix` (bug fix), `perf` (optimization), `refactor` (restructure without behavior change), `test` (tests only), `docs` (documentation/roadmap), `chore` (tooling, version bumps, recipes), `ci` (CI workflows).
  - **Scope**: Use the affected module or area (`naive_bayes`, `mixture`, `svm`, `core`, `docs`, `release`, `ci`).
  - **Summary**: Lowercase imperative mood, concise (≤ 72 chars), no trailing period (e.g., `feat(mixture): add GaussianMixture covariance and log-density math engine`).
- **Atomic chunks**: Each commit should represent one cohesive logical unit (e.g., math helpers → estimator → docs/release) that compiles and passes its tests independently.
- **Explicit staging**: Stage specific files (`git add <paths>`) instead of blind `git add -A` so unrelated files, scratch outputs, or build artifacts are never swept in. Never push or rewrite history unless explicitly asked.

---

## 8. Verification & Pre-PR Commands

```bash
pixi run format            # Auto-format strata/ and tests/ with mojo format
pixi run format-check      # Verify formatting without modifying files
pixi run build             # Precompile strata into strata.mojoc (must have 0 warnings/errors)
pixi run test-<module>     # Run a targeted test module during development
pixi run test-runner       # Run all tests/test_*.mojo suites in parallel
pixi run generate-docs     # Regenerate website/src/content/docs/reference/ and site-meta.json
pixi run -e docs build-docs # Regenerate API docs and run full Astro Starlight build
pixi run -e docs serve-docs # Preview the Astro Starlight site locally with live reload
pixi run pre-pr            # Full pre-PR suite: format, build, test-runner, generate-docs
pixi run ci                # Mirrors GitHub Actions CI: format-check, build, test-runner, generate-docs
```

For performance-sensitive estimators or kernels, also benchmark against scikit-learn via `pixi run benchmark-quick` or `python benchmarks/runner.py`.

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

# Title
title = doc.add_heading('TP04 - Continuous Integration, Testing and Code Quality', level=1)
title.alignment = WD_ALIGN_PARAGRAPH.LEFT

# Subtitle
subtitle = doc.add_paragraph('Project: IBM Telco Customer Churn | CI: GitHub Actions | Lint: ruff | Tests: pytest')
subtitle.runs[0].font.size = Pt(11)

# Section 1: CI Workflow Setup
doc.add_heading('1. GitHub Actions CI Workflow', level=2)
doc.add_paragraph(
    'A GitHub Actions workflow runs on every push and pull request to the master branch. '
    'The workflow file is at .github/workflows/ci.yml and defines a single job named test that runs on ubuntu-latest.'
)

doc.add_paragraph('Workflow triggers:')
bullets = [
    'push to master branch',
    'pull_request targeting master branch'
]
for b in bullets:
    doc.add_paragraph(b, style='List Bullet')

doc.add_paragraph('Workflow steps:')
steps = [
    'actions/checkout@v4 - fetches the repository code',
    'actions/setup-python@v5 - installs Python 3.12',
    'astral-sh/setup-uv@v4 - installs uv with caching enabled',
    'uv sync --locked --extra dev - installs project dependencies plus dev dependencies (pre-commit, pytest, pytest-cov)',
    'uv run ruff format --check - verifies code formatting without modifying files',
    'uv run ruff check - runs linting rules including import sorting',
    'uv run pytest tests/ -v --cov=telco_churn --cov-report=xml - runs the test suite with verbose output and generates coverage XML',
    'codecov/codecov-action@v4 - uploads coverage.xml to Codecov (fail_ci_if_error: false so coverage issues do not block the pipeline)'
]
for s in steps:
    doc.add_paragraph(s, style='List Bullet')

doc.add_paragraph(
    'The workflow uses uv for fast, reproducible dependency installation. The --locked flag ensures '
    'the exact versions from uv.lock are used. The --extra dev flag pulls the dev dependency group '
    'defined in pyproject.toml which includes pre-commit, pytest and pytest-cov.'
)

# Section 2: Pre-commit Hooks
doc.add_heading('2. Pre-commit Hooks', level=2)
doc.add_paragraph(
    'Pre-commit hooks run locally before each commit to catch formatting and linting issues early. '
    'The configuration is in .pre-commit-config.yaml with three hook groups:'
)

doc.add_paragraph('ruff-check (from astral-sh/ruff-pre-commit@v0.17.3):')
doc.add_paragraph(
    'Runs ruff check --fix on Python files under telco_churn/ and tests/. '
    'The --fix flag automatically corrects safe violations (e.g., unused imports, trailing commas). '
    'Files pattern: ^(telco_churn|tests)/.*\\.py$'
, style='List Bullet')

doc.add_paragraph('ruff-format (from astral-sh/ruff-pre-commit@v0.17.3):')
doc.add_paragraph(
    'Runs ruff format on the same file patterns. This enforces consistent code style '
    '(line length 99, import sorting with known-first-party = ["telco_churn"], force-sort-within-sections = true).',
    style='List Bullet')

doc.add_paragraph('pre-commit-hooks (from pre-commit/pre-commit-hooks@v6.0.0):')
hooks = [
    'trailing-whitespace - removes trailing whitespace from all files',
    'end-of-file-fixer - ensures files end with a single newline'
]
for h in hooks:
    doc.add_paragraph(h, style='List Bullet')

doc.add_paragraph('Local usage:')
doc.add_paragraph('uv run pre-commit install - installs the git hooks', style='List Bullet')
doc.add_paragraph('uv run pre-commit run - runs all hooks on staged files', style='List Bullet')
doc.add_paragraph('uv run pre-commit run --all-files - runs all hooks on the entire codebase', style='List Bullet')

# Section 3: Test Suite
doc.add_heading('3. Test Suite', level=2)
doc.add_paragraph(
    'The test suite lives in tests/ and uses pytest with fixtures defined in conftest.py. '
    'All tests use a synthetic dataset of 16 customers with the six documented model inputs '
    '(tenure, MonthlyCharges, TotalCharges, Contract, InternetService, PaymentMethod). '
    'A LogisticRegression pipeline is fitted on this synthetic data for fast, deterministic tests.'
)

doc.add_heading('3.1 conftest.py Fixtures', level=3)
fixtures = [
    'sample_features - 16-row DataFrame with varied tenure (1-72), MonthlyCharges (20-105), TotalCharges, and all categorical combinations',
    'sample_target - 16 binary churn labels (1/0) independent of features',
    'fitted_pipeline - builds the production pipeline via build_pipeline(LogisticRegression(max_iter=1000, random_state=42)) and fits on sample_features/sample_target using parse_features'
]
for f in fixtures:
    doc.add_paragraph(f, style='List Bullet')

doc.add_heading('3.2 test_input_contract.py', level=3)
doc.add_paragraph('Validates the documented TP02 input parsing and preprocessing contract:')
tests_input = [
    'test_missing_required_feature_is_rejected - dropping a required column (Contract) must raise KeyError with the column name; verifies silent acceptance cannot happen',
    'test_missing_numeric_and_unknown_category_are_supported - NaN in MonthlyCharges must be imputed with the training median; an unseen Contract value ("Five year") must encode as all zeros via OneHotEncoder(handle_unknown="ignore"); both cases must produce finite probabilities'
]
for t in tests_input:
    doc.add_paragraph(t, style='List Bullet')

doc.add_heading('3.3 test_prediction.py', level=3)
doc.add_paragraph('Validates prediction probability behavior:')
tests_pred = [
    'test_probability_contract_uses_the_class_one_column - probabilities must be finite, in [0, 1], normalized per row (sum = 1.0 +/- 1e-12); the positive-class column is selected via fitted_pipeline.classes_.index(1), not by position, ensuring robustness to class ordering'
]
for t in tests_pred:
    doc.add_paragraph(t, style='List Bullet')

doc.add_heading('3.4 test_persistence.py', level=3)
doc.add_paragraph('Validates current-process serialization of the complete fitted pipeline:')
tests_persist = [
    'test_reload_preserves_predictions - joblib.dump/load round-trip must preserve both class predictions (exact equality) and probability scores (rtol=0, atol=1e-12); uses pytest tmp_path fixture for isolation'
]
for t in tests_persist:
    doc.add_paragraph(t, style='List Bullet')

# Section 4: Code Quality (ruff)
doc.add_heading('4. Code Quality with ruff', level=2)
doc.add_paragraph(
    'Ruff configuration lives in pyproject.toml under [tool.ruff] and [tool.ruff.lint]:'
)
ruff_config = [
    'line-length = 99',
    'src = ["telco_churn"] - marks telco_churn as a source root for import resolution',
    'include = ["pyproject.toml", "telco_churn/**/*.py", "tests/**/*.py"] - files to lint',
    'extend-select = ["I"] - enables import sorting rules (isort)',
    '[tool.ruff.lint.isort] known-first-party = ["telco_churn"] - treats telco_churn as first-party for import grouping',
    '[tool.ruff.lint.isort] force-sort-within-sections = true - sorts imports alphabetically within each section'
]
for r in ruff_config:
    doc.add_paragraph(r, style='List Bullet')

doc.add_paragraph('Commands:')
doc.add_paragraph('uv run ruff check - reports violations', style='List Bullet')
doc.add_paragraph('uv run ruff check --fix - auto-fixes safe violations', style='List Bullet')
doc.add_paragraph('uv run ruff format - formats code in place', style='List Bullet')
doc.add_paragraph('uv run ruff format --check - verifies formatting without changes (used in CI)', style='List Bullet')

# Section 5: Coverage Reporting
doc.add_heading('5. Coverage Reporting', level=2)
doc.add_paragraph(
    'pytest-cov generates coverage data during test execution. The CI workflow uses '
    '--cov=telco_churn --cov-report=xml to produce coverage.xml, which is uploaded to Codecov. '
    'Local coverage commands:'
)
cov_cmds = [
    'uv run pytest tests/ --cov=telco_churn - terminal summary',
    'uv run pytest tests/ --cov=telco_churn --cov-report=term-missing - shows uncovered lines',
    'uv run pytest tests/ --cov=telco_churn --cov-report=html - HTML report in htmlcov/',
    'uv run pytest tests/ --cov=telco_churn --cov-report=xml - XML for CI/Codecov'
]
for c in cov_cmds:
    doc.add_paragraph(c, style='List Bullet')

# Section 6: Local Development Workflow
doc.add_heading('6. Local Development Workflow', level=2)
doc.add_paragraph('Recommended commands for daily development:')
workflow = [
    'uv run ruff format - format code',
    'uv run ruff check - lint',
    'uv run pytest tests/ -v - run tests with verbose output',
    'uv run pytest tests/ -v --cov=telco_churn - run tests with coverage',
    'uv run pre-commit run - verify hooks pass on staged changes',
    'uv run pre-commit run --all-files - verify hooks on entire codebase'
]
for w in workflow:
    doc.add_paragraph(w, style='List Bullet')

doc.add_paragraph(
    'The pre-commit hooks (ruff-check with --fix, ruff-format, trailing-whitespace, end-of-file-fixer) '
    'ensure that code committed locally matches the CI checks, reducing CI failures.'
)

# Section 7: CI Verification
doc.add_heading('7. CI Verification Results', level=2)
doc.add_paragraph(
    'All four tests pass locally:'
)
test_results = [
    'tests/test_input_contract.py::test_missing_required_feature_is_rejected PASSED',
    'tests/test_input_contract.py::test_missing_numeric_and_unknown_category_are_supported PASSED',
    'tests/test_prediction.py::test_probability_contract_uses_the_class_one_column PASSED',
    'tests/test_persistence.py::test_reload_preserves_predictions PASSED (requires local temp directory on Windows due to pytest tmp_path permission issue; fixed by setting TMP/.pytest_temp)'
]
for r in test_results:
    doc.add_paragraph(r, style='List Bullet')

doc.add_paragraph(
    'Ruff formatting and linting pass with zero violations on the current codebase. '
    'The CI workflow is configured to run on GitHub Actions and will execute the same checks on every push/PR.'
)

# Save
doc.save('reports/TP04-explanation.docx')
print('Created reports/TP04-explanation.docx')

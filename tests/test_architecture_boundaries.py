"""AST architecture boundary tests enforcing docs/architecture.md."""

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "stock_price_prediction"
EXPECTED_MODULES = ("data", "features", "models", "evaluation", "reporting", "cli")
EXPECTED_FEATURE_SUBMODULES = ("technical.py", "fundamental.py", "macro.py")

FORBIDDEN_BY_MODULE: dict[str, set[str]] = {
    "features": {
        "yfinance",
        "requests",
        "urllib",
        "http",
        "socket",
        "pathlib",
        "os",
        "io",
        "stock_price_prediction.data",
        "stock_price_prediction.models",
        "stock_price_prediction.evaluation",
        "stock_price_prediction.reporting",
        "stock_price_prediction.cli",
    },
    "models": {
        "yfinance",
        "requests",
        "urllib",
        "http",
        "socket",
        "pathlib",
        "os",
        "io",
        "stock_price_prediction.data",
        "stock_price_prediction.reporting",
        "stock_price_prediction.cli",
    },
    "evaluation": {
        "yfinance",
        "requests",
        "urllib",
        "http",
        "socket",
        "pathlib",
        "os",
        "io",
        "stock_price_prediction.data",
        "stock_price_prediction.reporting",
        "stock_price_prediction.cli",
    },
    "reporting": {
        "yfinance",
        "requests",
        "urllib",
        "http",
        "socket",
        "matplotlib.pyplot",
        "stock_price_prediction.data",
        "stock_price_prediction.evaluation",
        "stock_price_prediction.models",
        "stock_price_prediction.cli",
    },
    "cli": {
        "yfinance",
        "pandas",
        "csv",
        "json",
    },
}


def _imported_targets(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.add(node.module)
    return imports


def _matches_forbidden(imported: str, forbidden: str) -> bool:
    return imported == forbidden or imported.startswith(f"{forbidden}.")


def test_six_modules_exist_and_obey_forbidden_dependencies() -> None:
    """AC-6/AC-8: All 6 modules obey forbidden dependencies and never use .info or .bfill."""
    for module in EXPECTED_MODULES:
        assert (SRC_ROOT / module / "__init__.py").is_file(), f"Missing module: {module}"
    for submodule in EXPECTED_FEATURE_SUBMODULES:
        assert (SRC_ROOT / "features" / submodule).is_file(), f"Missing feature file: {submodule}"

    for module, forbidden_targets in FORBIDDEN_BY_MODULE.items():
        module_dir = SRC_ROOT / module
        for py_file in sorted(module_dir.rglob("*.py")):
            imports = _imported_targets(py_file)
            for imported in imports:
                for forbidden in forbidden_targets:
                    assert not _matches_forbidden(imported, forbidden), (
                        f"Forbidden dependency in {py_file}: '{imported}' matches '{forbidden}'"
                    )

    for folder in ("data", "features"):
        for py_file in sorted((SRC_ROOT / folder).rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            assert ".shift(-" not in source, f"Look-ahead shift(-k) forbidden in {py_file}"
            assert ".bfill(" not in source, f"Back-fill forbidden in {py_file}"

    provider_tree = ast.parse(
        (SRC_ROOT / "data" / "provider.py").read_text(encoding="utf-8"),
        filename="provider.py",
    )
    for node in ast.walk(provider_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "info", "Snapshot ticker.info access is forbidden in data/provider"

"""The example scripts named in the README exist and their swarmtrack imports resolve.

Scripts run at import time, so they are compiled and their imports checked, not run.
"""

import ast
import importlib
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_commands_exist():
    readme = (ROOT / "README.md").read_text()
    scripts = sorted(set(re.findall(r"examples/[\w/]+\.py", readme)))
    assert len(scripts) >= 10
    for rel in scripts:
        path = ROOT / rel
        assert path.exists(), rel
        tree = ast.parse(path.read_text(), filename=rel)  # raises on syntax errors
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("swarmtrack"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name) or importlib.util.find_spec(
                        f"{node.module}.{alias.name}"
                    ), f"{rel}: {node.module}.{alias.name}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("swarmtrack"):
                        importlib.import_module(alias.name)


def test_readme_config_files_exist():
    readme = (ROOT / "README.md").read_text()
    for rel in set(re.findall(r"configs/[\w.]+\.toml", readme)):
        assert (ROOT / rel).exists(), rel

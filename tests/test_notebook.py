"""The notebook is the thing reviewers run, so its script paths have to exist in the repo."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_train.ipynb"


def _source() -> str:
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert book["nbformat"] == 4
    return "\n".join("".join(cell["source"]) for cell in book["cells"])


def test_notebook_is_valid_json_with_code_cells():
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert len(code) >= 10
    assert all("source" in cell for cell in book["cells"])


def test_notebook_only_names_scripts_that_exist():
    referenced = set(re.findall(r"build/[a-z_]+\.(?:py|sh)", _source()))
    assert referenced, "notebook no longer runs any build script"
    missing = [path for path in referenced if not (ROOT / path).exists()]
    assert missing == []


def test_notebook_runs_scripts_through_the_active_interpreter():
    source = _source()
    assert "subprocess.run([sys.executable" in source
    assert "!python " not in source and "!python3 " not in source

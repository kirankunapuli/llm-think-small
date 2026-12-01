"""The notebooks are the thing people run, so their paths and platform glue have to exist."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
IDS = [path.stem for path in NOTEBOOKS]


def _book(path: Path) -> dict:
    book = json.loads(path.read_text(encoding="utf-8"))
    assert book["nbformat"] == 4
    return book


def _source(path: Path) -> str:
    return "\n".join("".join(cell["source"]) for cell in _book(path)["cells"])


def test_there_is_a_notebook_for_each_free_host():
    assert set(IDS) == {"colab_train", "kaggle_train"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_is_valid_json_with_code_cells(path):
    book = _book(path)
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert len(code) >= 10
    assert all("source" in cell for cell in book["cells"])


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_only_names_scripts_that_exist(path):
    referenced = set(re.findall(r"build/[a-z_]+\.(?:py|sh)", _source(path)))
    assert referenced, "notebook no longer runs any build script"
    missing = [item for item in referenced if not (ROOT / item).exists()]
    assert missing == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_runs_scripts_through_the_active_interpreter(path):
    source = _source(path)
    assert "subprocess.run([sys.executable" in source
    assert "!python " not in source and "!python3 " not in source


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_can_read_secrets_on_either_host(path):
    """A private repo means the clone needs a token, and the two hosts store it differently."""
    source = _source(path)
    assert "userdata.get" in source, "no Colab secret path"
    assert "kaggle_secrets" in source, "no Kaggle secret path"
    assert "GH_TOKEN" in source and "HF_TOKEN" in source


def test_the_kaggle_copy_pins_training_to_one_gpu():
    """Two T4s invite DataParallel across Unsloth's patched kernels."""
    source = _source(ROOT / "notebooks" / "kaggle_train.ipynb")
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in source
    assert source.index("CUDA_VISIBLE_DEVICES") < source.index("import pathlib, shutil, torch")


def test_the_kaggle_disk_check_unpacks_disk_usage_correctly(tmp_path):
    """shutil.disk_usage returns a named tuple of three; `free, total =` raises ValueError."""
    source = _source(ROOT / "notebooks" / "kaggle_train.ipynb")
    start = source.index("workdir = ")
    block = source[start : source.index("print(f\"{workdir} free", start)]
    block = block + 'print(f"{workdir} free {usage.free / 1e9:.1f} GB of {usage.total / 1e9:.1f} GB")'

    import pathlib as pathlib_module
    import shutil

    scope: dict = {"shutil": shutil, "pathlib": pathlib_module}
    exec(block.replace("/kaggle/working", str(tmp_path)), scope)
    assert scope["usage"].total > 0

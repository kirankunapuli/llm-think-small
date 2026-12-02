"""The GGUF step is the one that fills a free GPU session's disk, so it checks first."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "build" / "to_gguf.sh"


@pytest.mark.skipif(os.name != "posix", reason="the script is bash")
def test_a_conversion_that_cannot_fit_is_refused_before_it_writes(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_text("{}")
    # Sparse: the file claims a petabyte and occupies nothing.
    with open(merged / "model.safetensors", "wb") as handle:
        handle.truncate(10**15)

    result = subprocess.run(
        ["bash", str(SCRIPT), str(merged), str(tmp_path / "out")],
        capture_output=True,
        text=True,
        env={**os.environ, "OUTTYPE": "f32"},
    )

    assert result.returncode == 1
    assert "not enough space" in result.stderr
    assert str(tmp_path) in result.stderr
    assert list((tmp_path / "out").glob("*.gguf")) == []

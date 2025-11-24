from pathlib import Path

from src.loaders import get_impression, get_pathologies_str


def test_get_impression(tmp_path: Path):
    impression_input = "This\n is a test \n impression."
    impression_clean = "This is a test impression."
    impression_file = tmp_path / "impression.txt"
    impression_file.write_text(impression_input)
    result = get_impression(impression_file)

    assert result == impression_clean

import os

from config.settings import load_env_file


def test_env_file_fills_missing_variables_only(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nSAMPLE_NEW=from-file\nSAMPLE_SET=from-file\nSAMPLE_QUOTED="a b"\n\nBROKEN\n'
    )
    monkeypatch.delenv("SAMPLE_NEW", raising=False)
    monkeypatch.delenv("SAMPLE_QUOTED", raising=False)
    monkeypatch.setenv("SAMPLE_SET", "from-environment")

    load_env_file(env_file)

    assert os.environ["SAMPLE_NEW"] == "from-file"
    assert os.environ["SAMPLE_SET"] == "from-environment"
    assert os.environ["SAMPLE_QUOTED"] == "a b"
    monkeypatch.delenv("SAMPLE_NEW")
    monkeypatch.delenv("SAMPLE_QUOTED")


def test_missing_env_file_is_ignored(tmp_path):
    load_env_file(tmp_path / "missing.env")

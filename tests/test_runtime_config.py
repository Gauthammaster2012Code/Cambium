from pathlib import Path

from config.runtime import resolve_config_paths


def test_resolve_config_paths_anchors_relative_paths_to_project_root(tmp_path):
    config = {"paths": {"data": "data/merged", "absolute": str(tmp_path / "x")}}

    resolved = resolve_config_paths(config, tmp_path)

    assert resolved["paths"]["data"] == str(tmp_path / "data" / "merged")
    assert resolved["paths"]["absolute"] == str(tmp_path / "x")
    assert config["paths"]["data"] == "data/merged"


def test_resolve_config_paths_handles_missing_paths_section(tmp_path):
    resolved = resolve_config_paths({}, tmp_path)

    assert resolved["paths"] == {}

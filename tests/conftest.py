"""
tests/conftest.py
~~~~~~~~~~~~~~~~~
Shared pytest fixtures for the AI Plant Disease Detector test suite.

Ensures the project root is on sys.path so `from edm...`, `from model...`,
`from data...`, `from app...` imports work regardless of the directory
pytest is invoked from.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def class_map(project_root) -> dict:
    with open(project_root / "data" / "class_map.json") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


@pytest.fixture(scope="session")
def treatment_lookup(project_root) -> dict:
    with open(project_root / "data" / "treatment_lookup.json") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


@pytest.fixture(scope="session")
def disease_vocab(project_root) -> dict:
    with open(project_root / "data" / "disease_vocab.json") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


@pytest.fixture(scope="session")
def confusion_pairs(project_root) -> dict:
    with open(project_root / "data" / "confusion_pairs.json") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


@pytest.fixture()
def tiny_model():
    """
    A randomly-initialised PlantDiseaseModel with a small class count,
    for fast import/shape/gradient tests that don't need trained weights.
    """
    from model.architecture import build_model
    return build_model(num_classes=5, dropout=0.2, pretrained=False)

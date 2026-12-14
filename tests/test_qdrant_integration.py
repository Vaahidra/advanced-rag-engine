"""Parity of the bundled-corpus evaluation between the in-memory store and Qdrant.

The local-mode test needs the ``qdrant`` extra and no server. The real-server test
only runs when ``QDRANT_URL`` is set (the CI ``qdrant-integration`` job does).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from .conftest import EXAMPLES

pytest.importorskip("qdrant_client")


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "qdrant_integration", EXAMPLES / "qdrant_integration.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


integration = _load_example()


def test_in_process_qdrant_matches_memory_store() -> None:
    parity = integration.run_parity(None)
    assert set(parity) == {"dense", "hybrid"}
    assert integration.mismatches(parity) == []
    assert parity["hybrid"][1].recall > 0.5  # the corpus is actually being retrieved


def test_mismatches_reports_a_diverging_metric() -> None:
    parity = integration.run_parity(None)
    memory, remote = parity["dense"]
    broken = type(remote)(k=remote.k, results=remote.results[:-1])
    assert integration.mismatches({"dense": (memory, broken)}) != []


def test_main_exit_code_in_process(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QDRANT_URL", raising=False)  # CI sets it for the real-server job
    assert integration.main([]) == 0
    assert "OK: Qdrant (in-process)" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("QDRANT_URL"), reason="QDRANT_URL not set")
def test_real_server_matches_memory_store(capsys: pytest.CaptureFixture[str]) -> None:
    url = os.environ["QDRANT_URL"]
    assert integration.main(["--url", url, "--collection", "pytest-integration"]) == 0
    assert f"OK: Qdrant ({url})" in capsys.readouterr().out


def test_compose_file_pins_image_and_binds_localhost() -> None:
    text = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
    assert "image: qdrant/qdrant:v" in text and ":latest" not in text
    assert '"127.0.0.1:6333:6333"' in text

"""Static safety checks on ESP32 firmware and documentation."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FW_DIR = REPO_ROOT / "firmware" / "platformio" / "rotary_pendulum_serial" / "src"


def test_arduino_duplicate_removed() -> None:
    assert not (REPO_ROOT / "firmware" / "arduino").exists()


def test_no_hardcoded_wifi_credentials() -> None:
    forbidden = ["FASTWEB", "CasaCamilla", "ees-lab", "PP2NEEGH67", "cipiacelafft", "GranseolaCheSiole", "setupWiFi"]
    files = [
        FW_DIR / "main.cpp",
        FW_DIR / "protocol.cpp",
        FW_DIR / "utils.cpp",
        FW_DIR / "utils.h",
        REPO_ROOT / "docs" / "source" / "firmware" / "explanation.rst",
    ]
    for path in files:
        content = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"Forbidden token {token!r} found in {path}"


def test_isr_safety_and_timer_half_period() -> None:
    main_cpp = (FW_DIR / "main.cpp").read_text(encoding="utf-8")
    assert "volatile bool dir" in main_cpp
    assert "500000.0" in main_cpp

    # Extract onTimer() body and verify no non-ISR portENTER_CRITICAL( call appears inside it.
    match = re.search(r"void\s+IRAM_ATTR\s+onTimer\s*\(\s*\)\s*\{(.*?)\n\}", main_cpp, re.DOTALL)
    assert match is not None, "Could not locate onTimer() ISR"
    isr_body = match.group(1)
    assert "portENTER_CRITICAL_ISR(" in isr_body
    assert re.search(r"portENTER_CRITICAL\s*\(", isr_body) is None
    assert "zeroPosition(" not in isr_body
    assert "moveToHome(" not in isr_body

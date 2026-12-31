r"""Tests that reach for a platform or a family this box does not run are skipped here instead of failing.

The suite's own rule (tests/terminal/conftest.py) is that a test does not depend on the box's card: every test
starts on a computer with no card the engine knows and a test about drafting names the card it means.  A few
tests still reach for a platform (macOS, a Windows console) or for a family this fork's owner does not run
(Hy4, and the AMD side of the box), and on a box without them they fail instead of skipping.  This file is the
fork's list of those tests; conftest.py skips them, so a machine that runs the family sets the opt-in and the
tests run unchanged.

Platform files (macOS, Windows) are keyed on what the box IS — a machine with that platform runs them.  Hy4 and
AMD are usage decisions, not hardware ones: this box has an AMD card (a Radeon Raphael iGPU under ROCm), but the
owner does not run Strata on it, so those tests are opt-in (STRATA_TEST_HY4=1, STRATA_TEST_AMD=1).
Nothing here is keyed on the NVIDIA card the box does run.
"""
import os
import sys
from functools import lru_cache


@lru_cache(maxsize=None)
def on_macos() -> bool:
    return sys.platform == "darwin"


@lru_cache(maxsize=None)
def on_windows() -> bool:
    return sys.platform == "win32"


@lru_cache(maxsize=None)
def hy4_tests_enabled() -> bool:
    """STRATA_TEST_HY4=1 (or true/yes/on) runs the Hy4 tests; without it they are skipped on every box."""
    return os.environ.get("STRATA_TEST_HY4", "").strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=None)
def amd_tests_enabled() -> bool:
    """STRATA_TEST_AMD=1 (or true/yes/on) runs the AMD-side tests; this box has an AMD iGPU the owner does not
    run Strata on, so without it they are skipped."""
    return os.environ.get("STRATA_TEST_AMD", "").strip().lower() in ("1", "true", "yes", "on")


# Whole files that only make sense on one platform: file name -> the capability it needs.
_ONLY_ON = {
    "test_mac_pre26_metal_env.py": on_macos,       # the Metal environment of a macOS 15 box
    "test_setup_mac.py": on_macos,                 # the Mac install
    "test_setup_qwen4_mac.py": on_macos,           # the Mac Qwen4 setup
    "test_install_path_step.py": on_windows,       # the PATH through the registry
    "test_hardware_stall_7183.py": on_windows,     # powershell and the display adapters
    "test_setup_gbk_adapters.py": on_windows,      # the GBK code page of a Windows console
}

# Whole files for a family this box does not run (opt-in: STRATA_TEST_HY4 / STRATA_TEST_AMD).  Every *hy4* file
# is covered by the name check in skip_reason; this list is the AMD side that is not named "hy4".
_FAMILY_NOT_RUN = {
    "test_hip_start_follows_config_card.py": "AMD",   # the HIP start follows the config's card
}

# Individual tests inside a mixed file that belong to one platform: file name -> needles in the test name.
_ONLY_TEST_NAMES = {
    "test_no_memory_plan_text.py": ("mac",),       # test_the_mac_install_says_none and its kind
}


def skip_reason(module_name: str, test_name: str = "") -> str | None:
    """Why `test_name` of `module_name` is skipped on this box, or None when the test belongs here.

    `module_name` is the file's base name (test_foo.py); `test_name` the test's own name."""
    if "hy4" in module_name.lower() and not hy4_tests_enabled():
        return "Hy4 is not run on this fork: STRATA_TEST_HY4=1 runs these tests"
    family = _FAMILY_NOT_RUN.get(module_name)
    if family == "AMD" and not amd_tests_enabled():
        return "this box's AMD card is not run by Strata: STRATA_TEST_AMD=1 runs these tests"
    cap = _ONLY_ON.get(module_name)
    if cap is not None and not cap():
        return f"{module_name} needs {cap.__name__.removeprefix('on_')} and this box is {sys.platform}"
    for fname, needles in _ONLY_TEST_NAMES.items():
        if module_name == fname and any(needle in test_name for needle in needles):
            return f"{fname}::{test_name} belongs to a platform this box is not ({sys.platform})"
    return None


def ctest_excludes() -> list[str]:
    """The CTest tests to leave out on this box (tools/check passes them to ctest -E): the AMD community tables
    are an AMD concern, and this box does not run Strata on its AMD card."""
    if amd_tests_enabled():
        return []
    return ["amd_community"]
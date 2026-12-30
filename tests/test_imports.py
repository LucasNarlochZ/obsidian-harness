import subprocess
import sys


def test_agent_and_provider_modules_import():
    result = subprocess.run(
        [sys.executable, "-c", "import obsidian_harness.agent, obsidian_harness.provider"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

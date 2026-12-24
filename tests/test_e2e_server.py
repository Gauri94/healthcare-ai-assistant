"""scripts/e2e_server.py (M13 step 5) must never be able to spend the real key.

SECURITY: on a laptop, .env holds a REAL key. The e2e server sets a fake key and a
closed provider URL in the environment before the app reads its settings, and an
environment variable beats .env. This test proves that, in a SEPARATE process: importing
the script here would change os.environ for every test that runs after this one.
It compares the key and never prints it, so a failure can't leak it into the output.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECK = """
import scripts.e2e_server
from app.config import get_settings
s = get_settings()
key = s.openrouter_api_key.get_secret_value() if s.openrouter_api_key else None
problems = []
if key != "e2e-fake-key-not-real":
    problems.append("the API key is not the fake one")
if not s.openrouter_base_url.startswith("http://127.0.0.1:9/"):
    problems.append("the provider URL is not the closed local port")
if s.agent_engine != "langgraph":
    problems.append("the engine can't confirm orders")
print("; ".join(problems) or "ok")
"""


def test_the_e2e_server_uses_a_fake_key_and_a_closed_url_even_with_a_real_env_file():
    # Without the provider variables: conftest.py puts a fake key in os.environ for every
    # test, and the child would inherit it, hiding a missing guard. Only .env (a real key
    # on a laptop, nothing in CI) and the script itself may set them.
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENROUTER_")}
    result = subprocess.run([sys.executable, "-c", CHECK], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "ok"

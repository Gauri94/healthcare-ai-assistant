#!/usr/bin/env bash
# Starts the image and checks that it really works. CI runs this after building it.
#
#   docker build -t healthcare-ai-assistant . && scripts/smoke_test.sh healthcare-ai-assistant
#
# CONCEPT (SMOKE TEST): the unit tests run on the source code. They can't see a file that
# was never copied into the image, or a missing system library. So start the real image and
# ask it a few questions.
#
# The container gets NO network and NO key. That proves it downloads nothing at startup and
# calls nobody. The questions are asked from inside the container, since there's no port.
set -euo pipefail

IMAGE="${1:?usage: scripts/smoke_test.sh IMAGE}"
NAME="smoke-$$"

# Always remove the container, also when a check fails. Show its log first if one did.
finish() {
  status=$?
  if [ "$status" -ne 0 ]; then docker logs "$NAME" 2>&1 | tail -30 || true; fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  exit "$status"
}
trap finish EXIT

# --read-only: the app may write only to /tmp, so it can't be changed while it runs.
docker run -d --name "$NAME" --network none --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges "$IMAGE" >/dev/null

echo "waiting for the models to load..."
for _ in $(seq 60); do
  if docker exec "$NAME" python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; then
    break
  fi
  # A container that stopped will never be ready, so don't wait the full minute.
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || { echo "FAIL the container stopped"; exit 1; }
  sleep 1
done

docker exec -i "$NAME" python - <<'PY'
import json
import os
import re
import shutil
import urllib.error
import urllib.request


def ask(path, token=None, body=None):
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(f"http://127.0.0.1:8000{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def fetch(path):
    """For the web page (M13 step 6): the status, the headers and the text, not JSON."""
    with urllib.request.urlopen(f"http://127.0.0.1:8000{path}", timeout=20) as response:
        return response.status, response.headers, response.read().decode()


asha, ben = "token-asha", "token-ben"
page_status, page_headers, page = fetch("/")
script = re.search(r'src="(/assets/[^"]+\.js)"', page)
script_status, script_headers, _ = fetch(script[1]) if script else (None, {}, "")
emergency = ask("/chat", asha, {"message": "I have crushing chest pain"})
policy = ask("/chat", asha, {"message": "Is LASIK covered?"})
checks = {
    "health answers": ask("/health") == (200, {"status": "ok"}),
    "no login, no data": ask("/me/claims/C-1001")[0] == 401,
    "a member sees their own claim": ask("/me/claims/C-1001", asha)[0] == 200,
    "another member doesn't": ask("/me/claims/C-1001", ben)[0] == 404,
    "an emergency gets 911": emergency[0] == 200 and "911" in json.dumps(emergency[1]),
    "chat answers without a key": policy[0] == 200,
    "not running as root": os.getuid() != 0,
    "no key file in the image": not os.path.exists("/srv/.env"),
    "no eval data in the image": not os.path.exists("/srv/data/golden_set.jsonl"),
    # M13 step 6: the page is in the image and served with its policy, by the app itself.
    "the page is served at /": page_status == 200 and '<div id="root">' in page,
    "the page has its security policy": "script-src 'self'" in (page_headers["Content-Security-Policy"] or ""),
    "the page's script is served": script_status == 200
                                   and script_headers["Content-Type"].startswith("text/javascript"),
    # Node.js built the page in an earlier stage and stayed there.
    "no Node.js in the image": shutil.which("node") is None and not os.path.exists("/srv/web/node_modules"),
}
for name, passed in checks.items():
    print("PASS" if passed else "FAIL", name)
raise SystemExit(0 if all(checks.values()) else 1)
PY

# M11 step 2: what the container WROTE while answering. The questions above came from
# 127.0.0.1 and asked for claim C-1001; uvicorn's old access log would have written both.
logs="$(docker logs "$NAME" 2>&1)"
fail() { echo "FAIL $1"; exit 1; }
if grep -q "127.0.0.1:" <<<"$logs"; then fail "no client IP in the logs"; fi
echo "PASS no client IP in the logs"
if grep -q "C-1001" <<<"$logs"; then fail "no claim ID in the logs"; fi
echo "PASS no claim ID in the logs"
grep -q '"route": "/me/claims/{claim_id}"' <<<"$logs" || fail "a request line names the route"
echo "PASS a request line names the route, not the path"
# stdout only: that's where the app logs. Native code writes its own warnings straight to
# stderr, outside Python's logging (onnxruntime did, the first time this ran), so stderr
# can't be all JSON. It IS covered by the IP and claim checks above.
python3 -c 'import json, sys; [json.loads(line) for line in sys.stdin if line.strip()]' \
  <<<"$(docker logs "$NAME" 2>/dev/null)" || fail "every app log line is JSON"
echo "PASS every app log line (stdout) is JSON"

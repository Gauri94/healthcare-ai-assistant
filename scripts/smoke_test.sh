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


asha, ben = "token-asha", "token-ben"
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
}
for name, passed in checks.items():
    print("PASS" if passed else "FAIL", name)
raise SystemExit(0 if all(checks.values()) else 1)
PY

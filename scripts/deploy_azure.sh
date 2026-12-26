#!/usr/bin/env bash
# M11 step 3: run the demo on Azure Container Apps, from the image CI tested and published.
#
#   scripts/deploy_azure.sh up       create everything, with NO key (rule-based answers, $0)
#   scripts/deploy_azure.sh key      add the capped OpenRouter key (asks for it, hidden)
#   scripts/deploy_azure.sh url      print the app's address
#   scripts/deploy_azure.sh down     delete EVERYTHING (the whole resource group); asks first
#
# Run `az login` first. Each command can be run again: "up" on an app that exists updates it.
#
# CONCEPT (ONE RESOURCE GROUP): every Azure resource for the demo lives in one group, so
# "down" removes all of it in one command and nothing is left behind that keeps costing.
# The free account's 30 days end about 2026-01-25: run "down" before then.
#
# CONCEPT (DEPLOY A DIGEST, NOT A TAG): IMAGE names the exact bytes CI built, smoke-tested
# and published (the run summary shows the digest). A tag can be moved to other bytes later;
# a digest can't. To deploy a newer main, take the digest from its green CI run:
#   IMAGE=ghcr.io/gauri94/healthcare-ai-assistant@sha256:... scripts/deploy_azure.sh up
set -euo pipefail

RG="${RG:-healthcare-demo-rg}"
LOCATION="${LOCATION:-centralindia}"
ENV_NAME="${ENV_NAME:-healthcare-demo-env}"
APP="${APP:-healthcare-demo}"
# main at a654092 (PR #19), CI run 51587737529, all four jobs green.
IMAGE="${IMAGE:-ghcr.io/gauri94/healthcare-ai-assistant@sha256:e2283ef068fc356b73e271bd7a9489fe389103846346be57cc66833de823de10}"

# SECURITY (WHO MAY SET THE VISITOR'S IP): every request reaches the app from Azure's
# ingress proxy, which writes the visitor's real IP into X-Forwarded-For. uvicorn believes
# that header only from these addresses. These are the ranges reported for Container Apps'
# proxy; verified on the live app 2026-12-26 (Central India): scripts/smoke_remote.py passed
# "the host's proxy is trusted" and "a made-up IP doesn't escape the rate limit". If the
# proxy check ever fails, the range has changed. Never "*": the app refuses to start with it,
# because then a visitor can make up a new IP on every request and escape the rate limits.
PROXY_RANGES="100.100.0.0/17,100.100.128.0/19,100.100.160.0/19,100.100.192.0/19"

need_login() {
  az account show --query "{subscription:name, user:user.name}" -o table >/dev/null 2>&1 \
    || { echo "Not signed in: run 'az login' first." >&2; exit 1; }
}

app_exists() {
  az containerapp show -n "$APP" -g "$RG" --query name -o tsv >/dev/null 2>&1
}

url() {
  echo "https://$(az containerapp show -n "$APP" -g "$RG" \
    --query properties.configuration.ingress.fqdn -o tsv)"
}

up() {
  need_login
  # A new subscription must switch on the Container Apps service once (free, idempotent).
  az provider register --namespace Microsoft.App --wait

  az group create -n "$RG" -l "$LOCATION" \
    --tags purpose=interview-demo delete-by=2026-01-25 -o none

  # CONCEPT (ENVIRONMENT): the shared space apps run in. "--logs-destination none": no Log
  # Analytics workspace (nothing stored, nothing billed). Live logs still work:
  #   az containerapp logs show -n healthcare-demo -g healthcare-demo-rg --follow
  if ! az containerapp env show -n "$ENV_NAME" -g "$RG" -o none 2>/dev/null; then
    az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOCATION" \
      --logs-destination none -o none
  fi

  # Sizes: the app holds about 1.35 GB, so 2 GiB (which Azure pairs with 1 vCPU).
  # min 0 replicas: scaled to zero when nobody visits, so idle time uses none of the free
  # grant; the first visit after a pause waits while it starts and loads its models.
  # max 1: conversations, today's spend and the rate-limit buckets live in ONE process's
  # memory (see the Dockerfile), so a second copy would have its own budget.
  if app_exists; then
    az containerapp update -n "$APP" -g "$RG" --image "$IMAGE" \
      --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 1 \
      --set-env-vars "FORWARDED_ALLOW_IPS=$PROXY_RANGES" -o none
  else
    # --ingress external: reachable from the internet, HTTPS by Azure; plain http is
    # redirected to https (smoke_remote checks that too).
    az containerapp create -n "$APP" -g "$RG" --environment "$ENV_NAME" \
      --image "$IMAGE" --target-port 8000 --ingress external \
      --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 1 \
      --env-vars "FORWARDED_ALLOW_IPS=$PROXY_RANGES" -o none
  fi
  echo "Deployed. Check it from outside (\$0):"
  echo "  uv run python -m scripts.smoke_remote $(url)"
}

key() {
  need_login
  app_exists || { echo "No app yet: run '$0 up' first." >&2; exit 1; }
  # SECURITY: the key is typed here, hidden, and never written to a file or to shell
  # history. Use a key made ONLY for this demo, with its own credit limit set on
  # OpenRouter: the app's $0.50-a-day cap lives in memory and starts again at $0 after each
  # cold start, so the key's own limit is the real ceiling.
  # (While az runs, the key is in its command line, visible to `ps` on this Mac only.)
  read -rs -p "OpenRouter key for the demo (input hidden): " OPENROUTER_KEY
  echo
  [ -n "$OPENROUTER_KEY" ] || { echo "No key given, nothing changed." >&2; exit 1; }
  # CONCEPT (SECRET REFERENCE): the key is stored as an app SECRET, and the variable only
  # points at it (secretref:), so the portal and `az containerapp show` never print it.
  az containerapp secret set -n "$APP" -g "$RG" \
    --secrets "openrouter-key=$OPENROUTER_KEY" -o none
  unset OPENROUTER_KEY
  az containerapp update -n "$APP" -g "$RG" \
    --set-env-vars "OPENROUTER_API_KEY=secretref:openrouter-key" -o none
  echo "Key added (a new revision starts). One real chat, about \$0.001:"
  echo "  uv run python -m scripts.smoke_remote $(url) --chat"
}

down() {
  need_login
  echo "This deletes the resource group $RG and everything in it."
  # Without --yes, az asks for confirmation itself.
  az group delete -n "$RG"
}

case "${1:-}" in
  up) up ;;
  key) key ;;
  url) need_login; url ;;
  down) down ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac

# Packs the API and its web page into one image that runs the same on a laptop, in CI and in the cloud.
#
#   docker build -t healthcare-ai-assistant .
#   docker run --rm -p 127.0.0.1:8000:8000 --env-file .env healthcare-ai-assistant
#   then open http://127.0.0.1:8000 (the page) or http://127.0.0.1:8000/docs (the API)
#
# Without --env-file it still works: no key means the rule-based fallback answers.
#
# CONCEPT (MULTI-STAGE BUILD): the first stages have the tools for building and installing.
# The last stage copies only the results, so the image that runs has no installer in it:
# a smaller download and less for an attacker to use. Node.js builds the page and stays
# behind: the running image has no Node, no npm and no node_modules, only the built files.

# ---- Stage 1: build the web page (M13 step 6) ----
# The same Node version as on the laptop and in CI.
FROM node:26.5.0-slim AS web
WORKDIR /web
# LAYER CACHE again: the packages change rarely, the page's code often.
# npm ci: install EXACTLY package-lock.json, and stop if it doesn't match package.json.
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY web/index.html web/tsconfig.json web/vite.config.ts ./
COPY web/src src
# `npm run build` type-checks first (strict): a type error stops the image build.
RUN npm run build

# ---- Stage 2: install ----
FROM python:3.12-slim AS build

# The same uv version that wrote uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /bin/uv
# UV_COMPILE_BYTECODE: compile now, so the server starts faster later.
# UV_PYTHON_DOWNLOADS=0: use the image's own Python, never fetch another one.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /srv

# CONCEPT (LAYER CACHE): Docker reuses a step if its files didn't change. Dependencies
# change rarely and the code changes daily, so the dependencies go first. Otherwise every
# small code edit would install about 1 GB again.
COPY pyproject.toml uv.lock ./
# --locked: stop if uv.lock doesn't match pyproject.toml, instead of quietly picking new
# versions. --no-dev: pytest isn't needed to serve requests.
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# The embedding model goes INTO the image. Otherwise every new container downloads it at
# startup, and can't start at all when Hugging Face is down.
COPY app/__init__.py app/embeddings.py app/
RUN .venv/bin/python -c "from app.embeddings import embed_passages; embed_passages(['warm up'])"

# ---- Stage 3: run ----
FROM python:3.12-slim

# SECURITY: not root. If someone breaks into the app, they get a user who owns nothing.
RUN useradd --uid 10001 --create-home app
WORKDIR /srv

COPY --from=build /srv/.venv .venv
COPY --from=build /root/.cache/fastembed /home/app/.cache/fastembed
# Only what the app reads. Root owns these files, so the app can't change its own code.
# The eval sets in data/ stay out: they aren't needed to answer a member.
COPY app app
COPY models models
COPY data/payer data/payer
COPY data/policies data/policies
# The built page only: index.html and the hashed files in assets/ (app/main.py serves them).
COPY --from=web /web/dist web/dist

# PYTHONUNBUFFERED: log lines appear at once, so the last ones aren't lost in a crash.
# HF_HUB_OFFLINE: the model is already here; never contact Hugging Face while running.
ENV PATH="/srv/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

USER app
EXPOSE 8000

# start-period: loading the models takes some seconds, and that isn't a failure.
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# PYTHON: the list form runs uvicorn directly, with no shell in between. So it receives the
# stop signal, finishes the open requests and then exits.
# ONE worker on purpose: conversations and today's spend live in this process's memory. A
# second worker would have its own budget and wouldn't know the conversation. More than one
# needs a shared store first, such as Redis.
#
# M11 step 2, BEHIND A HOST'S PROXY: set FORWARDED_ALLOW_IPS to the proxy's address range
# when deploying (docker run -e FORWARDED_ALLOW_IPS=10.0.0.0/8 ...). Then uvicorn takes the
# visitor's IP from X-Forwarded-For, and each visitor gets their own rate-limit bucket.
# Unset, only 127.0.0.1 is trusted, and every visitor shares the proxy's one bucket.
# "*" is refused at startup: it lets visitors make up their own IP (app/main.py).
# No --no-access-log flag needed: app/audit.py switches uvicorn's access log off in code.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

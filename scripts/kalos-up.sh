#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
command -v docker >/dev/null || { echo 'Docker is required.' >&2; exit 1; }
compose_version=$(docker compose version --short 2>/dev/null) || { echo 'Docker Compose 2.27.2 or newer is required.' >&2; exit 1; }
if [[ ! $compose_version =~ ^v?([0-9]+)\.([0-9]+)\.([0-9]+)([-+].*)?$ ]] ||
    (( BASH_REMATCH[1] < 2 || (BASH_REMATCH[1] == 2 && (BASH_REMATCH[2] < 27 || (BASH_REMATCH[2] == 27 && BASH_REMATCH[3] < 2))) )); then
    echo "Docker Compose 2.27.2 or newer is required (found $compose_version); update Docker Desktop or the Compose plugin." >&2
    exit 1
fi
docker info >/dev/null
engine_only=false
if [[ ${1:-} == --engine-only ]]; then engine_only=true; shift; fi
compose=(docker compose --env-file "$ROOT/deploy/.env" -f "$ROOT/deploy/compose.yaml")
if [[ $# -gt 0 && ${1:-} != up ]]; then exec "${compose[@]}" "$@"; fi
if [[ ${1:-} == up ]]; then shift; fi
export KALOS_WEB_DIR=${KALOS_WEB_DIR:-"$(dirname "$ROOT")/kalos-web"}
if ! "$engine_only" && [[ ! -d "$KALOS_WEB_DIR" ]]; then
    git clone https://github.com/itsbrendandang/kalos-web "$KALOS_WEB_DIR"
    git -C "$KALOS_WEB_DIR" checkout --detach "${KALOS_WEB_REF:-f0a02a0fd751958b8fbfc19d799c7cc874032480}"
fi
if [[ -d "$KALOS_WEB_DIR" ]]; then
    KALOS_WEB_DIR=$(CDPATH='' cd -- "$KALOS_WEB_DIR" && pwd)
elif [[ "$KALOS_WEB_DIR" != /* ]]; then
    KALOS_WEB_DIR="$ROOT/$KALOS_WEB_DIR"
fi
export KALOS_WEB_DIR
bootstrap_image=node:22-alpine@sha256:0a7108bf6c7bf5de370ffb1a3ed6be93d405b43ff159f681a8d18c0e2bc2e402
docker run --rm -v "$ROOT/deploy:/deploy" "$bootstrap_image" sh -c '
    if [ ! -e /deploy/.env ]; then (umask 077; touch /deploy/.env); fi
    chown "$1:$2" /deploy/.env && chmod 600 /deploy/.env
    mkdir -p /deploy/backups && chown 10001:10001 /deploy/backups && chmod 700 /deploy/backups
' sh "$(id -u)" "$(id -g)"
"${compose[@]}" config --environment | docker run --rm -i -v "$ROOT/deploy:/deploy" \
    -v "$ROOT/scripts/kalos-bootstrap.cjs:/bootstrap.cjs:ro" "$bootstrap_image" node /bootstrap.cjs
if "$engine_only"; then set -- "$@" engine backup; fi
"${compose[@]}" up --build -d --wait --wait-timeout 180 "$@"
if "$engine_only"; then
    echo 'Engine healthy (Compose network only).'
else
    "${compose[@]}" config --format json | docker run --rm -i "$bootstrap_image" node -e '
let input=""; process.stdin.on("data", chunk => input+=chunk).on("end", () => {
    const env=JSON.parse(input).services.web.environment;
    const unavailable=value => !value?.trim() || value.trim() === "google-sign-in-not-configured";
    if (unavailable(env.GOOGLE_CLIENT_ID) || unavailable(env.GOOGLE_CLIENT_SECRET)) {
        console.log("Notice: Google-only sign-in is unavailable until real Google OAuth keys are added; the engine API works with the generated static token.");
    }
});'
    printf 'Open '
    "${compose[@]}" exec -T web node -p 'process.env.BETTER_AUTH_URL'
fi

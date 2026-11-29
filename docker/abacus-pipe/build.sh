#!/bin/bash
# Build (and optionally push) the abacus-pipe image.  Usage: docker/abacus-pipe/build.sh <tag> [--push]
set -euo pipefail
TAG="${1:?usage: build.sh <tag> [--push]}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IMAGE="${ABACUS_IMAGE_REPO:-gabrielliman/abacus-pipe}:$TAG"
CTX="$(mktemp -d)"
trap 'rm -rf "$CTX"' EXIT
cp "$HERE/Dockerfile" "$REPO/pyproject.toml" "$CTX/"
docker build -t "$IMAGE" "$CTX"
if [ "${2:-}" = "--push" ]; then docker push "$IMAGE"; fi
echo "built $IMAGE"

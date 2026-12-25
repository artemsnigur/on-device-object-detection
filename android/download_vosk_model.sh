#!/usr/bin/env bash
# Downloads the offline English speech model (Vosk, Apache 2.0) into the app's assets.
set -euo pipefail
NAME=vosk-model-small-en-us-0.15
TARGET="$(cd "$(dirname "$0")" && pwd)/app/src/main/assets/vosk-model-en-us"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
curl -fL -o "$WORK/model.zip" "https://alphacephei.com/vosk/models/$NAME.zip"
unzip -q "$WORK/model.zip" -d "$WORK"
rm -rf "$TARGET"
mkdir -p "$TARGET"
cp -R "$WORK/$NAME/." "$TARGET/"
echo "Installed $NAME into $TARGET"

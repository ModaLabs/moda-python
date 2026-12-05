#!/bin/bash
# Copies the experiments contract test vectors from ModaLabs/ModaObservability
# into packages/moda/tests/moda_experiments/vectors. Needs the GitHub CLI,
# signed in with access to that repository.
#
#   scripts/refresh-experiment-vectors.sh [git-ref]     (default: main)
set -euo pipefail

REPO="ModaLabs/ModaObservability"
SOURCE_PATH="docs/specs/experiments/vectors"
REF="${1:-main}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/packages/moda/tests/moda_experiments/vectors"

COMMIT="$(gh api "repos/$REPO/commits/$REF" --jq .sha)"
for file in hash.json bucketing.json decisions.json spellings.json rules.example.json; do
  gh api "repos/$REPO/contents/$SOURCE_PATH/$file?ref=$COMMIT" \
    -H "Accept: application/vnd.github.raw" > "$DEST/$file.tmp"
  mv "$DEST/$file.tmp" "$DEST/$file"
  echo "updated $file"
done

cat > "$DEST/SOURCE" <<SOURCE
repository: $REPO
path: $SOURCE_PATH
ref: $REF
commit: $COMMIT
SOURCE
echo "vectors now at $REPO@$COMMIT"

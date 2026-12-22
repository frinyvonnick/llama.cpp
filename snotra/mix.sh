#!/usr/bin/env bash
# Rejoue le mix d'Unsloth : l'étiquette amont BASE, puis chaque PR épinglée de pr-set.json,
# dans l'ordre, une fusion --no-ff par épingle (comme le nightly d'Unsloth).
# Usage, depuis la racine du dépôt, sur un arbre propre :
#   snotra/mix.sh <étiquette amont> <étiquette Unsloth qui porte pr-set.json> <branche à créer>
#   ex. snotra/mix.sh b12966 b12966-mix-e49c75f mix/b12966-mix-e49c75f
# L'outil de résolution des conflits (additive_merge.py) est pris dans l'étiquette Unsloth.
set -uo pipefail
BASE="$1"; PRSET_TAG="$2"; BRANCH="$3"
ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT"
TOOLS="$(mktemp -d)"; trap 'rm -rf "$TOOLS"' EXIT
git fetch -q --no-tags upstream "refs/tags/${BASE}:refs/tags/${BASE}" || true
git fetch -q --no-tags unsloth "refs/tags/${PRSET_TAG}:refs/tags/${PRSET_TAG}" || true
git show "${PRSET_TAG}:scripts/unsloth/additive_merge.py" > "$TOOLS/additive_merge.py"
git switch -q -c "$BRANCH" "refs/tags/${BASE}" || exit 1
G="git -c user.name=mix -c user.email=mix@local -c merge.conflictStyle=diff3"
n=0; fail=0
while read -r SRC NUM SHA; do
  git fetch -q --no-tags "https://github.com/${SRC}.git" "$SHA" 2>/dev/null \
    || git fetch -q --no-tags unsloth "refs/pins/${SHA}" 2>/dev/null \
    || { echo "FETCH FAIL ${SRC}#${NUM} $SHA"; fail=1; break; }
  if $G merge -q --no-ff --no-edit -m "Merge ${SRC}#${NUM} @ ${SHA}" "$SHA" >/dev/null 2>&1; then
    n=$((n+1)); echo "ok ${SRC}#${NUM}"
  elif python3 "$TOOLS/additive_merge.py" && [ -z "$(git diff --name-only --diff-filter=U)" ]; then
    $G commit -q --no-edit; n=$((n+1)); echo "ok(additive) ${SRC}#${NUM}"
  else
    echo "CONFLICT ${SRC}#${NUM} ${SHA}"; git diff --name-only --diff-filter=U; git merge --abort; fail=1; break
  fi
done < <(git show "${PRSET_TAG}:scripts/unsloth/pr-set.json" \
  | jq -r '.prs[] | if type=="string" then . else .url end' \
  | sed -E 's#https://github.com/([^/]+/llama.cpp)/pull/([0-9]+)/commits/([0-9a-f]{40}).*#\1 \2 \3#')
echo "merged=$n fail=$fail"
[ "$fail" = 0 ]

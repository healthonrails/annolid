#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/release.sh <patch|minor|major|X.Y.Z> [--push] [--skip-checks]

Examples:
  scripts/release.sh patch
  scripts/release.sh 1.5.3 --push

What it does:
  1) Verifies clean git worktree from repository root
  2) Runs pre-bump code/test checks (ruff + pytest) unless --skip-checks
  3) Bumps version in pyproject.toml and annolid/version.py (and updates uv.lock)
  4) Runs post-bump packaging checks (environment, build, artifacts, twine) unless --skip-checks
  5) Commits: "chore(release): vX.Y.Z"
  6) Creates annotated tag: vX.Y.Z
  7) Optionally pushes branch + tag with --push
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

TARGET="$1"
shift

PUSH=0
SKIP_CHECKS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --push)
      PUSH=1
      ;;
    --skip-checks)
      SKIP_CHECKS=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Git worktree is not clean (modified, staged, or untracked files present). Commit/stash/clean changes first." >&2
  exit 1
fi

CURRENT="$(sed -nE 's/^version = "([0-9]+\.[0-9]+\.[0-9]+)"/\1/p' pyproject.toml | head -n1)"
if [[ -z "$CURRENT" ]]; then
  echo "Could not read current version from pyproject.toml" >&2
  exit 1
fi

IFS='.' read -r MAJOR MINOR PATCH <<< "$CURRENT"

if [[ "$TARGET" == "patch" ]]; then
  NEXT="${MAJOR}.${MINOR}.$((PATCH + 1))"
elif [[ "$TARGET" == "minor" ]]; then
  NEXT="${MAJOR}.$((MINOR + 1)).0"
elif [[ "$TARGET" == "major" ]]; then
  NEXT="$((MAJOR + 1)).0.0"
elif [[ "$TARGET" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  NEXT="$TARGET"
else
  echo "Invalid version target: $TARGET" >&2
  usage
  exit 1
fi

if [[ "$NEXT" == "$CURRENT" ]]; then
  echo "Target version ${NEXT} matches current version ${CURRENT}; nothing to release." >&2
  exit 1
fi

if git rev-parse -q --verify "refs/tags/v${NEXT}" >/dev/null; then
  echo "Tag v${NEXT} already exists." >&2
  exit 1
fi

if [[ -d ".venv/bin" ]]; then
  export PATH="$(pwd)/.venv/bin:${PATH}"
fi

if [[ "$SKIP_CHECKS" -eq 0 ]]; then
  echo "Running pre-release lint and test checks before bumping version..."
  ruff check --config pyproject.toml annolid tests scripts
  ruff format --check --config pyproject.toml annolid tests scripts
  QT_QPA_PLATFORM=offscreen ANNOLID_DISABLE_BOT_AUTOSTART=1 python -m pytest --ignore=tests/test_sam3_prompt_transaction_contract.py
  QT_QPA_PLATFORM=offscreen ANNOLID_DISABLE_BOT_AUTOSTART=1 python -m pytest tests/test_sam3_prompt_transaction_contract.py
fi

echo "Bumping version: ${CURRENT} -> ${NEXT}"

sed -i.bak -E "s/^version = \"[0-9]+\.[0-9]+\.[0-9]+\"/version = \"${NEXT}\"/" pyproject.toml
sed -i.bak -E "s/^__version__ = \"[0-9]+\.[0-9]+\.[0-9]+\"/__version__ = \"${NEXT}\"/" annolid/version.py
rm -f pyproject.toml.bak annolid/version.py.bak

STAGE_FILES=(pyproject.toml annolid/version.py)
if [[ -f "uv.lock" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required to keep uv.lock synchronized with pyproject.toml." >&2
    exit 1
  fi
  echo "Updating uv.lock..."
  uv lock
  STAGE_FILES+=(uv.lock)
fi

if [[ "$SKIP_CHECKS" -eq 0 ]]; then
  echo "Running post-bump packaging checks..."
  rm -rf dist
  python scripts/check_environment.py --mode repo
  python -m build
  python scripts/check_distribution_artifacts.py dist/*.whl dist/*.tar.gz
  python -m twine check dist/*.whl dist/*.tar.gz
fi

git add "${STAGE_FILES[@]}"
git commit -m "chore(release): v${NEXT}"
git tag -a "v${NEXT}" -m "Release v${NEXT}"

if [[ "$PUSH" -eq 1 ]]; then
  BRANCH="$(git branch --show-current)"
  git push origin "${BRANCH}"
  git push origin "v${NEXT}"
  echo "Pushed ${BRANCH} and tag v${NEXT}"
else
  echo "Created commit + tag locally."
  echo "Push when ready:"
  echo "  git push origin $(git branch --show-current)"
  echo "  git push origin v${NEXT}"
fi

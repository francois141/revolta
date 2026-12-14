#!/bin/sh
set -eu

install_lean() (
    project=$1
    export PATH="${ELAN_HOME:-$HOME/.elan}/bin:$HOME/.local/bin:$PATH"
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT

    if ! command -v lake >/dev/null; then
        echo "Installing Lean's toolchain manager (elan)..."
        curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 \
            https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o "$installer"
        sh "$installer" -y
    fi

    echo "Preparing Mathlib in $project (several GB on first use)..."
    if [ ! -d "$project" ]; then
        parent=$(dirname "$project")
        name=$(basename "$project")
        mkdir -p "$parent"
        (cd "$parent" && lake +leanprover-community/mathlib4:lean-toolchain new "$name" math)
    fi
    (cd "$project" && lake exe cache get)

    if command -v claude >/dev/null ||
        [ -x "${REVOLTA_CLAUDE:-}" ] || [ -x "${CLAUDE_CODE_EXECPATH:-}" ]; then
        return 0
    fi

    echo "Installing Claude Code..."
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 \
        https://claude.ai/install.sh -o "$installer"
    bash "$installer"
)

cd "$(dirname "$0")/.."

if [ "$#" -ne 0 ]; then
    echo "Usage: $0" >&2
    exit 2
fi

lean_project=${REVOLTA_LEAN_PROJECT:-"$HOME/mathlib-project"}
if [ -e "$lean_project" ] &&
    [ ! -f "$lean_project/lakefile.toml" ] && [ ! -f "$lean_project/lakefile.lean" ]; then
    echo "$lean_project already exists and has no Lake project. Set REVOLTA_LEAN_PROJECT to another path." >&2
    exit 1
fi

./scripts/python-env.sh
./scripts/generate-bindings.sh
cargo build --release -p revolta_cli
install_lean "$lean_project"

cat <<'EOF'
Revolta is ready. Run 'just quickstart' to try the examples.

For Lean proofs, run these commands in your shell, then sign in once and exit Claude Code.
  export PATH="${ELAN_HOME:-$HOME/.elan}/bin:$HOME/.local/bin:$PATH"
  export REVOLTA_LEAN_PROJECT="${REVOLTA_LEAN_PROJECT:-$HOME/mathlib-project}"
  claude
EOF

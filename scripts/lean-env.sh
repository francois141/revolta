export PATH="${ELAN_HOME:-$HOME/.elan}/bin:$HOME/.local/bin:$PATH"

if [ -z "${REVOLTA_LEAN_PROJECT:-}" ] && [ -s target/lean-project ]; then
    REVOLTA_LEAN_PROJECT=$(cat target/lean-project)
fi
export REVOLTA_LEAN_PROJECT="${REVOLTA_LEAN_PROJECT:-$HOME/mathlib-project}"

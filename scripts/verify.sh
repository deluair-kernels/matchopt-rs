#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yaml' -o -name '*.yml' \) -print | grep .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)((target|__pycache__)/|\.(prompt\.txt|runner\.sh|status|events\.jsonl|last\.md|run\.log)$|[^/]*\.(DONE|log|dta|pyc)$)'; then
  echo "Tracked runner or build artifacts" >&2
  exit 1
fi
if [[ -z "${PYTHON:-}" ]]; then
  PYTHON=/tmp/sota-venv/bin/python
  [[ -x "$PYTHON" ]] || PYTHON=python3
fi
if ! command -v cmake >/dev/null; then
  export PATH="$("$PYTHON" -m site --user-base)/bin:$PATH"
fi
cmake --version
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
  arm64|aarch64) arch=-mcpu=native ;;
  *) arch=-march=native ;;
esac
cargo fmt --all --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
export CFLAGS="-O3 $arch -std=c11 -Wall -Wextra -Werror -pthread"
clang -O3 "$arch" -std=c11 -Wall -Wextra -Werror -pthread benchmarks/reference.c -lm -o target/reference
"$PYTHON" -B benchmarks/check.py
git diff --check
git diff --cached --check

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yaml' -o -name '*.yml' \) -print | grep .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.(prompt\.txt|runner\.sh|status|events\.jsonl|last\.md|run\.log)|[^/]*\.DONE)$'; then
  echo "Tracked runner artifacts" >&2
  exit 1
fi
if ! command -v cmake >/dev/null; then
  export PATH="$(python3 -m site --user-base)/bin:$PATH"
fi
cmake --version
cargo fmt --all --check
cargo build --locked --release
cargo test --locked --release
clang -O3 -std=c11 -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
if [[ ! -f target/diamonds.csv ]]; then
  curl --retry 3 -fsSL https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/diamonds.csv -o target/diamonds.csv.tmp
  mv target/diamonds.csv.tmp target/diamonds.csv
fi
python3 benchmarks/check.py

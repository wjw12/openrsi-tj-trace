#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cd "${1:-$here/..}"
test -s data/validated.jsonl
test -s data/fine.jsonl
work=$(mktemp -d)
trap 'rm -f "$work/radius" "$work/witnesses" && rmdir "$work"' EXIT
"${CXX:-g++}" -std=c++17 -O3 "$here/radius.cpp" -o "$work/radius"
"$work/radius" > "$work/witnesses"
python3 -I "$here/characters.py" "$work/witnesses"
python3 -I "$here/scalar.py"
python3 -I "$here/fock.py"

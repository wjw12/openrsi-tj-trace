#!/bin/sh
# Run where verifier.SHA256 is stored. Downloads only the pinned, hashed
# proposer checker and four reference data files.
set -eu
submission=$(realpath "${1:-submission/submission.json}")
hashes=$(realpath verifier.SHA256)
work=$(mktemp -d)
url=https://raw.githubusercontent.com/wjw12/openrsi-tj-curie-sizes/6b5f6c4db0f3e17fc62750c62e404434a3df9abf
cd "$work"
for f in check.py results-N8.json results-N10.json results-N16.json results-N16-modified.json
do
    curl --fail --silent --show-error --location "$url/$f" > "$f"
done
sha256sum --check "$hashes" >&2
python3 -I check.py "$submission"

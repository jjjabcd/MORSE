#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="${repo_root}/morse/oracles/clf_py36.pkl"

if [[ -f "${destination}" ]]; then
    echo "already present: ${destination}"
    exit 0
fi

tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT
url="$(curl -fsSL https://pypi.org/pypi/mol-coma/0.1.5/json | python -c \
    'import json,sys; print(json.load(sys.stdin)["urls"][0]["url"])')"
curl -fsSL "${url}" -o "${tmp_dir}/package.whl"
python -c 'import shutil,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); src=z.open("coma/clf_py36.pkl"); dst=open(sys.argv[2], "wb"); shutil.copyfileobj(src, dst); src.close(); dst.close()' \
    "${tmp_dir}/package.whl" "${destination}"
echo "downloaded: ${destination}"

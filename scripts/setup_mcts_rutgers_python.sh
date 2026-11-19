#!/usr/bin/env bash
# Reuse Rutgers' CUDA packages read-only, installing missing packages in a NEW venv.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
BASE_PYTHON="${MCTS_BASE_PYTHON:-/common/system/venv/python311/bin/python}"
ENV_PATH="${1:-$HOME/chess-five-gpu-env-20261119}"
if [[ -e "$ENV_PATH" ]]; then
  echo "Environment must be new; leaving existing path untouched: $ENV_PATH" >&2
  exit 2
fi
# No CUDA allocation is needed to check that this build includes CUDA support.
"$BASE_PYTHON" -B -c 'import sys, torch; assert sys.version_info >= (3, 11); assert (2, 3) <= tuple(map(int, torch.__version__.split(".")[:2])) < (3, 0), "Base PyTorch must satisfy >=2.3,<3"; assert torch.version.cuda is not None, "The base Python needs CUDA-enabled PyTorch"; print("Reusing", torch.__version__, "CUDA", torch.version.cuda)'
BASE_SITES="$("$BASE_PYTHON" -B -c 'import json, site; print(json.dumps(site.getsitepackages()))')"
"$BASE_PYTHON" -B -m venv "$ENV_PATH"
# A venv made from a venv does not automatically inherit the parent's packages.
# Process its site-package directories explicitly, including their .pth files.
"$ENV_PATH/bin/python" -B - "$BASE_SITES" <<'PY'
import json
from pathlib import Path
import sys
import sysconfig
paths = json.loads(sys.argv[1])
target = Path(sysconfig.get_path('purelib')) / 'rutgers-shared-readonly.pth'
with target.open('x', encoding='utf-8') as stream:
    for path in paths:
        stream.write(f'import site; site.addsitedir({path!r})\n')
PY
"$ENV_PATH/bin/python" -B -m pip install --no-cache-dir \
  -r chess_app/mcts/requirements.txt -r chess_app/mcts/requirements-plots.txt
"$ENV_PATH/bin/python" -B -c 'import chess, gymnasium, numpy, matplotlib, torch; assert torch.version.cuda is not None; print("Training and plotting imports OK; PyTorch:", torch.__version__)'
printf 'Ready. Activate with: source "%s/bin/activate"\n' "$ENV_PATH"

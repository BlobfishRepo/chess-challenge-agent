"""Create a portable, allowlisted remote bundle without Git history or local secrets."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',type=Path,required=True)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    if args.output.exists(): raise ValueError('Output archive must be new')
    tasks=json.loads(args.tasks.read_text(encoding='utf-8'))
    from chess_app.mcts.five_challenge import validate_task_splits
    validate_task_splits(tasks['tasks'])
    raw=subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard','--','chess_app','data/registry','data/challenges.json'],cwd=root)
    paths={Path(p.decode('utf-8')) for p in raw.split(b'\0') if p}
    paths.update(map(Path,['.gitattributes','scripts/train_mcts_five_challenges.sh','scripts/train_mcts_five_challenges_gpu.slurm','scripts/setup_mcts_rutgers_python.sh','docs/FIVE_CHALLENGE_EXPERIMENT.md','tests/test_mcts_five_challenge.py']))
    entries={path.as_posix():root/path for path in paths if (root/path).is_file()}
    entries['experiment-data/tasks.json']=args.tasks.resolve()
    entries['bootstrap/parent.pt']=args.parent.resolve()
    entries['README.md']=root/'docs/FIVE_CHALLENGE_EXPERIMENT.md'
    manifest={'format':'five-challenge-remote-bundle-v1',
              'source_code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              'data_commit':tasks['provenance']['data_commit'],
              'note':'Contains working-tree experiment changes plus selected GitHub data. No .git, credentials, ignored environment, or unrelated experiments.',
              'files':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sorted(entries.items())}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(entries.items()):archive.write(path,name)
        archive.writestr('BUNDLE-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    print(args.output, args.output.stat().st_size,'bytes',hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__=='__main__':main()

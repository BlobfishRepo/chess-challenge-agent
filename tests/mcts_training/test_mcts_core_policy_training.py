from pathlib import Path
from types import SimpleNamespace

import pytest

from chess_app.mcts_training.core_policy_training import main,training_arguments


def test_full_recipe_selects_policy_iteration_with_frozen_value_and_no_progression_gates():
    args=SimpleNamespace(policy=Path('v7/policy.pt'),corpus=Path('v7/teacher.npz'),nnue=Path('helper'),
        output=Path('new-run'),device='cuda',seconds=259200,rounds=100000,workers=8,seed=42,tablebase=None)
    command=training_arguments(args)
    def value(flag):return command[command.index(flag)+1]
    assert value('--scope')=='core' and value('--variant')=='mcts'
    assert value('--simulations')=='256' and value('--policy-mode')=='root'
    assert value('--trainable')=='policy'
    assert value('--outcome-weight')==value('--policy-outcome-weight')=='0'
    assert value('--games-per-round')=='8' and value('--updates-per-round')=='32'
    assert '--no-teacher-stop' in command and '--save-latest' in command
    assert not any(flag in command for flag in ('--extend-checks','--fpu-parent','--require-learning-improvement'))
    args.tablebase=Path('syzygy')
    assert training_arguments(args)[-2:]==['--tablebase','syzygy']


def test_plan_only_writes_nothing_and_does_not_start_training(tmp_path,monkeypatch,capsys):
    paths=[tmp_path/name for name in ('policy.pt','teacher.npz','helper')]
    for path in paths:path.write_bytes(b'fixture')
    import chess_app.mcts_training.frozen_rl as trainer
    def forbidden(*args):raise AssertionError('Training was started by plan-only')
    monkeypatch.setattr(trainer,'main',forbidden)
    flags=[item for name,path in zip(('policy','corpus','nnue'),paths) for item in ('--'+name,str(path))]
    output=tmp_path/'run'
    assert main([*flags,'--output',str(output),'--plan-only'])==0
    assert not output.exists() and 'core-policy-frozen-nnue-v1' in capsys.readouterr().out
    with pytest.raises(SystemExit):main([*flags,'--output',str(output),'--workers','9','--plan-only'])
    output.mkdir()
    with pytest.raises(SystemExit):main([*flags,'--output',str(output),'--plan-only'])

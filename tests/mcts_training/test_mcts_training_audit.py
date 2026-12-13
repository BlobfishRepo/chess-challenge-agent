"""Trajectory label audit and independent incremental evaluator contracts."""
from copy import deepcopy
import json

import chess
import pytest
import torch

from chess_app.core import ChessGame
from chess_app.mcts_training.accumulator_value import AccumulatorValueNet, AccumulatorCache
from chess_app.mcts_training.network import tensor_batch
from chess_app.mcts_training.search import MCTSAgent, SearchConfig
from chess_app.mcts_training.state import encode_game_observation
from chess_app.mcts_training.train import collect_game
from chess_app.mcts_training.training_audit import reconstruct, split_games


def test_audit_reconstructs_terminal_perspective_and_rejects_corruption():
    game=ChessGame("CHALLENGE()",True,"7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    _,record=collect_game(game,MCTSAgent(SearchConfig(simulations=8),seed=3),
        max_plies=4,seed=3,max_seconds=10,knowledge=True)
    record.update(grammar="CHALLENGE()",challenge="standard",training_start_ply=0)
    assert record["outcome"]=="completed"
    samples=reconstruct(record)
    assert samples[0][0].value==1.
    wrong=deepcopy(record)
    wrong["trace"][0]["value_target"]=-1.
    with pytest.raises(ValueError,match="perspective"):
        reconstruct(wrong)
    wrong=deepcopy(record)
    wrong["trace"][0]["turn"]=False
    with pytest.raises(ValueError,match="actor perspective"):
        reconstruct(wrong)


def test_audit_curriculum_cutoff_has_no_invented_value():
    game=ChessGame("CHALLENGE()",True)
    game.submit_move("e2e4")
    _,record=collect_game(game,MCTSAgent(SearchConfig(simulations=2),seed=1),
        max_plies=1,seed=1,max_seconds=10,knowledge=True,keep_cutoff_policy=True)
    record.update(grammar="CHALLENGE()",challenge="standard",training_start_ply=1)
    pairs=reconstruct(record)
    assert pairs[0][0].value is None and pairs[0][1]["start_ply"]==1
    record["trace"][0]["value_target"]=0.
    with pytest.raises(ValueError,match="cutoff"):
        reconstruct(record)


@pytest.mark.parametrize("fen,moves",[
    (chess.STARTING_FEN,["e2e4","a7a6","e4e5","d7d5","e5d6"]),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",["e1g1","e8c8"]),
    ("6k1/P7/8/8/8/8/7p/K7 w - - 0 1",["a7a8n","h2h1n"]),
])
@pytest.mark.parametrize("king_relative",[False,True])
def test_incremental_accumulators_equal_full_recomputation(fen,moves,king_relative):
    torch.manual_seed(3)
    model=AccumulatorValueNet(width=16,king_relative=king_relative).eval()
    cache=AccumulatorCache(model,capacity=8)
    board=chess.Board(fen)
    for uci in [None,*moves]:
        if uci:
            board.push_uci(uci)
        game=ChessGame("CHALLENGE()",board.turn,board.fen())
        observations=tensor_batch([encode_game_observation(game)],"cpu")
        actual=cache.get(board)
        expected=model.accumulators(observations["board"])
        for value,reference in zip(actual,expected):
            torch.testing.assert_close(value,reference[0],atol=1e-6,rtol=1e-5)
    assert cache.full_refreshes==1 and cache.incremental_updates==len(moves)
    with torch.no_grad():
        model.pieces.bias.add_(.1)
    with pytest.raises(RuntimeError,match="unchanged"):
        cache.get(board)


def test_sparse_value_learns_real_outcome_without_policy_features():
    torch.manual_seed(5)
    torch.set_num_threads(1)
    game=ChessGame("CHALLENGE()",True,"7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    observations=tensor_batch([encode_game_observation(game)],"cpu")
    model=AccumulatorValueNet(width=16)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    before=float((model(observations)-1.).square().mean().detach())
    for _ in range(30):
        loss=(model(observations)-1.).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
    assert float((model(observations)-1.).square().mean().detach())<before*.1


def test_wdl_value_encodes_grammar_and_fits_actual_draw_outcomes():
    torch.manual_seed(9)
    game=ChessGame("CHALLENGE()",True)
    observations=tensor_batch([encode_game_observation(game)],"cpu")
    model=AccumulatorValueNet(width=16,grammar_features=True,head="wdl")
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    before=float(model.outcome_loss(observations,torch.tensor([0.])).detach())
    for _ in range(15):
        loss=model.outcome_loss(observations,torch.tensor([0.]))
        optimizer.zero_grad();loss.backward();optimizer.step()
    assert float(model.outcome_loss(observations,torch.tensor([0.])).detach())<before*.1
    assert -1<=float(model(observations)[0].detach())<=1
    with pytest.raises(ValueError,match="actual terminal"):
        model.outcome_loss(observations,torch.tensor([.5]))
    rule_game=ChessGame("CHALLENGE(FORBID(CAPTURE(T)))",True)
    assert not torch.equal(observations["grammar"],tensor_batch([encode_game_observation(rule_game)],"cpu")["grammar"])


def test_independent_residual_starts_at_exact_heuristic():
    from chess_app.mcts_training.search import HeuristicEvaluator
    model=AccumulatorValueNet(width=16,parameterization="heuristic_residual")
    for history in [[],["e2e4","d7d5","e4d5"],["d2d4","e7e5","d4e5","d8h4"]]:
        game=ChessGame("CHALLENGE()",True)
        for move in history:
            game.submit_move(move)
        obs=tensor_batch([encode_game_observation(game)],"cpu")
        moves=tuple(m.uci() for m in game.compliant_moves())
        _,expected=HeuristicEvaluator().evaluate(game,moves)
        assert float(model(obs)[0].detach())==pytest.approx(expected,abs=1e-6)


def test_bounded_research_cycle_writes_actual_ablation_evidence(tmp_path):
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, enable_learned_value, with_value_blend, save_checkpoint
    from chess_app.mcts_training.pretrain import save_corpus
    from chess_app.mcts_training.research_cycle import main
    from chess_app.rl.mate_positions import generate_suite
    torch.set_num_threads(1)
    source=tmp_path/"run"
    source.mkdir()
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.,
        value_parameterization="heuristic_residual")
    save_checkpoint(source/"initial.pt",model)
    suite=generate_suite(20,17)
    samples=[]
    with (source/"experience.jsonl").open("x") as f:
        for i,position in enumerate(suite.train+suite.test):
            board=chess.Board(position.fen)
            _,record=collect_game(ChessGame("CHALLENGE()",board.turn,position.fen),
                MCTSAgent(SearchConfig(simulations=4),seed=i),max_plies=2,seed=i,
                max_seconds=10,knowledge=True)
            record.update(grammar="CHALLENGE()",challenge="standard",training_start_ply=0)
            f.write(json.dumps(record)+"\n")
            samples.extend(s for s,_ in reconstruct(record))
    corpus=tmp_path/"teacher.npz"
    save_corpus(corpus,samples,["validation" if i%5==0 else "train" for i in range(len(samples))],
        {"format":"knowledge-teacher-corpus-v1"})
    output=tmp_path/"experiment"
    assert main(["--run",str(source),"--corpus",str(corpus),"--output",str(output),
        "--updates","2","--check-every","1","--batch-size","4","--threads","1",
        "--variants","joint_uniform","heads_uniform","anchored_heads","sparse_outcomes","sparse_mixed",
        "value_only_mixed","wdl_mixed","wdl_value_only","teacher_refine","residual_value_only","teacher_value_only"])==0
    audit=json.loads((output/"audit.json").read_text())
    assert audit["verified_all_saved_labels"]
    summary=json.loads((output/"summary.json").read_text())
    assert len(summary["variants"])==11
    assert not next(r for r in summary["variants"] if r["variant"]=="teacher_value_only")["rl_outcome_updates"]
    assert all(row["optimizer_updates"]==2 for row in summary["variants"])
    assert not summary["playing_strength_validated"]
    from chess_app.mcts_training.network import load_checkpoint
    frozen,_=load_checkpoint(output/"value_only_mixed/policy.pt")
    for key,tensor in model.state_dict().items():
        torch.testing.assert_close(frozen.state_dict()[key],tensor,atol=0,rtol=0)
    heads=tmp_path/'policy-selection'
    assert main(['--run',str(source),'--corpus',str(corpus),'--output',str(heads),
        '--updates','2','--check-every','1','--batch-size','4','--threads','1',
        '--variants','anchored_heads','--selection','policy','--ordinary-actor-context'])==0
    selected,_=load_checkpoint(heads/'anchored_heads/policy.pt')
    for key,tensor in model.state_dict().items():
        if not key.startswith(('move_head.','value.')):
            torch.testing.assert_close(selected.state_dict()[key],tensor,atol=0,rtol=0)
    history=json.loads((heads/'anchored_heads/history.json').read_text())
    assert all(row['objective']==pytest.approx(row['reserved_policy_kl']+row['teacher_policy_kl']) for row in history)
    with pytest.raises(FileExistsError):
        main(["--run",str(source),"--corpus",str(corpus),"--output",str(output)])


def test_sparse_evaluator_preserves_policy_and_recomputes_turn_and_clock_context():
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, enable_learned_value, with_value_blend, NeuralEvaluator
    from chess_app.mcts_training.research_matches import SparsePolicyEvaluator
    torch.manual_seed(17)
    policy=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    value=AccumulatorValueNet(width=16)
    # Nonzero outputs make the incremental/direct comparison meaningful.
    torch.nn.init.normal_(value.output[-1].weight,std=.1)
    combined=SparsePolicyEvaluator(policy,value,1.)
    for fen in [chess.STARTING_FEN,chess.STARTING_FEN.replace(" w "," b "),
                chess.STARTING_FEN.replace("0 1","80 50")]:
        game=ChessGame("CHALLENGE()",True,fen)
        moves=tuple(m.uci() for m in game.compliant_moves())
        actual_priors,actual_value=combined.evaluate(game,moves)
        priors,_=NeuralEvaluator(policy).evaluate(game,moves)
        assert actual_priors==priors
        observations=tensor_batch([encode_game_observation(game)],"cpu")
        expected=float(value(observations)[0].detach())
        assert actual_value==pytest.approx(expected,abs=1e-6)
    assert combined.cache.full_refreshes==1


def test_research_match_screen_runs_actual_frozen_pairs_and_keeps_cutoffs_unresolved(tmp_path):
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, enable_learned_value, with_value_blend, save_checkpoint
    from chess_app.mcts_training.research_matches import main
    source=tmp_path/"source"
    source.mkdir()
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    save_checkpoint(source/"initial.pt",model)
    output=tmp_path/"matches"
    assert main(["--run",str(source),"--experiment",str(tmp_path),"--output",str(output),
        "--candidates","foundation","--opponents","parent","--pairs","1","--workers","2",
        "--simulations","2","--move-seconds",".01","--max-plies","2","--seconds","60"])==0
    summary=json.loads((output/"summary.json").read_text())
    assert summary["cells"][0]["outcomes"]=={"truncated":2}
    assert summary["cells"][0]["pair_interval"]["mean"] is None
    assert not summary["cells"][0]["adequate"]
    assert not summary["playing_strength_validated"]


def test_root_policy_mode_queries_neural_policy_once_per_actual_decision():
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, enable_learned_value, with_value_blend
    from chess_app.mcts_training.research_matches import SparsePolicyEvaluator,RootGuidedMCTSAgent
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    value=AccumulatorValueNet(width=16)
    evaluator=SparsePolicyEvaluator(model,value,.25,policy_mode="root")
    original=evaluator.policy.evaluate
    calls=[]
    def counted(game,moves):
        calls.append(len(game._history))
        return original(game,moves)
    evaluator.policy.evaluate=counted
    game=ChessGame("CHALLENGE()",True)
    agent=RootGuidedMCTSAgent(SearchConfig(simulations=8),evaluator,seed=3)
    result=agent.search(game)
    assert calls==[0] and result.simulations==8
    game.submit_move(result.move)
    agent.search(game)
    assert calls==[0,1]


def test_research_dashboard_serves_live_reports_without_writing_inputs(tmp_path):
    import threading
    import urllib.request
    from chess_app.mcts_training.research_reporting import server
    results=tmp_path/"results"
    results.mkdir()
    path=results/"audit.json"
    path.write_text('{"verified_all_saved_labels":true}')
    before=path.read_bytes()
    with server(tmp_path,0) as dashboard:
        thread=threading.Thread(target=dashboard.serve_forever)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{dashboard.server_port}/data.json",timeout=3) as response:
                report=json.loads(response.read())
            assert report["audit"]["verified_all_saved_labels"]
            assert report["fits"]==[] and report["screens"]=={}
        finally:
            dashboard.shutdown();thread.join(timeout=3)
    assert path.read_bytes()==before


def test_research_dashboard_aggregates_separate_iterations(tmp_path):
    from chess_app.mcts_training.research_reporting import read_progress
    for name in ("mcts-research-a","mcts-research-b"):
        results=tmp_path/name/"results"
        results.mkdir(parents=True)
        (results/"summary.json").write_text('{"variants":[{"variant":"candidate"}]}')
    data=read_progress(tmp_path)
    assert [r["variant"] for r in data["fits"]]==["mcts-research-a/candidate","mcts-research-b/candidate"]
    assert set(data["audit"])=={"mcts-research-a","mcts-research-b"}
    conversion=tmp_path/"mcts-research-a/convert-example"
    conversion.mkdir()
    (conversion/"progress.json").write_text('{"label":"frozen","games":2,"planned_games":2,"pair_interval":{"mean":1.0},"adequate":true}')
    data=read_progress(tmp_path)
    assert data["screens"]["mcts-research-a/convert-example"]["cells"][0]["pair_interval"]["mean"]==1.


def test_online_plot_inputs_keep_runs_separate_and_preserve_iteration_records(tmp_path):
    from chess_app.mcts_training.research_reporting import online_rows
    for name in ('online-mcts','online-hybrid'):
        run=tmp_path/name;run.mkdir()
        (run/'iteration-0001.json').write_text('{"iteration":1,"completed":7,"attempts":8}')
        (run/'iteration-0001.pt').write_bytes(b'not a report')
        (run/'progress.json').write_text('{"phase":"optimizing"}')
    rows=online_rows(tmp_path)
    assert {row['run'] for row in rows}=={'online-mcts','online-hybrid'}
    assert all(row['completed']==7 and row['attempts']==8 for row in rows)
    assert online_rows(tmp_path/'online-mcts')==[]  # No configuration: this is not a complete run.
    (tmp_path/'online-mcts/configuration.json').write_text('{}')
    assert online_rows(tmp_path/'online-mcts')==[next(row for row in rows if row['run']=='online-mcts')]
    assert (tmp_path/'online-mcts/iteration-0001.json').read_text()=='{"iteration":1,"completed":7,"attempts":8}'


def test_ordinary_policy_role_normalization_is_explicit_and_preserves_real_rule_owner():
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet,NeuralEvaluator
    torch.manual_seed(18)
    model=EngineKnowledgePolicyValueNet()
    torch.nn.init.normal_(model.move_head[-1].weight,std=.2)
    evaluator=NeuralEvaluator(model,ordinary_actor_context=True)
    games=[ChessGame("CHALLENGE()",color) for color in (True,False)]
    moves=tuple(m.uci() for m in games[0].compliant_moves())
    a,_=evaluator.evaluate(games[0],moves)
    b,_=evaluator.evaluate(games[1],moves)
    assert a==b
    assert games[0].challenged_color is True and games[1].challenged_color is False
    grammar="CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CASTLE(T))))"
    rule_games=[ChessGame(grammar,color) for color in (True,False)]
    assert evaluator.observation(rule_games[0])["metadata"][1]==1
    assert evaluator.observation(rule_games[1])["metadata"][1]==0

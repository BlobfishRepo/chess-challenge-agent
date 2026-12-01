"""Teacher child scores, perspective, split exclusion, and actual sparse fitting."""
import json

import chess
import numpy as np
import pytest
import torch

from chess_app.core import ChessGame
from chess_app.mcts.accumulator_value import AccumulatorValueNet,feature_ids
from chess_app.mcts.engine_teacher import board_group
from chess_app.mcts.network import tensor_batch
from chess_app.mcts.state import encode_game_observation
from chess_app.mcts.value_distillation import generate,fit,observation,predictions,score_proxy


def manifest(tmp_path,*,constant=False):
    def row(history,split,scores):
        board=chess.Board()
        for move in history:board.push_uci(move)
        return {"grammar":"CHALLENGE()","initial_fen":chess.STARTING_FEN,
            "challenged_color":True,"history":history,"split":split,
            "board_group":board_group(board),"scores_cp":scores,"depth_min":10}
    rows=[row([],"train",{"e2e4":400,"d2d4":-400,"g1f3":-400 if constant else 400}),
          row(["e2e4"],"validation",{"e7e5":-400,"c7c5":-400})]
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps({"positions_index":rows}))
    return path


def test_child_values_flip_parent_actor_score_and_reserve_validation_roots(tmp_path):
    source=manifest(tmp_path)
    target=tmp_path/"data/children.npz"
    report=generate([source],target)
    assert report["positions"]==4 # e2e4 is the reserved validation ROOT.
    assert report["excluded"]["duplicate_or_reserved"]==1
    with np.load(target,allow_pickle=False) as data:
        assert sorted(data["values"].tolist())==pytest.approx(sorted([.9*np.tanh(1.)]*3+[-.9*np.tanh(1.)]))
        assert data["validation"].sum()==2
        train={tuple(r) for r in data["white"][~data["validation"]]}
        validation={tuple(r) for r in data["white"][data["validation"]]}
        assert not train&validation
    assert not report["rl_verified"] and not report["playing_strength_validated"]
    with pytest.raises(FileExistsError):generate([source],target)


def test_teacher_mate_proxy_keeps_conversion_order_separate_from_normal_scores():
    assert 0<score_proxy(100,400)<score_proxy(900,400)<.9
    assert .9<score_proxy(31980,400)<score_proxy(31995,400)<score_proxy(31999,400)<1.
    assert score_proxy(-31995,400)==-score_proxy(31995,400)


def test_sparse_feature_predictions_equal_full_live_observation():
    torch.manual_seed(3)
    model=AccumulatorValueNet(width=8,king_relative=True).eval()
    torch.nn.init.normal_(model.output[-1].weight,std=.1)
    game=ChessGame("CHALLENGE()",True)
    for move in ["e2e4","c7c5","g1f3"]:game.submit_move(move)
    actual=encode_game_observation(game)
    teacher_view=observation(game.board,True)
    for key in actual:
        np.testing.assert_array_equal(actual[key],teacher_view[key])
    data={"metadata":actual["metadata"][None],"rm_global":actual["rm_global"][None]}
    for key,color in [("white",True),("black",False)]:
        ids=sorted(feature_ids(game.board,color,king_relative=True))
        data[key]=np.pad(np.array([ids],dtype=np.int32),((0,0),(0,32-len(ids))),constant_values=-1)
    value=predictions(model,data,np.array([0]),"cpu")
    expected=model(tensor_batch([actual],"cpu"))
    torch.testing.assert_close(value,expected,atol=1e-6,rtol=1e-5)


def test_normalized_king_value_is_color_mirror_invariant():
    torch.manual_seed(17)
    model=AccumulatorValueNet(width=8,king_relative=True,normalize_context=True).eval()
    torch.nn.init.normal_(model.output[-1].weight,std=.2)
    board=chess.Board()
    for move in ["e2e4","c7c5","g1f3"]:board.push_uci(move)
    states=[ChessGame("CHALLENGE()",True,board.fen()),ChessGame("CHALLENGE()",False,board.mirror().fen())]
    with torch.inference_mode():
        values=model(tensor_batch([encode_game_observation(g) for g in states],"cpu"))
    torch.testing.assert_close(values[0],values[1],atol=1e-6,rtol=1e-5)


def test_king_relative_distillation_trains_and_saves_usable_sidecar(tmp_path):
    torch.set_num_threads(1)
    source=manifest(tmp_path,constant=True)
    target=tmp_path/"data/children.npz"
    generate([source],target)
    report=fit(target,tmp_path/"fit",width=8,updates=40,batch_size=8,learning_rate=.01,
        check_every=5,patience=8,seconds=60)
    assert report["optimizer_updates"]>0 and report["best_step"]>0
    assert report["validation_mse"]<report["zero_validation_mse"]*.2
    checkpoint=torch.load(tmp_path/"fit/value.pt",weights_only=True)
    assert checkpoint["configuration"]["king_relative"] and not checkpoint["rl_verified"]
    assert not checkpoint["configuration"]["factorized"]
    deployed=AccumulatorValueNet(width=8,**checkpoint["configuration"]).eval()
    deployed.load_state_dict(checkpoint["state_dict"])
    with np.load(target,allow_pickle=False) as archive:
        data={key:archive[key] for key in archive.files if key!="report"}
    indices=np.flatnonzero(data["validation"])
    with torch.inference_mode():
        values=predictions(deployed,data,indices,"cpu")
    mse=float((values-values.new_tensor(data["values"][indices])).square().mean())
    assert mse==pytest.approx(report["validation_mse"],abs=1e-6)
    assert not report["playing_strength_validated"]
    with pytest.raises(FileExistsError):fit(target,tmp_path/"fit")

"""Focused teacher generation preserves episode/board split provenance."""
import json
from types import SimpleNamespace

import chess
import chess.engine
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.engine_teacher import engine_targets,board_group
from chess_app.mcts.focused_teacher import generate
from chess_app.mcts.pretrain import load_corpus,save_corpus
from chess_app.mcts.search import MCTSAgent,SearchConfig
from chess_app.mcts.train import collect_game
from chess_app.mcts.training_audit import load_games,split_games
from chess_app.rl.mate_positions import generate_suite


class Teacher:
    id={"name":"fixture"}
    def configure(self,options):
        assert options["UCI_ShowWDL"]
    def analyse(self,board,limit,*,multipv,root_moves,game):
        return [{"pv":[move],"score":chess.engine.PovScore(chess.engine.Cp(100-i*20),board.turn),
            "wdl":chess.engine.PovWdl(chess.engine.Wdl(600,300,100),board.turn),
            "nodes":limit.nodes,"depth":12}
            for i,move in enumerate(root_moves[:multipv])]
    def __enter__(self):return self
    def __exit__(self,*_):pass


def test_focused_labels_preserve_existing_corpus_and_new_reserved_games(tmp_path,monkeypatch):
    from chess_app.mcts import focused_teacher
    teacher=Teacher()
    samples,index=[],[]
    for split,history in [("train",[]),("validation",["e2e4"])]:
        game=ChessGame("CHALLENGE()",True)
        for move in history:game.submit_move(move)
        sample,_=engine_targets(game,teacher,nodes=10,top_k=2)
        samples.append(sample)
        index.append({"split":split,"board_group":board_group(game.board),"source":"fixture",
            "initial_fen":chess.STARTING_FEN,"history":history,"grammar":"CHALLENGE()",
            "challenged_color":True,"episode":split})
    corpus=tmp_path/"original.npz"
    save_corpus(corpus,samples,["train","validation"],{"format":"knowledge-teacher-corpus-v1"})
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"positions_index":index}))
    before=corpus.read_bytes()
    experience=tmp_path/"experience.jsonl"
    with experience.open("x") as f:
        for i,position in enumerate(generate_suite(20,17).train):
            board=chess.Board(position.fen)
            _,record=collect_game(ChessGame("CHALLENGE()",board.turn,position.fen),
                MCTSAgent(SearchConfig(simulations=2),seed=i),max_plies=1,seed=i,
                max_seconds=10,knowledge=True)
            record.update(challenge="standard",grammar="CHALLENGE()",training_start_ply=0)
            f.write(json.dumps(record)+"\n")
    engine=tmp_path/"engine"
    engine.write_bytes(b"fixture identity only")
    monkeypatch.setattr(focused_teacher.chess.engine.SimpleEngine,"popen_uci",lambda _:teacher)
    args=SimpleNamespace(output=tmp_path/"new",corpus=corpus,manifest=manifest,
        experience=experience,engine=engine,positions=20,minimum_positions=8,
        positions_per_game=1,nodes=10,top_k=2,temperature_cp=80.,position_seconds=1.,
        seconds=30.,threads=1)
    report=generate(args)
    assert report["new_engine_positions"]>=8 and not report["rl_verified"]
    assert corpus.read_bytes()==before
    train,validation,_=load_corpus(args.output/"teacher.npz")
    assert len(train)+len(validation)==report["positions"]
    games=load_games(experience,positions=1)
    _,reserved=split_games([g for g in games if g["record"]["outcome"]=="completed"],stratified=True)
    reserved_ids={g["id"] for g in reserved}
    output=json.loads((args.output/"teacher-manifest.json").read_text())
    seen={}
    for row in output["positions_index"]:
        assert row["board_group"] not in seen or seen[row["board_group"]]==row["split"]
        seen[row["board_group"]]=row["split"]
        if row["source"]=="stockfish_focused_training_trajectory":
            assert (row["episode"].removeprefix("focused-") in reserved_ids)==(row["split"]=="validation")
    with pytest.raises(FileExistsError):generate(args)

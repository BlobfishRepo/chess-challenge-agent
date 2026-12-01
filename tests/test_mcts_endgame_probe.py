"""Frozen conversion probes use real game results and explicit study starts."""
import json
from time import perf_counter

from chess_app.mcts.endgame_probe import cases,play,summarize
from chess_app.mcts.network import EngineKnowledgePolicyValueNet,enable_learned_value,with_value_blend,save_checkpoint


def test_conversion_case_selection_is_reserved_and_resets_study_clocks(tmp_path):
    rows=[]
    for fen in ["7k/8/5KQ1/8/8/8/8/8 w - - 45 40","k7/8/1QK5/8/8/8/8/8 w - - 45 40"]:
        rows.append({"split":"validation","grammar":"CHALLENGE()","initial_fen":fen,
            "history":[],"scores_cp":{"fixture":31997}})
    rows.append({**rows[0],"split":"train"})
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps({"positions_index":rows}))
    selected=cases(path,2,1)
    assert len(selected)==2 and all(r["fen"].endswith("0 1") for r in selected)
    assert selected==cases(path,2,1)


def test_actual_mating_results_and_mirrored_conversion_pairs(tmp_path):
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    path=tmp_path/"policy.pt"
    save_checkpoint(path,model)
    task={"case":{"fen":"7k/8/5KQ1/8/8/8/8/8 w - - 0 1","name":"fixture","reported_mate_moves":1},
        "policy":str(path),"value":None,"weight":0.,"policy_mode":"root","variant":"mcts",
        "simulations":2,"move_seconds":0.,"max_plies":4,"game_seconds":20.,"seed":3}
    records=play(task,perf_counter()+30)
    assert [r["outcome"] for r in records]==["win","win"]
    assert {r["challenged_color"] for r in records}=={True,False}
    report=summarize(records,2)
    assert report["conversion_rate_completed"]==1. and report["adequate"]
    assert not report["playing_strength_validated"]
    records[0]["outcome"]="truncated"
    report=summarize(records,2)
    assert report["pair_interval"]["mean"] is None and not report["adequate"]

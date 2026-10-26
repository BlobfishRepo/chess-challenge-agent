"""Semantic and provenance checks for agent-authored realistic labels."""

from copy import deepcopy

import chess
import pytest

from chess_app.grammar import EvaluationContext, evaluate_challenge
from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import text_hash
from chess_app.nlp.dataset import (check_source_annotations, load_prepared, load_wording_prepared,
                                  prepare_wording_dataset, validate_example)
from chess_app.nlp.io import write_json
from chess_app.nlp.known_training import train_known
from chess_app.nlp.realistic import reference, source_decision


@pytest.mark.parametrize("group,fen,uci,wanted", [
    ("global_first_pawn_single", chess.STARTING_FEN, "e2e3", True),
    ("global_first_pawn_single", chess.STARTING_FEN, "e2e4", False),
    ("global_first_pawn_single", "k7/8/8/8/8/8/3p4/7K b - - 0 1", "d2d1q", False),
    ("global_first_pawn_single", "4k3/8/8/8/8/3p4/4P3/4K3 w - - 0 1", "e2d3", True),
    ("global_capture_radius_one", "4k3/8/8/3p4/5N2/8/8/4K3 w - - 0 1", "f4d5", True),
    ("global_capture_radius_one", "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", False),
    ("global_b4", chess.STARTING_FEN, "b2b4", True),
    ("global_piece_color_change", chess.STARTING_FEN, "e2e3", False),
    ("global_piece_color_change", "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1", "d4d5", True),
    ("global_piece_color_change", "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1", "d4d6", False),
    ("global_piece_color_change", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", True),
    ("global_piece_color_change", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", False),
    ("global_kingside_to_queenside", "7k/8/8/8/4Q3/8/8/4K3 w - - 0 1", "e4d4", True),
    ("global_kingside_to_queenside", "4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1", "d4e4", False),
    ("global_center_exit", "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1", "d4d7", True),
    ("global_center_exit", "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1", "d4e4", False),
    ("global_center_exit", chess.STARTING_FEN, "e2e4", False),
    ("global_capture_check", "8/8/8/k2pP2R/8/8/8/4K3 w - d6 0 1", "e5d6", True),
])
def test_realistic_rules_preserve_distinguishing_chess_cases(group, fen, uci, wanted):
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    assert board.is_valid() and move in board.legal_moves
    for self_color in (chess.WHITE, chess.BLACK):
        assert evaluate_challenge(reference(group).compile(), EvaluationContext(board, move, self_color)).violated == wanted


def test_source_and_user_ch111_are_not_conflated():
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    context = EvaluationContext(board, chess.Move.from_uci("e4d5"), chess.BLACK)
    assert evaluate_challenge(source_decision(111)[1].compile(), context).violated
    assert not evaluate_challenge(reference("self_pawn_captures").compile(), context).violated
    assert source_decision(13)[1].status == "ambiguous"
    assert source_decision(19)[1].status == "unsupported"


def _rows():
    seeds = seed_examples()
    training = [deepcopy(next(row for row in seeds if row["target"]["status"] == status))
                for status in ("translated", "ambiguous", "unsupported")]
    for row in training:
        row.update(provenance="agent_annotation", review_status="machine_checked", annotator="Codex",
                   human_reviewed=False, reviewer=None, annotation_origin="user_table")
    splits = {"train": training}
    for split in ("validation", "test"):
        rows = []
        for parent in training:
            row = deepcopy(parent)
            row.update(example_id=parent["example_id"] + ":" + split,
                       text=split + " unique wording " + parent["text"], annotation_origin="agent_paraphrase",
                       parent_example_id=parent["example_id"], parent_text_sha256=parent["text_sha256"])
            row["text_sha256"] = text_hash(row["text"])
            rows.append(row)
        splits[split] = rows
    return splits


def test_agent_labels_cannot_claim_human_approval():
    row = _rows()["train"][0]
    validate_example(row)
    row["human_reviewed"] = True
    with pytest.raises(ValueError, match="human reviewed"):
        validate_example(row)


def test_wording_protocol_checks_parentage_and_does_not_weaken_grouped_split(tmp_path):
    sources = tmp_path / "sources.json"
    write_json(sources, [])
    splits = _rows()
    prepare_wording_dataset(splits, tmp_path / "dataset", sources)
    assert load_wording_prepared(tmp_path / "dataset")[1] == splits
    with pytest.raises(ValueError, match="leakage"):
        load_prepared(tmp_path / "dataset")
    stale = deepcopy(splits)
    stale["validation"][0]["parent_text_sha256"] = "outdated"
    with pytest.raises(ValueError, match="parent"):
        prepare_wording_dataset(stale, tmp_path / "stale", sources)
    with pytest.raises(ValueError, match="allow-agent-labels"):
        train_known(tmp_path / "dataset", tmp_path / "run", tmp_path / "model")
    assert not (tmp_path / "run").exists()


def test_agent_collected_labels_still_require_current_eligible_source(tmp_path):
    row = _rows()["train"][0]
    row.update(example_id="CH000001", annotation_origin="collected", source_video_id="one")
    source = tmp_path / "source.json"
    write_json(source, [{"challengeId": "CH000001", "challengeText": row["text"],
                        "sourceVideoId": "one", "reviewStatus": "included", "isValidated": False}])
    with pytest.raises(ValueError, match="Stale"):
        check_source_annotations([row], source)

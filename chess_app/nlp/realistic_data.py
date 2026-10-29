"""Prepare a declared known-meaning dataset from real AI-authored annotations."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import TranslationResult, meaning_key, normalize_text, text_hash
from chess_app.nlp.dataset import prepare_wording_dataset, validate_example
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.realistic import REASONS, _agent_row, checked_fixtures, reference
from chess_app.nlp.paths import FAMILIAR_WORDING_ARTIFACT, ORIGINAL_CHALLENGES


# Three training phrasings, then one validation and one test phrasing. These
# are AI-authored references, not newly collected human annotations.
WORDING = {
 "self_pawn_captures": (
  "Pawn captures by you are not permitted.", "You must avoid taking anything with a pawn.", "Your pawns may move quietly but may never take a unit.",
  "Any time one of your pawns takes another unit, the challenge fails.", "A pawn of yours taking an enemy unit is a losing action."),
 "pawn_captures_only": (
  "You must use a pawn whenever you capture.", "Your non-pawn units are forbidden from taking anything.", "Captures by you require a pawn as the moving unit.",
  "Whenever you take an enemy unit, the mover has to be one of your pawns.", "Taking with a knight, bishop, rook, queen, or king loses; your pawn captures are fine."),
 "pieces_a_file": (
  "None of your non-pawn pieces may finish a move on file a.", "Keep your knights, bishops, rooks, queens and king from moving onto file a.", "Moving one of your non-pawn units to column a is forbidden.",
  "A non-pawn unit of yours ending its turn on column a makes you lose.", "Your pawns may use column a, but landing there with any other unit loses."),
 "queen_distance": (
  "A queen of either side travelling two or more squares loses the challenge.", "Neither queen may travel farther than one square in a turn.", "A queen moving at Chebyshev distance above one ends the challenge.",
  "The challenge fails when a queen belonging to either player moves a distance greater than one.", "Each queen move by either side must have maximum file-or-rank displacement at most one."),
 "piece_diagonals": (
  "Every one of your non-pawn moves must follow a diagonal.", "Your pawns are unrestricted, while all your other units must move diagonally.", "A non-diagonal move by your king or another non-pawn unit loses.",
  "With your units other than pawns, equal absolute file and rank displacement is required.", "You lose on a non-diagonal move by one of your non-pawn units; pawn moves are exempt."),
 "king_castle_exception": (
  "Either player's king moving normally loses, but a castle is exempt.", "Both kings are forbidden from making non-castling moves.", "A king turn is losing unless it is castling, regardless of player.",
  "The only permitted movement of either king is a castle.", "Castling with either king is allowed; moving either king any other way ends the challenge."),
 "odd_rank_capture": (
  "Your captures may finish only on even-numbered ranks.", "You lose if your capture destination is on rank one, three, five, or seven.", "Capturing onto an odd rank with one of your units is forbidden.",
  "Any capture you make must end on an even rank, including an en passant destination.", "A capture by you fails the challenge when its destination rank has odd parity."),
 "pacifist": (
  "Your turns must neither take a unit nor deliver check.", "Giving check or capturing anything on your turn is forbidden.", "You lose whenever your move checks the enemy king or takes an enemy unit.",
  "No move of yours may be a capture or a checking move.", "On each of your turns, capturing and giving check are both losing actions."),
 "no_queen": (
  "Your queen is forbidden from making any move.", "A turn moving one of your queens ends your challenge.", "Leave every queen of yours unmoved throughout the game.",
  "Selecting your queen as the moving unit is a loss.", "The moving unit on your turns must never be a queen."),
 "no_castling": (
  "Castling is forbidden for you.", "You lose if you perform either kind of castling.", "Your king may move, but you may never castle.",
  "Neither a kingside nor a queenside castle is permitted on your turn.", "Performing a castle with your own king fails this challenge."),
 "no_captures": (
  "Every turn of yours must be a non-capturing move.", "Taking any enemy unit with any of your units is forbidden.", "A capture on your turn immediately loses the challenge.",
  "You must leave opposing units uncaptured by all of your moves.", "Any of your captures, including en passant, is a losing move."),
 "opponent_pawn_captures": (
  "Your opponent taking a unit with a pawn makes you lose.", "Enemy pawns may not capture anything.", "Pawn captures made by the opponent are forbidden.",
  "The challenge ends if the opposing player uses a pawn to take a unit.", "It is your opponent's pawn captures, not your own, that trigger the loss."),
 "both_pawn_captures": (
  "All pawn captures are forbidden for both colors.", "A pawn taking a unit is losing regardless of who moved it.", "The challenge ends if either player captures with a pawn.",
  "Neither White nor Black may make any pawn capture.", "Pawns on both teams are allowed quiet moves only."),
 "no_pawn_or_rook": (
  "Neither pawns nor rooks may be the moving unit on your turn.", "Any move of your pawn or your rook loses.", "Your knights, bishops, queens and king may move, but your pawns and rooks may not.",
  "Moving a unit of your own that is a pawn or a rook fails the challenge.", "You lose as soon as you choose one of your rooks or pawns to move."),
 "opponent_no_check": (
  "A checking turn by your opponent causes you to lose.", "The enemy player may never give your king check.", "If an opponent move delivers check, the challenge fails.",
  "Your loss is triggered by the opposing side making a checking move.", "The opponent must not give check, including by a discovered attack."),
 "global_pieces_a_file": (
  "Neither player may land a non-pawn unit on column a.", "Any non-pawn unit ending a turn on file a makes you lose.", "Both colors' non-pawn units are forbidden from landing on the a-file.",
  "A non-pawn arrival on column a loses regardless of which side moved.", "Pawns of either color may use file a; no other unit may land there."),
 "global_piece_color_change": (
  "A non-pawn unit of either side may not change square color when moving.", "Either player's non-pawn movement must preserve square color, including castling rooks.", "Any non-pawn changing between light and dark loses for either actor, including a rook moved while castling.",
  "You lose if any non-pawn changes square color, including a rook moved during castling.", "Any non-pawn of either player changing from light to dark or vice versa is losing, including castling's rook."),
 "global_first_pawn_single": (
  "A pawn belonging to either player loses the challenge if its first move is only one square.", "Both players' pawns must move two squares on their first turn with that pawn.", "One-square first moves by any pawn are forbidden, including first-move captures.",
  "Any pawn's initial move being a single square causes a loss.", "For either side, a pawn making its first move cannot advance just one rank."),
 "self_diagonal_except_knights": (
  "Your knights are exempt, but every other unit of yours must move diagonally.", "All your moves except knight moves must follow a diagonal, including pawn moves.", "A non-diagonal turn by you loses unless the mover is a knight.",
  "Diagonal movement is compulsory for all your units other than knights.", "You may move a knight freely; all other units you move, even pawns, must travel diagonally."),
 "global_b4": (
  "Either player landing any unit on b4 loses the challenge.", "Square b4 is a forbidden destination for units of both players.", "You lose whenever a pawn or any other unit arrives at b4.",
  "A turn ending on square b4 is losing regardless of actor or unit type.", "Any arrival at b4 by either team immediately triggers your loss."),
 "global_g_file": (
  "No unit belonging to either side may land on file g.", "Any pawn or piece arriving on column g causes a loss.", "Column g is a forbidden destination for both players' units.",
  "The challenge fails on any turn whose destination file is g.", "An arrival anywhere on the g-file loses, whether White or Black moved."),
 "global_capture_radius_one": (
  "Neither side may make a capture farther than one square, with diagonals counted as one.", "Captures by either player are restricted to adjacent destination squares.", "Any capture with maximum coordinate displacement greater than one loses.",
  "Both players' captures must stay within Chebyshev radius one of the origin.", "A capture by either color fails if the destination is more than one square away, including diagonal distance."),
 "global_piece_distance_one": (
  "Non-pawn units of either side may not move exactly one square.", "Any one-square move by a non-pawn unit loses the challenge.", "Moving a king, queen, rook, bishop or knight a distance of exactly one is forbidden for both players.",
  "Either player's non-pawn move triggers a loss when its Chebyshev distance equals one.", "A non-pawn moving just one square ends the challenge; pawns are exempt."),
 "global_kingside_to_queenside": (
  "A non-pawn moving from files e through h to files a through d loses, for either player.", "Neither side may transfer a non-pawn from the kingside half to the queenside half.", "A non-pawn crossing from the e-h files onto an a-d file is forbidden for both colors.",
  "You lose if either actor moves a non-pawn from E-H to A-D; reverse crossings are allowed.", "The forbidden transition for any non-pawn is from a kingside file to a queenside file, regardless of side."),
 "global_bishop_moves": (
  "A move by either player's bishop immediately loses the challenge.", "Both colors are forbidden from moving a bishop.", "Any turn whose moving unit is a bishop triggers your loss.",
  "The challenge ends whenever either side chooses a bishop to move.", "Bishop moves by White or Black are losing events."),
 "global_capture_check": (
  "Any capture that also gives check loses, whichever side makes it.", "Neither player may take a unit while delivering check on that turn.", "A checking capture by either actor triggers your loss.",
  "You lose when a turn is simultaneously a capture and a checking move.", "Taking a unit and checking the king in the same turn is forbidden to both sides."),
 "global_center_exit": (
  "Any unit currently in c3-f6 may not move outside that central 4x4 region.", "Neither side may move a pawn or piece out of the middle sixteen squares once it is there.", "A move from files c-f and ranks 3-6 to a square outside that box loses for either actor.",
  "A unit of either color leaving the c3-f6 box fails the challenge; entering is allowed.", "Both sides must keep a unit within the central sixteen squares whenever its move starts there."),
}

REJECTION_WORDING = {
 "engine": ("An engine-labelled blunder by my opponent makes me lose.", "If Stockfish classifies my move as a blunder, the challenge ends."),
 "history": ("My next two turns must use the very same individual pawn.", "I lose if I move the same individual unit on three successive turns."),
 "board": ("I lose whenever an enemy queen attacks my bishop.", "I lose if my bishop is undefended after any turn."),
 "external": ("Any chat message from either player ends my challenge.", "A player taking longer than three seconds to move makes me lose."),
 "unclear": ("Every capture I make must be clever.", "I lose whenever a move is rude."),
 "random": ("A randomly chosen file is forbidden, but the chosen file has not been supplied.", "I must move a randomly selected unit whose identity has not been provided."),
 "capture_rank": ("A piece or pawn being captured on an odd rank makes me lose.", "If a unit is captured on an odd-numbered rank, the challenge fails."),
}


def _paraphrase(parent: dict, identifier: str, text: str) -> dict:
    row = _agent_row(identifier, text, parent["group_id"], TranslationResult.from_dict(parent["target"]),
                     parent["fixtures"], "agent_paraphrase",
                     "AI-authored wording preserving the parent meaning; fixtures reused, not independent new positions.")
    row.update(parent_example_id=parent["example_id"], parent_text_sha256=parent["text_sha256"],
               source_video_id=parent.get("source_video_id"))
    return row


def prepare(labels_path: Path, output: Path, sources: Path) -> dict:
    training = read_json(labels_path)
    by_text = {normalize_text(row["text"]): row for row in training}
    fixtures = {row["group_id"]: row["fixtures"] for row in training if row["target"]["status"] == "translated"}
    # Retain the old developer references as such; do not call them collected data.
    for seed in seed_examples():
        row = deepcopy(seed)
        group = row["group_id"]
        if row["target"]["status"] == "translated":
            row["target"] = reference(group).to_dict()
            if group not in fixtures:
                fixtures[group] = checked_fixtures(group)[0]
            row["fixtures"] = deepcopy(fixtures[group])
        else:
            category = "unclear" if row["target"]["status"] == "ambiguous" else (
                "board" if "keep both" in normalize_text(row["text"]) else "history" if group in {"history", "objective"} else "engine")
            row["group_id"] = "capability:" + category
            row["target"] = TranslationResult(REASONS[category][0], reason=REASONS[category][1]).to_dict()
        existing = by_text.get(normalize_text(row["text"]))
        if existing:
            if meaning_key(TranslationResult.from_dict(existing["target"])) != meaning_key(TranslationResult.from_dict(row["target"])):
                raise ValueError("Contradictory seed and realistic labels")
        else:
            validate_example(row)
            training.append(row)
            by_text[normalize_text(row["text"])] = row
    parents = {row["group_id"]: row for row in training}
    validation, test = [], []
    for group, texts in WORDING.items():
        parent = parents[group]
        for i, text in enumerate(texts[:3]):
            key = normalize_text(text)
            if key not in by_text:
                row = _paraphrase(parent, f"realistic-augmentation:{group}:{i}", text)
                training.append(row)
                by_text[key] = row
            elif meaning_key(TranslationResult.from_dict(by_text[key]["target"])) != meaning_key(TranslationResult.from_dict(parent["target"])):
                raise ValueError("Contradictory augmentation")
        validation.append(_paraphrase(parent, "realistic-validation:" + group, texts[3]))
        test.append(_paraphrase(parent, "realistic-test:" + group, texts[4]))
    for category, texts in REJECTION_WORDING.items():
        parent = parents["capability:" + category]
        validation.append(_paraphrase(parent, "realistic-validation:reject:" + category, texts[0]))
        test.append(_paraphrase(parent, "realistic-test:reject:" + category, texts[1]))
    extra_tests = [
        ("history", "On every seventh turn, the moving unit must match the unit used two turns ago."),
        ("board", "The challenge fails whenever no pawn has any legal move."),
        ("external", "An accepted draw offer requires me to draw a picture."),
    ]
    for i, (category, text) in enumerate(extra_tests):
        test.append(_paraphrase(parents["capability:" + category], f"realistic-test:extra:{i}", text))
    # Retire the old failed history probe into training, not the new test set.
    old_failure = "Your next move must match your previous move."
    if normalize_text(old_failure) not in by_text:
        row = _paraphrase(parents["capability:history"], "retired-probe:history", old_failure)
        row["label_notes"] += " Previously inspected October 24 probe, deliberately retired into training."
        training.append(row)
    # Guard against accidentally calling previously inspected wording 'fresh'.
    old_paths = [FAMILIAR_WORDING_ARTIFACT / "validation.json", FAMILIAR_WORDING_ARTIFACT / "test.json"]
    old_texts = {normalize_text(row["text"]) for path in old_paths if path.is_file() for row in read_json(path)}
    if any(normalize_text(row["text"]) in old_texts for row in validation + test):
        raise ValueError("New evaluation accidentally reuses an inspected old wording probe")
    manifest = prepare_wording_dataset({"train": training, "validation": validation, "test": test}, output, sources)
    write_json(output / "annotation_input.json", {
        "labels_path": str(labels_path), "labels_sha256": text_hash(labels_path.read_text(encoding="utf-8")),
        "fresh_wording_checked_against": [str(p) for p in old_paths],
        "previous_failed_probes_reused_for_training": True,
        "previous_24_probes_are_not_a_fresh_test": True,
        "translated_training_targets": len({meaning_key(TranslationResult.from_dict(r["target"])) for r in training if r["target"]["status"] == "translated"})})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.labels, args.output, args.sources)
        print(json.dumps(manifest, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

# Stratified wording review

The manually inspected sample contains 58 target grammars and all 103 linked wordings. It includes 15 fundamental, 15 basic compositional, 19 advanced and nine compound targets. One complete family from each of the 14 contrastive dimensions is included. The exact primary proposal IDs are in `summary.json` under `review_target_ids`. Join those IDs to `example_id` and `parent_example_id` in the accepted inventory to recover the full review set. Other candidates received automated checks.

- Actor and role contrasts preserved “you,” “your opponent,” and “either player.” The bishop example distinguishes “captures with a bishop” from “captures a bishop.” The compound both-player examples state two separate achievements.
- Logic examples bind checking and piece use to one move. Numerical comparisons distinguish exactly, at least and at most, with the counted unit explicitly given as plies.
- Spatial contrasts preserve starting versus destination squares. Color-relative directions name White and Black. Absolute displacement says how many files or ranks change and leaves the other coordinate unrestricted.
- Board contrasts preserve the owner, attacked versus defended, and existential versus universal scope. Universal wording explains empty-set behavior. Terminal wording ties board observation to the winning move.
- The deadline families distinguish the opening window from a trigger-relative window and exclude the trigger ply. Previous-turn families name whose move supplies the comparison. The compound prerequisite sample separately requires the guarded event.

The inherited renderer produced “1 plies,” “every 3th personal turn of you,” and “the players' queens counts.” These were corrected through a full-run-only wording pass that preserves the AST. The alternate achievement frame now asks for a qualifying completed move. This avoids suggesting that the specified event occurs after a separate move. Review caught a boundary error in the initial edit on opponent wording. The final rewrite limits the SELF substitution to the complete word “you.” The test covers singular plies, own and opponent turns, and material wording.

Remaining quality limitations include repetitive modal frames, technical terms such as “ply,” and formal or cumbersome phrasing for vacuity and repeated deadlines. These are priorities for the paraphrase queue. Local behavior evidence cannot establish whether all compound requirements are attainable from the starting position.

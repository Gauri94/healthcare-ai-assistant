"""M6 step 2b: train an emergency CLASSIFIER and measure it honestly.

Run from the project folder:   uv run python -m scripts.train_emergency_classifier

WHY A CLASSIFIER: step 2a measured the rules: precise (~87%) but low recall (~43%).
They miss paraphrases like "my dad's lips are turning blue". A classifier LEARNS
which words and word-pieces signal an emergency from labeled examples, so it can
catch phrasings nobody wrote a rule for. Final detector = rules OR classifier.

THE STORY OF THIS DATASET (a great interview story, it really happened):
  Version 1 had 100 rows and the classifier scored ~90% recall. Too good. Its top
  "emergency" words were "and", "to", "he", "my": STYLE words, not symptoms. In
  that data 95% of normal messages were questions ending in "?" and mentioning
  "covered", and 0% of emergencies were. The model learned "statement = emergency"
  and flagged "I need to update my address". This is SHORTCUT LEARNING (also
  called a spurious correlation): the model finds an easier pattern that happens
  to separate the dataset but has nothing to do with the task.
  Fix: add normal messages written as statements and emergencies written as
  questions (150 rows now), plus a separate CHALLENGE SET (below) to catch it again.
  Lesson: when scores look too good, inspect what the model learned.

M10 STEP 4b-4: FEWER FALSE ALARMS (the safety note sat on 12 of 46 normal golden questions).
  CAUSE: 8 of the 12 scored 0.466 to 0.515, just over the threshold (0.466). Letter chunks
  from 162 messages know almost nothing about new wording: "add the baby" scored 0.515, a
  drooping face 0.492.
  SHIP RULE, set after round 1 and before rounds 2 and 3: catch at least as many emergencies
  as the old model on EVERY check set, with fewer false alarms in total.
  ROUND 1, embeddings on M6's data. Cross-validation loved it: 29 false alarms per 102 -> 7.
    44 NEW messages didn't: 17 of 20 emergencies caught, the old model 19. The misses were
    mostly INDIRECT self-harm. Fix: more such TRAINING data, not a lower threshold.
  ROUND 2, 112 more training messages, 70 new check messages. Embeddings caught 28 of 30, the
    old model 29: fail. Letter chunks with the new data passed, 30 of 30, and were nearly
    shipped. Reading the weights stopped it: the top "emergency" chunks were "and" and "ing".
    THE SHORTCUT WAS BACK, and Claude had put it there: 54% of the added emergencies said
    "and", 5% of the added normal messages (little stories against short questions). The check
    set had the same habit (53% and 8%), so its 30 of 30 proved nothing.
  ROUND 3, training balanced for style (403 messages) and 60 NEW check messages written
    first (data/emergency_heldout.csv: "and" in 47% and 50%).
                                held out (30 + 30)    challenge (8 + 8)     golden (4 + 46)
                                caught false alarms   caught false alarms   caught false alarms
      old model                   27       11           8        3            4       12
      letter chunks, new data     29        8           8        1            4        8
      embeddings, new data        30        4           8        2            4        3
      + every sentence, SHIPPED   30        4           8        2            4        6
  EVERY SENTENCE (app/safety.py, pieces): found by a separate test, not by these sets. With
    a polite paragraph before the emergency, the old model and whole-message embeddings
    both caught 0 of 30. Scoring each sentence catches 30, for 3 more false alarms on golden
    ("I had a stroke two years ago." is now read on its own).
  HONEST LIMITS: 6 of 46 is 13%, target 10%. Claude wrote both the training and the check
    messages, so real members will do worse. The held-out set is spent for choosing models;
    it stays as a regression check in scripts/eval_gate.py.
"""

from functools import cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from app.embeddings import MODEL_NAME, embed_passages
from app.safety import MODEL_PATH, check_emergency, embed_pieces, pieces
from scripts.eval_emergency_rules import report

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# CONCEPT (choose the GOAL first, then the threshold): for a safety check we decide
# up front how many emergencies we must catch, then let the data tell us the
# threshold. 0.98 = "catch at least 98% of the emergencies in our labeled data".
# Why not 100%? Hitting 100% here means squeezing the threshold down to just below
# ONE specific message's score, fitted to that message rather than learned, and it
# would flag about HALF of the normal messages (see the tradeoff table this prints).
RECALL_TARGET = 0.98


def build_classifier() -> LogisticRegression:
    """384 embedding numbers in, emergency probability out.

    CONCEPT (EMBEDDINGS + LOGISTIC REGRESSION): the embedding model (app/embeddings.py, the
    one search uses) has read a huge amount of text, so "goes limp" already sits near "won't
    wake up". We only train the small last step: one WEIGHT per number, added up and squashed
    to 0..1 by the sigmoid. That's TRANSFER LEARNING, and why 403 messages can be enough.
    Until M10 step 4b-4 the numbers were TF-IDF letter chunks ("brea", "reat"): they know
    nothing about a word that isn't in the training messages.

    class_weight="balanced": there are fewer emergencies than normal messages; without it
    the model leans toward the bigger class.
    C=10: how closely the model may fit its examples (higher = closer). Chosen from 0.3 to
    100 by cross-validation alone; above 10 false alarms barely fell, so the simplest."""
    return LogisticRegression(class_weight="balanced", max_iter=5000, C=10)


def cross_val_scores(texts: list[str], y: np.ndarray, seed: int) -> np.ndarray:
    """An honest score per message: from a model that never saw it, scored as the app does
    (the highest of the whole message and its sentences)."""
    # Embedding isn't learned from our data, so doing it once up front leaks nothing. (The
    # TF-IDF version had to refit its vocabulary inside every fold.)
    whole = embed_passages([pieces(text)[0] for text in texts])
    scores = np.zeros(len(texts))
    for train_rows, test_rows in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(whole, y):
        model = build_classifier().fit(whole[train_rows], y[train_rows])
        scores[test_rows] = [highest_score(model, texts[row]) for row in test_rows]
    return scores


# Each message's pieces are embedded once, not once per fold and shuffle.
_embedded_pieces = cache(embed_pieces)


def highest_score(model: LogisticRegression, text: str) -> float:
    return float(model.predict_proba(_embedded_pieces(text))[:, 1].max())


def rules_predict(texts: pd.Series) -> pd.Series:
    return texts.apply(lambda text: 1 if check_emergency(text) else 0)


def choose_threshold(y_true: np.ndarray, scores: np.ndarray, recall_target: float) -> float:
    """The HIGHEST threshold that still catches at least `recall_target` of emergencies."""
    # SKLEARN (Hands-On ML ch. 3): precision_recall_curve tries EVERY possible
    # threshold (each distinct score) and returns 3 lined-up arrays:
    #     thresholds  [0.31,  0.35, ..., 0.45,  0.50, ...]
    #     recall      [1.00,  1.00, ..., 0.98,  0.97, ...]   (goes DOWN as threshold goes up)
    #     precision   [0.46,  0.51, ..., 0.66,  0.78, ...]   (mostly goes UP)
    # recall has ONE extra value at the end (recall 0, "flag nothing", no threshold),
    # so recall[:-1] (all but the last) lines up with thresholds one-to-one.
    # We don't need precision here, so `_` throws it away (PYTHON convention).
    _, recall, thresholds = precision_recall_curve(y_true, scores)

    # NUMPY: recall[:-1] >= target gives True/False per threshold; thresholds[mask]
    # keeps only the thresholds where it's True; .max() picks the highest.
    # WHY THE HIGHEST: every threshold in that list meets the recall goal, and a
    # HIGHER threshold flags fewer messages, so it has the fewest false alarms.
    meets_target = recall[:-1] >= recall_target
    return float(thresholds[meets_target].max())


def main() -> None:
    train = pd.read_csv(DATA_DIR / "emergency_messages.csv")
    challenge = pd.read_csv(DATA_DIR / "emergency_challenge.csv")
    y = train["label"]
    print(f"{len(train)} training messages: {int(y.sum())} emergencies, {int((y == 0).sum())} normal")

    # =========================================================================
    # Part 1: honest scores with CROSS-VALIDATION (Hands-On ML ch. 3)
    # =========================================================================
    # CONCEPT (why not just train/test split): with 150 rows, a 20% test set is
    # only 30 messages (~12 emergencies), so one lucky or unlucky split swings
    # recall a lot. Cross-validation uses EVERY message as test data exactly once.
    #
    # StratifiedKFold(5): cut the data into 5 parts (FOLDS). "Stratified" keeps the
    # emergency/normal ratio the same in every fold. shuffle + random_state=42:
    # shuffle the rows first, the same way every run, so results are reproducible.

    # cross_val_scores (above): for each of the 5 folds, train on the OTHER 4 folds and
    # predict this one. Result: a prediction for every message, each from a model
    # that NEVER saw that message during training.
    #
    # WHAT ACTUALLY HAPPENS (5 rounds, a brand-new model each round):
    #     Round 1: train on 120 msgs (48 emergencies) -> score the other 30 (12 emergencies)
    #     Round 2: train on a different 120           -> score a different 30
    #     ... Round 5. Each message lands in exactly ONE test fold -> 150 honest scores.
    # STRATIFIED = deal the messages out like CARDS: the 60 emergencies dealt evenly
    # (12 per fold), then the 90 normal (18 per fold). Every fold has the same 40%
    # mix as the full data. Plain KFold (shuffle and cut) gave [14, 14, 11, 12, 9]
    # emergencies per fold: uneven, so rounds aren't comparable. Worse, if emergencies
    # were RARE (say 5 in 150), a random cut could give a fold ZERO emergencies, and
    # that round couldn't measure recall at all. Stratifying prevents that.
    #
    # WHY BOTHER: scoring messages the model already SAW is like grading a student
    # on the homework answers they were given:
    #                                         saw it    never saw it (CV)
    #     "my dad's lips are turning blue"     0.67       0.57
    #     "is it normal to want to disappear"  0.56       0.41  <- caught vs MISSED!
    #     whole dataset                       98% recall, 100% precision  <- fake
    #                                         90% recall,  82% precision  <- honest
    # (The numbers in these examples are from M6's 150 messages and letter chunks.)
    #
    # M10 step 4b-4: one shuffle isn't enough. With M6's data, 10 different shuffles put the
    # 98% threshold where it gave anywhere from 23 to 36 false alarms. So: 10 shuffles, and
    # each message's score is the average of its 10 honest scores.
    texts = list(train["text"])
    scores = np.mean([cross_val_scores(texts, y.to_numpy(), seed) for seed in range(42, 52)], axis=0)

    rules_pred = rules_predict(train["text"])
    report("Rules alone (cross-validation data)", y, rules_pred)

    # =========================================================================
    # Part 1b (M6 step 3): CHOOSE THE THRESHOLD from the cross-validation scores
    # =========================================================================
    # CONCEPT: the classifier gives a SCORE (0..1); the threshold turns it into a
    # yes/no. 0.5 is just sklearn's default, not a decision anyone made for us.
    # Lower threshold -> flags more -> catches more emergencies (recall UP) but more
    # false alarms (precision DOWN). That's the ch. 3 PRECISION/RECALL TRADEOFF.
    #
    # One SCORE for the whole detector (rules OR classifier): if a rule fires, the
    # message is flagged no matter what, so we give it score 1.0; otherwise it's
    # the classifier's score. np.maximum picks the bigger number, row by row:
    #     rules 1, classifier 0.30 -> 1.00   (rule fired: always flagged)
    #     rules 0, classifier 0.57 -> 0.57   (up to the classifier)
    # Then "combined_scores >= t" is exactly "rule fired OR classifier score >= t".
    combined_scores = np.maximum(scores, rules_pred.to_numpy())
    labels = y.to_numpy()

    # WHY CROSS-VALIDATION SCORES (not the challenge set): see the GOLDEN RULE in
    # Part 2. HONEST CAVEAT: we pick the threshold AND report recall on the same CV
    # scores, so "98%" is a bit optimistic (we chose it to be >= 98%). The
    # challenge set, which played no part in choosing, is the independent check.
    threshold = choose_threshold(labels, combined_scores, RECALL_TARGET)

    # Show the tradeoff, so the choice is visible, not magic.
    n_emerg, n_normal = int(labels.sum()), int((labels == 0).sum())
    print("\n--- The tradeoff: rules OR classifier at different thresholds ---")
    for t in sorted({0.40, 0.45, 0.50, 0.55, 0.60, threshold}):
        flagged = combined_scores >= t
        caught = int((flagged & (labels == 1)).sum())
        false_alarms = int((flagged & (labels == 0)).sum())
        chosen = f"  <- chosen (recall target {RECALL_TARGET:.0%})" if t == threshold else ""
        print(f"  threshold {t:.3f}: caught {caught}/{n_emerg} ({caught / n_emerg:.0%} recall),"
              f" {false_alarms:>2}/{n_normal} false alarms ({caught / (caught + false_alarms):.0%} precision){chosen}")

    # NUMPY: scores >= threshold gives True/False per message (vectorized, like
    # pandas); .astype(int) turns True/False into 1/0.
    clf_pred = pd.Series((scores >= threshold).astype(int), index=train.index)
    # The final detector flags a message if EITHER flags it. | is row-by-row OR.
    combined_pred = rules_pred | clf_pred
    report(f"Rules OR classifier, threshold {threshold:.3f}  <- the real detector", y, combined_pred)

    # Error analysis: read the misses, with the classifier's score for each.
    train["score"] = scores
    misses = train[(y == 1) & (combined_pred == 0)]
    print(f"\n--- Still MISSED by rules OR classifier: {len(misses)} ---")
    for text, score in zip(misses["text"], misses["score"]):
        print(f"  score {score:.2f}  {text}")

    # =========================================================================
    # Part 2: the CHALLENGE SET, messages the model never trained on
    # =========================================================================
    # CONCEPT (CHALLENGE SET): a small set of HARD test messages, written separately
    # on purpose to catch the model's shortcuts. Exam analogy: cross-validation is
    # like practice questions from the textbook you studied (same writer, same habits),
    # while the challenge set is a surprise exam from a different teacher, full of
    # trick questions. Memorizing patterns passes the first one but not the second.
    #
    # HOW IT'S BUILT: in TWINS. Each emergency has a normal look-alike that shares
    # the scary words but isn't urgent:
    #     "my husband fell off a ladder and isn't moving"                     -> 1
    #     "my husband fell off a ladder last spring and the PT bills keep..." -> 0
    #     "I'm so dizzy I can't stand and my vision is going black"           -> 1
    #     "I feel dizzy just reading these bills lol"                         -> 0
    # Both styles are mixed too (emergencies as questions, normal messages as
    # statements), so neither "statement = emergency" nor "contains 'fell' =
    # emergency" can pass. Only understanding the URGENCY can.
    #
    # IT WORKS: the old v1 model (trained on the first 100 rows, with the shortcut)
    # flagged 5 of the 8 normal messages here (knee surgery, nebulizer, newborn
    # vaccines...: all statements). The fixed v2 model flags 1 of 8 ("dizzy ... lol").
    #
    # GOLDEN RULE: NEVER train or tune on it, only check. A check is only useful if
    # it's INDEPENDENT: the challenge set can warn us because we didn't shape the
    # model around it. Once we tweak things until it looks good, a good score just
    # means "we made it say good", not "the model got better", so it can't warn us
    # anymore. It becomes training data in disguise. Real example (we tried it):
    #   Challenge set: 1 false alarm, "I feel dizzy just reading these bills lol".
    #   Tempting patch: "if the message contains 'lol', it's not an emergency".
    #   Challenge set now: 8/8 caught, 0 false alarms. Looks PERFECT.
    #   New messages:  "lol I think I'm having a stroke, half my face is numb" -> MISSED
    #                  "lol idk if this is serious but I can't breathe and my
    #                   lips are blue"                                         -> MISSED
    # The patch fit 16 specific sentences and broke real emergencies, and the
    # challenge set CAN'T show it, because it was the thing we tuned on. (Same reason
    # we didn't write rules for the misses in step 2a.)
    # So: step 3 picks the threshold from cross-validation scores, and when the
    # challenge set does reveal a weakness, the fix goes into the TRAINING data
    # (more examples like it), and we write NEW challenge messages to check the fix.
    # SDET view: like edge-case tests written by someone other than the developer.
    #
    # CONCEPT (CV models vs the FINAL model): Part 1 trained 5 models, one per round.
    # Their only job was to MEASURE: give each message an honest score. Then they're
    # thrown away. Cross-validation doesn't test a model, it tests the RECIPE
    # (build_classifier: its settings).
    # Now we cook the recipe ONE more time with ALL the rows: more examples, a
    # slightly better model. THIS is the model we check on the challenge set and save.
    # Same recipe -> very similar models. One challenge message, scored by all 6:
    #     CV models 1-5 (129-130 rows each): 0.69, 0.63, 0.67, 0.70, 0.68
    #     final model   (all 162 rows):      0.70
    # Analogy: 5 practice bakes tell you the recipe works; then you bake the real
    # cake with all the ingredients. You serve the real cake, not the practice ones.
    final_model = build_classifier().fit(embed_passages([pieces(text)[0] for text in texts]), y)  # ALL rows

    # M10 step 4b-4: 60 newer messages, balanced for writing style (see the docstring).
    heldout = pd.read_csv(DATA_DIR / "emergency_heldout.csv")
    for name, messages in [("Challenge set", challenge), ("Held-out set (step 4b-4)", heldout)]:
        messages["score"] = [highest_score(final_model, text) for text in messages["text"]]
        flagged_rows = (messages["score"] >= threshold).astype(int)
        report(f"{name}: rules OR classifier, threshold {threshold:.3f}",
               messages["label"], rules_predict(messages["text"]) | flagged_rows)
        print(f"\n--- {name} scores (emergencies should be HIGH, normal LOW) ---")
        for text, score, label in messages.sort_values("score", ascending=False)[["text", "score", "label"]].itertuples(index=False):
            print(f"  {score:.2f}  {'EMERGENCY' if label else 'normal   '}  {text}")

    # =========================================================================
    # Part 3 (M6 step 3b): SAVE the model so the app can use it
    # =========================================================================
    # CONCEPT: cross-validation MEASURED how good this recipe is (5 models, each
    # trained on 4/5 of the rows). What we ship is final_model, trained on all rows
    # (more examples = a slightly better model), plus the threshold chosen above.
    # The model and its threshold are saved TOGETHER in one file: a threshold only
    # makes sense for the exact model it was tuned on, so they must never get mixed up.
    #
    # The extra fields are a tiny MODEL CARD, for audits and debugging later:
    # "which model flagged this, trained on what, with which library version?"
    # sklearn_version matters because a model saved by one sklearn version may not
    # load correctly in another (sklearn warns if they differ).
    bundle = {
        "classifier": final_model,
        "embedding_model": MODEL_NAME,  # the app refuses to start with a different one
        "threshold": threshold,
        "recall_target": RECALL_TARGET,
        "trained_rows": len(train),
        "sklearn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)  # create models/ if it doesn't exist yet
    # joblib.dump writes the Python object to a file (joblib.load reads it back).
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved model (threshold {threshold:.3f}) to {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

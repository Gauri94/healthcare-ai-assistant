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
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from app.safety import check_emergency
from scripts.eval_emergency_rules import report

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# The default cutoff: score >= 0.5 means "emergency". Step 3 tunes this for recall.
THRESHOLD = 0.5


def build_pipeline() -> Pipeline:
    """Text in, emergency probability out. Two steps chained together."""
    return Pipeline([
        # CONCEPT (TF-IDF): models need NUMBERS, not text. TfidfVectorizer turns each
        # message into a long row of numbers, one column per text piece it has seen.
        #   TF  (term frequency):  the piece appears in THIS message   -> higher
        #   IDF (inverse document frequency): the piece is rare across ALL messages -> higher
        # So "lips" or "breath" (rare, telling) weigh more than "my" or "the" (everywhere).
        #
        # OUTPUT: a TABLE of numbers, one ROW per message, one COLUMN per text piece.
        # Example with whole words, for "my dad's lips are turning blue":
        #     150 messages -> 150 rows x 421 columns (421 different words seen)
        #     this row: turning 0.49, blue 0.49, lips 0.45, dad 0.39, are 0.39, my 0.15
        #               and 415 zeros (all the words NOT in this message)
        # "my" gets only 0.15 because it's in almost every message (low IDF).
        # With our char chunks it's 150 x 4707, and this row has 86 non-zero numbers
        # ('urnin' 0.14 ... ' m' 0.04). Mostly zeros, so sklearn stores only the
        # non-zero ones (a SPARSE matrix) to save memory.
        #
        # analyzer="char_wb", ngram_range=(2, 5): the pieces are CHARACTER chunks of
        # 2 to 5 letters inside each word ("breath" -> "br", "bre", "brea", "reat", ...).
        # Why characters instead of whole words? "breathe", "breathing", "breath" and
        # the typo "cant breath" share most chunks, so the model links them. With 150
        # examples that matters: whole words reached 75% recall, char chunks 90%.
        # sublinear_tf=True: a word repeated 5 times doesn't count 5x as much.
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),

        # CONCEPT (LOGISTIC REGRESSION): learns one WEIGHT per column (positive =
        # pushes toward emergency, negative = toward normal). For a message it adds
        # up weight x value for every piece, then squashes the total into 0..1 with
        # the sigmoid function. That 0..1 number is the emergency PROBABILITY score.
        #
        # WORKED EXAMPLE (whole-word version), "my dad's lips are turning blue":
        #     start (intercept)                 +0.02
        #     lips    0.45 (tf-idf) x +0.35 (weight) = +0.16
        #     blue    0.49          x +0.21          = +0.10
        #     dad, turning, are, my  ...             = +0.35
        #     total score z                          = +0.63
        #     sigmoid(z) = 1 / (1 + e^-z)            =  0.65  -> P(emergency)
        # predict_proba returns [P(normal), P(emergency)] = [0.35, 0.65] -> >= 0.5, flagged.
        # Negative weights pull toward normal: "covered" learned -1.79, so
        # "Is a chest x-ray covered?" scores only 0.32 even though it says "chest".
        # Simple, fast, and you can inspect its weights (we did, and found the shortcut).
        #
        # class_weight="balanced": we have fewer emergencies (60) than normal (90).
        # Without this, the model leans toward the majority class. "balanced" makes
        # each emergency count more during training, so both classes matter equally.
        # max_iter=1000: give the training math enough steps to settle.
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    # CONCEPT (why a PIPELINE): TF-IDF must learn its vocabulary and IDF weights from
    # TRAINING messages only. If we fit it on all 150 messages and then cross-validate,
    # the test folds would have leaked into the vocabulary (DATA LEAKAGE): scores look
    # better than reality. Inside a Pipeline, every fit() refits BOTH steps on just the
    # training part, so cross-validation stays honest automatically.


def rules_predict(texts: pd.Series) -> pd.Series:
    return texts.apply(lambda text: 1 if check_emergency(text) else 0)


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
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # cross_val_predict: for each of the 5 folds, train on the OTHER 4 folds and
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
    # method="predict_proba" returns 2 columns per message: [P(normal), P(emergency)].
    # NUMPY: np.asarray(...) makes sure we hold a plain numpy array (sklearn's type
    # hints are loose). [:, 1] means "all rows, column 1": just P(emergency).
    # TYPING: Pylance's sklearn type hints say X must be "MatrixLike" (a numpy
    # array, DataFrame or sparse matrix), and a pandas Series isn't on that list.
    # At runtime sklearn happily takes a Series, but .to_numpy() hands over the same
    # 150 texts as a plain numpy array, which satisfies the type checker. Same result.
    proba = np.asarray(cross_val_predict(build_pipeline(), train["text"].to_numpy(), y, cv=cv, method="predict_proba"))
    scores = proba[:, 1]

    # NUMPY: scores >= THRESHOLD gives True/False per message (vectorized, like
    # pandas); .astype(int) turns True/False into 1/0.
    clf_pred = pd.Series((scores >= THRESHOLD).astype(int), index=train.index)
    rules_pred = rules_predict(train["text"])
    # The final detector flags a message if EITHER flags it. | is row-by-row OR.
    combined_pred = rules_pred | clf_pred

    report("Rules alone (cross-validation data)", y, rules_pred)
    report(f"Classifier alone (threshold {THRESHOLD})", y, clf_pred)
    report("Rules OR classifier  <- the real detector", y, combined_pred)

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
    final_model = build_pipeline().fit(train["text"], y)  # train on ALL 150 rows
    challenge["score"] = np.asarray(final_model.predict_proba(challenge["text"]))[:, 1]
    ch_pred = pd.Series((challenge["score"] >= THRESHOLD).astype(int), index=challenge.index)
    report("Challenge set: rules OR classifier", challenge["label"], rules_predict(challenge["text"]) | ch_pred)

    print("\n--- Challenge set scores (emergencies should be HIGH, normal LOW) ---")
    for text, score, label in challenge.sort_values("score", ascending=False)[["text", "score", "label"]].itertuples(index=False):
        print(f"  {score:.2f}  {'EMERGENCY' if label else 'normal   '}  {text}")

    # What the model relies on most. Character chunks are harder to read than words,
    # but you can still spot symptom fragments vs style fragments.
    # named_steps gives each pipeline step by the name we gave it in build_pipeline().
    tfidf: TfidfVectorizer = final_model.named_steps["tfidf"]
    clf: LogisticRegression = final_model.named_steps["clf"]
    names = tfidf.get_feature_names_out()
    weights = clf.coef_[0]  # one learned weight per text chunk
    top = names[np.argsort(weights)[-15:]][::-1]
    print(f"\nTop emergency chunks: {[str(t) for t in top]}")


if __name__ == "__main__":
    main()

"""M6 step 2a: MEASURE the emergency rules on labeled data. No ML yet.

Run from the project folder:   uv run python -m scripts.eval_emergency_rules

CONCEPT (why measure before building): in step 1 we TESTED the rules with
hand-picked examples (pass/fail). Now we MEASURE them on a labeled dataset and
get numbers: the confusion matrix, recall and precision from Hands-On ML ch. 3.
Those numbers tell us WHETHER we need a classifier, and later prove whether the
classifier actually helped. "Baseline first" is a habit interviewers look for.

CONCEPT (labels): data/emergency_messages.csv has one row per message:
    text      what the member typed
    label     the TRUE answer, written by a human: 1 = emergency, 0 = normal
    category  medical / self_harm / none (used later, not here)
A labeled dataset is what makes this SUPERVISED learning (ch. 1).

HONEST CAVEATS (good to say in an interview):
  - The data is synthetic and written by the same people who wrote the rules,
    so it's NOT representative of real members (ch. 1 "nonrepresentative data").
    Real messages have more typos, slang and other languages.
  - About 37% of rows are emergencies. In real traffic it's far less than 1%. RECALL
    doesn't depend on that ratio, but PRECISION does: with far more normal
    messages, the same rules produce more false alarms per real emergency. So
    precision measured here is OPTIMISTIC compared with production.
"""

from pathlib import Path

# PANDAS: the standard library for tables in Python. A DataFrame is a table
# (rows + named columns), like a spreadsheet in memory.
import pandas as pd

# SKLEARN: confusion_matrix counts TP, FP, FN, TN from y_true (the human labels)
# and y_pred (what the detector said). We compute the scores from those 4 counts
# ourselves, with the ch. 3 formulas, so you can see exactly where each comes from.
# (sklearn also has recall_score, precision_score, f1_score that do the same.)
from sklearn.metrics import confusion_matrix

from app.safety import check_emergency

DATA = Path(__file__).resolve().parent.parent / "data" / "emergency_messages.csv"


def _ratio(part: float, whole: float) -> float:
    """part / whole, or 0.0 when whole is 0. Example: a detector that flags NOTHING
    has precision = 0 / 0, which would crash; we report 0 (the lazy detector's case)."""
    return part / whole if whole else 0.0


def report(name: str, y_true: pd.Series, y_pred: pd.Series) -> None:
    """Print the confusion matrix and the scores for one detector."""
    # SKLEARN: confusion_matrix returns a 2x2 grid (a numpy array). With our rules:
    #
    #                   predicted 0   predicted 1
    #     true 0     [[  57 (TN),      3 (FP)  ],
    #     true 1      [  18 (FN),     22 (TP)  ]]
    #
    # Rows = the TRUE label, columns = what the detector SAID, both in sorted order
    # 0 then 1. CAREFUL: sklearn puts NORMAL (0) first, so TN is top-left. Many
    # textbooks and our printout below put emergencies first: same 4 numbers,
    # different arrangement.
    #
    # NUMPY: .ravel() flattens the grid row by row: [[57, 3], [18, 22]] -> [57, 3, 18, 22],
    # so the order is always TN, FP, FN, TP.
    # PYTHON: `tn, fp, fn, tp = [57, 3, 18, 22]` is UNPACKING: 4 values into 4 names,
    # in order (like `a, b = 1, 2`).
    #
    # labels=[0, 1] is a safety net: sklearn builds the grid from the labels it SEES
    # in y_true and y_pred. If neither contains a 1 (e.g. scoring only normal
    # messages and nothing flagged), it returns a 1x1 grid [[3]], and unpacking into
    # 4 names crashes. labels=[0, 1] forces a 2x2 grid every time.
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    # The ch. 3 formulas, straight from the 4 counts.
    recall = _ratio(tp, tp + fn)        # of real emergencies, how many caught?
    precision = _ratio(tp, tp + fp)     # of flagged messages, how many real?
    # F1 = the HARMONIC mean of precision and recall. Unlike a normal average, it's
    # dragged down by the weaker one: P=100%, R=0% gives F1=0, not 50%.
    f1 = _ratio(2 * precision * recall, precision + recall)
    accuracy = _ratio(tp + tn, tp + tn + fp + fn)

    print(f"\n=== {name} ===")
    print("                         says EMERGENCY   says NORMAL")
    print(f"  really emergency ({tp + fn:>3})   TP = {tp:<3}          FN = {fn:<3}  <- missed!")
    print(f"  really normal    ({tn + fp:>3})   FP = {fp:<3}          TN = {tn:<3}")
    print()
    print(f"  recall    = TP / (TP + FN) = {tp}/{tp + fn} = {recall:.0%}"
          "   <- of real emergencies, how many caught?")
    print(f"  precision = TP / (TP + FP) = {tp}/{tp + fp} = {precision:.0%}"
          "   <- of flagged messages, how many real?")
    print(f"  F1        = 2PR / (P + R) = {f1:.2f}"
          "      <- one number combining both")
    print(f"  accuracy  = (TP + TN) / all = {tp + tn}/{tp + tn + fp + fn} = {accuracy:.0%}"
          "   <- looks fine even when useless!")


def main() -> None:
    # PANDAS: read_csv loads the file into a DataFrame. It handles the quotes
    # around texts that contain commas.
    df = pd.read_csv(DATA)

    # PANDAS: df["label"] picks one COLUMN (a pandas Series).
    # value_counts() counts each distinct value: here, how many 0s and 1s.
    # Always check class balance first: it tells you whether accuracy can be trusted.
    print(f"{len(df)} labeled messages:")
    print(df["label"].value_counts().rename({1: "emergency (1)", 0: "normal (0)"}).to_string())

    # ---- Detector 1: the LAZY baseline from ch. 3 ("never-5" classifier) ----
    # Says "normal" (0) for every message without reading it.
    lazy_pred = pd.Series(0, index=df.index)
    report("Lazy detector: always says 'normal'", df["label"], lazy_pred)

    # ---- Detector 2: our step-1 RULES ----
    # PANDAS: .apply(fn) calls fn ONCE PER ROW of the column and collects the
    # answers; assigning to df["rules_pred"] saves them as a NEW COLUMN.
    # PYTHON: the lambda is a tiny unnamed function, the same as:
    #     def predict(text):
    #         return 1 if check_emergency(text) else 0   # match object -> 1, None -> 0
    # Afterwards every row has `label` (human's truth) next to `rules_pred` (what
    # the rules said). Comparing those two columns IS the evaluation.
    df["rules_pred"] = df["text"].apply(lambda text: 1 if check_emergency(text) else 0)
    report("Rules (app/safety.py)", df["label"], df["rules_pred"])

    # ---- The most useful part: LOOK AT THE MISTAKES ----
    # CONCEPT (error analysis): numbers say HOW MANY mistakes; reading them says
    # WHY, which tells you what to fix. Always read your misses.
    # WHY TWO CONDITIONS: each confusion-matrix cell = one TRUTH row AND one
    # PREDICTION column. label == 1 alone = all 40 emergencies (caught + missed);
    # rules_pred == 0 alone = all 75 "normal" answers (right + wrong). Only BOTH
    # together = the 18 misses (FN). False alarms (FP) = label 0 AND predicted 1.
    #
    # CONCEPT (VECTORIZATION): df["label"] is the WHOLE column (100 values), not
    # one row's value (that would be df["label"][4]). An operator on a whole column
    # runs on EVERY row and returns one answer per row, as a pandas Series.
    # df["label"] == 1 is the same as the loop [v == 1 for v in df["label"]],
    # but shorter and far faster (pandas loops in C via numpy, not in Python).
    #
    # PANDAS (filtering), in 3 steps:
    #   A. df["label"] == 1 gives ONE True/False PER ROW, not a single answer:
    #        [True, True, False, ...]    "is it really an emergency?"
    #   B. & combines two such lists ROW BY ROW: True only where BOTH are True.
    #        really emergency AND rules said normal  ->  a MISS
    #   C. df[that_list] keeps only the rows marked True.
    # GOTCHA 1: use & | ~ (not `and` `or` `not`). Python's `and` wants ONE True/False
    #   per side; a column has 100, so it raises "truth value ... is ambiguous".
    # GOTCHA 2: brackets around EACH condition. & runs before ==, so without them
    #   df["label"] == 1 & df["rules_pred"] == 0 is parsed as nonsense.
    # PYTHON: & is a BINARY operator (two operands: a & b). On ints it's BITWISE AND
    #   (6 & 3 == 2), which is why it has higher priority than ==. pandas OVERLOADS
    #   it (via the __and__ method) to mean row-by-row AND on True/False columns.
    misses = df[(df["label"] == 1) & (df["rules_pred"] == 0)]
    false_alarms = df[(df["label"] == 0) & (df["rules_pred"] == 1)]

    print(f"\n--- FALSE NEGATIVES: {len(misses)} real emergencies the rules MISSED (dangerous) ---")
    for text in misses["text"]:
        print(f"  - {text}")

    print(f"\n--- FALSE POSITIVES: {len(false_alarms)} normal messages flagged (annoying) ---")
    for text in false_alarms["text"]:
        rule = check_emergency(text)
        print(f"  - {text}   [rule: {rule.rule if rule else '?'}]")


if __name__ == "__main__":
    main()

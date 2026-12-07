"""
Follows on from clip_names_and_weight_test_best.py. Going from weight 0.2 to 0.3 cost 16 photos at
top 1 and gained 68 at top 3 and 80 at top 5 on the test photos, with the old names. This asks
whether those gaps are bigger than luck of the photos picked. It resamples the 21,100 test photos
with replacement 1000 times, picking the same photos for both weights each time, and reports the
middle 95% of the gap between them at top 1, top 3 and top 5. Nothing is tuned, the saved setup is
not changed, and only the classifier is trained, from the saved photo numbers.

Run it with:
    python3 src/clip_weight_bootstrap_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_bootstrap_best import N_RESAMPLES, bootstrap_accuracies, middle_range
from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_name_fix_totals_best import CUTOFFS
from clip_per_country import BEST_C
from clip_predict_best import blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_ranks_best import true_country_ranks
from clip_zero_shot import readable_name, text_features

LOW_WEIGHT = 0.2
HIGH_WEIGHT = 0.3


def correct_at(ranks, cutoff):
    """Photo by photo, whether the true country is at or above the given rank."""
    return np.asarray(ranks) <= cutoff


def gap_summary(correct_low, correct_high, n_resamples=N_RESAMPLES):
    """Resamples the photos and gives back (low end, high end, share of resamples where the high
    weight scored higher). The low and high ends are the middle 95% of the high weight's score
    minus the low weight's score, in percentage points."""
    acc_low, acc_high = bootstrap_accuracies([correct_low, correct_high], n_resamples)
    gap = acc_high - acc_low
    low, high = middle_range(gap)
    return low * 100, high * 100, float((gap > 0).mean())


if __name__ == "__main__":
    codes = sorted(p.name for p in (COUNTRY211_DIR / "test").iterdir() if p.is_dir())
    folder_name = f"{len(codes)}_countries"
    print(f"Loading CLIP ({CLIP_MODEL_L14}, frozen) for the country sentences...")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_L14, pretrained="openai")
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_L14)
    sentences = text_features(model, tokenizer, prompts_with_fixes(codes, NAME_FIXES, readable_name))

    data = {}
    for split in ("train", "test"):
        first = np.load(FEATURES_DIR_L14 / folder_name / f"{split}.npz")
        second = np.load(FEATURES_DIR_L14_DFN2B / folder_name / f"{split}.npz")
        data[split] = (join_features(first, second), first["labels"])
    X_train, y_train = data["train"]
    X_test, y_test = data["test"]

    print(f"Training the joined classifier (C={BEST_C})...")
    clf = LogisticRegression(C=BEST_C, max_iter=1000)
    clf.fit(X_train, y_train)
    ranks_low = true_country_ranks(blended_log_probs(clf, X_test, sentences, LOW_WEIGHT), y_test)
    ranks_high = true_country_ranks(blended_log_probs(clf, X_test, sentences, HIGH_WEIGHT), y_test)

    print(f"\nWeight {HIGH_WEIGHT} minus weight {LOW_WEIGHT}, old names, {len(y_test)} test photos resampled {N_RESAMPLES} times:")
    for cutoff in CUTOFFS:
        low_right, high_right = correct_at(ranks_low, cutoff), correct_at(ranks_high, cutoff)
        photos = int(high_right.sum()) - int(low_right.sum())
        low, high, share = gap_summary(low_right, high_right)
        print(f"  top {cutoff}: {photos:+d} photos, middle 95% of the gap {low:+.2f} to {high:+.2f} points, "
              f"{HIGH_WEIGHT} higher in {share:.1%} of the resamples")

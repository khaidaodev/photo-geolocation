"""
Follows on from clip_weight_bootstrap_best.py. That showed on the test photos that weight 0.3 was
clearly better than 0.2 at top 3 and top 5 and about the same at top 1, but 0.2 was picked on the
valid photos by top 1 only and 0.3 was only looked at on the test photos afterwards. This scores
both weights on the valid photos at top 1, top 3 and top 5, with the old names and the Kosovo fix,
and puts the same resampling range on each gap. The test photos are not used here, nothing is
tuned, and the saved setup is not changed.

Run it with:
    python3 src/clip_weight_valid_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_bootstrap_best import N_RESAMPLES
from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_name_fix_totals_best import CUTOFFS
from clip_per_country import BEST_C
from clip_predict_best import blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_ranks_best import true_country_ranks
from clip_weight_bootstrap_best import HIGH_WEIGHT, LOW_WEIGHT, correct_at, gap_summary
from clip_zero_shot import readable_name, text_features


def photos_right(low_right, high_right):
    """From two lists of right and wrong photos, gives (photos right with the low weight, photos
    right with the high weight, the high weight's count minus the low weight's)."""
    low, high = int(np.asarray(low_right).sum()), int(np.asarray(high_right).sum())
    return low, high, high - low


if __name__ == "__main__":
    codes = sorted(p.name for p in (COUNTRY211_DIR / "test").iterdir() if p.is_dir())
    folder_name = f"{len(codes)}_countries"
    print(f"Loading CLIP ({CLIP_MODEL_L14}, frozen) for the country sentences...")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_L14, pretrained="openai")
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_L14)
    sentences = text_features(model, tokenizer, prompts_with_fixes(codes, NAME_FIXES, readable_name))

    data = {}
    for split in ("train", "valid"):
        first = np.load(FEATURES_DIR_L14 / folder_name / f"{split}.npz")
        second = np.load(FEATURES_DIR_L14_DFN2B / folder_name / f"{split}.npz")
        data[split] = (join_features(first, second), first["labels"])
    X_train, y_train = data["train"]
    X_valid, y_valid = data["valid"]

    print(f"Training the joined classifier (C={BEST_C})...")
    clf = LogisticRegression(C=BEST_C, max_iter=1000)
    clf.fit(X_train, y_train)
    ranks_low = true_country_ranks(blended_log_probs(clf, X_valid, sentences, LOW_WEIGHT), y_valid)
    ranks_high = true_country_ranks(blended_log_probs(clf, X_valid, sentences, HIGH_WEIGHT), y_valid)

    print(f"\nValid photos, old names, weight {LOW_WEIGHT} against {HIGH_WEIGHT}, out of {len(y_valid)}, resampled {N_RESAMPLES} times:")
    for cutoff in CUTOFFS:
        low_right, high_right = correct_at(ranks_low, cutoff), correct_at(ranks_high, cutoff)
        low_count, high_count, difference = photos_right(low_right, high_right)
        low, high, share = gap_summary(low_right, high_right)
        print(f"  top {cutoff}: {low_count} at {LOW_WEIGHT}, {high_count} at {HIGH_WEIGHT}, {difference:+d} photos, "
              f"middle 95% of the gap {low:+.2f} to {high:+.2f} points, {HIGH_WEIGHT} higher in {share:.1%} of the resamples")

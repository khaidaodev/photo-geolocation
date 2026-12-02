"""
Follows on from odd_names_best.py. That listed 10 country names with a comma or bracket in them.
This gives those 10 countries plainer names, then scores the valid photos with the old sentences
and with the plain ones. The plain names are written below before any results, one try each, and
are not adjusted afterwards. The Kosovo fix is kept in both versions so only the 10 names differ.
Only the valid photos are used here, so the test photos stay unseen until the names are final.
The classifier is not retrained, because only the sentences change.

Run it with:
    python3 src/clip_plain_names_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_blend_by_country_best import country_changes
from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_name_fix_totals_best import CUTOFFS, photos_within
from clip_per_country import BEST_C
from clip_predict_best import blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_ranks_best import true_country_ranks
from clip_zero_shot import readable_name, text_features

PLAIN_NAMES = {
    "BQ": "Bonaire",
    "CD": "the Democratic Republic of the Congo",
    "FK": "the Falkland Islands",
    "MF": "Saint Martin",
    "PS": "Palestine",
    "SH": "Saint Helena",
    "SX": "Sint Maarten",
    "VA": "Vatican City",
    "VG": "the British Virgin Islands",
    "VI": "the US Virgin Islands",
}


def changed_countries(rows, codes, plain_names):
    """From country_changes rows, keeps only the countries that have a plain name and gives back
    (code, photos right before, photos right after, change), using each row's photo count."""
    kept = []
    for country, count, before, after, change in rows:
        if codes[country] in plain_names:
            kept.append((codes[country], round(before * count), round(after * count), change))
    return kept


if __name__ == "__main__":
    codes = sorted(p.name for p in (COUNTRY211_DIR / "test").iterdir() if p.is_dir())
    folder_name = f"{len(codes)}_countries"
    print(f"Loading CLIP ({CLIP_MODEL_L14}, frozen) for the country sentences...")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_L14, pretrained="openai")
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_L14)
    old_sentences = text_features(model, tokenizer, prompts_with_fixes(codes, NAME_FIXES, readable_name))
    plain_fixes = {**NAME_FIXES, **PLAIN_NAMES}
    new_sentences = text_features(model, tokenizer, prompts_with_fixes(codes, plain_fixes, readable_name))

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
    old_scores = blended_log_probs(clf, X_valid, old_sentences)
    new_scores = blended_log_probs(clf, X_valid, new_sentences)
    old_ranks = true_country_ranks(old_scores, y_valid)
    new_ranks = true_country_ranks(new_scores, y_valid)

    print(f"\n  Valid photos with the true country in the top N guesses, out of {len(y_valid)}:")
    for cutoff in CUTOFFS:
        before, after = photos_within(old_ranks, cutoff), photos_within(new_ranks, cutoff)
        print(f"  top {cutoff}: {before} before, {after} after, {after - before:+d}")

    rows = country_changes(y_valid, old_scores.argmax(axis=1), new_scores.argmax(axis=1))
    print("\n  The 10 renamed countries, valid photos right at top 1 (before to after):")
    for code, before, after, change in changed_countries(rows, codes, PLAIN_NAMES):
        print(f"  {code}: {PLAIN_NAMES[code]} - {before} to {after} ({change:+d})")
    others = [row for row in rows if codes[row[0]] not in PLAIN_NAMES and row[4] != 0]
    print(f"\n  Countries without a new name whose result still changed: {len(others)}")

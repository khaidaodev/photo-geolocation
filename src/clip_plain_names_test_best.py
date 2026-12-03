"""
Finishes the plain names check from clip_plain_names_best.py. That scored the 10 plain names on the
valid photos only. The names have not changed since I wrote them, so this scores the same old and
plain sentences once on the test photos, to see whether the valid result holds. The Kosovo fix is
kept in both versions and the classifier is not retrained.

Run it with:
    python3 src/clip_plain_names_test_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_blend_by_country_best import country_changes
from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_name_fix_totals_best import CUTOFFS, photos_within
from clip_per_country import BEST_C
from clip_plain_names_best import PLAIN_NAMES, changed_countries
from clip_predict_best import blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_ranks_best import true_country_ranks
from clip_zero_shot import readable_name, text_features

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
    for split in ("train", "test"):
        first = np.load(FEATURES_DIR_L14 / folder_name / f"{split}.npz")
        second = np.load(FEATURES_DIR_L14_DFN2B / folder_name / f"{split}.npz")
        data[split] = (join_features(first, second), first["labels"])
    X_train, y_train = data["train"]
    X_test, y_test = data["test"]

    print(f"Training the joined classifier (C={BEST_C})...")
    clf = LogisticRegression(C=BEST_C, max_iter=1000)
    clf.fit(X_train, y_train)
    old_scores = blended_log_probs(clf, X_test, old_sentences)
    new_scores = blended_log_probs(clf, X_test, new_sentences)
    old_ranks = true_country_ranks(old_scores, y_test)
    new_ranks = true_country_ranks(new_scores, y_test)

    print(f"\n  Test photos with the true country in the top N guesses, out of {len(y_test)}:")
    for cutoff in CUTOFFS:
        before, after = photos_within(old_ranks, cutoff), photos_within(new_ranks, cutoff)
        print(f"  top {cutoff}: {before} before, {after} after, {after - before:+d}")

    rows = country_changes(y_test, old_scores.argmax(axis=1), new_scores.argmax(axis=1))
    print("\n  The 10 renamed countries, test photos right at top 1 (before to after):")
    for code, before, after, change in changed_countries(rows, codes, PLAIN_NAMES):
        print(f"  {code}: {PLAIN_NAMES[code]} - {before} to {after} ({change:+d})")
    others = [row for row in rows if codes[row[0]] not in PLAIN_NAMES and row[4] != 0]
    print(f"\n  Countries without a new name whose result still changed: {len(others)}")

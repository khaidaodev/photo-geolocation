"""
Last check on the sentences. The best setup so far uses the old sentence names (with the Kosovo
fix) and a weight of 0.2. The valid photos gave a slightly different best, the 10 plain names with
a weight of 0.3, but only by a few photos. This scores both on the test photos once, side by side,
so the final numbers are written down. Nothing is changed in the saved setup, the classifier is
not retrained, and neither choice is tuned further.

Run it with:
    python3 src/clip_final_sentences_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_name_fix_totals_best import CUTOFFS, photos_within
from clip_per_country import BEST_C
from clip_plain_names_best import PLAIN_NAMES
from clip_predict_best import BLEND_WEIGHT, blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_ranks_best import true_country_ranks
from clip_zero_shot import readable_name, text_features

PLAIN_WEIGHT = 0.3  # the weight that scored best on valid with the plain names


def as_percent(count, total):
    """A count out of a total as a percentage with one decimal, like 43.5%."""
    return f"{count / total:.1%}"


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
    setups = [
        (f"old names, weight {BLEND_WEIGHT}", blended_log_probs(clf, X_test, old_sentences, BLEND_WEIGHT)),
        (f"plain names, weight {PLAIN_WEIGHT}", blended_log_probs(clf, X_test, new_sentences, PLAIN_WEIGHT)),
    ]

    print(f"\n  Test photos with the true country in the top N guesses, out of {len(y_test)}:")
    for name, scores in setups:
        ranks = true_country_ranks(scores, y_test)
        parts = [f"top {c}: {photos_within(ranks, c)} ({as_percent(photos_within(ranks, c), len(y_test))})" for c in CUTOFFS]
        print(f"  {name} - " + ", ".join(parts))

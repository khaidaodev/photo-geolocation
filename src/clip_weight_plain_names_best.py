"""
Re-checks the sentence weight with the final sentences. The 0.2 weight was picked on the valid
photos back when the sentences still had Kosovo as XK and the odd names. This tries every weight
from 0.0 to 1.0 in steps of 0.1 on the valid photos, with the Kosovo fix, once with the old names
and once with the 10 plain names, and counts the photos right at top 1. The test photos are not
used, and the classifier is not retrained.

Run it with:
    python3 src/clip_weight_plain_names_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_blend_l14 import WEIGHTS
from clip_joined_l14 import join_features
from clip_name_fix_best import NAME_FIXES, prompts_with_fixes
from clip_per_country import BEST_C
from clip_plain_names_best import PLAIN_NAMES
from clip_predict_best import BLEND_WEIGHT, blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_zero_shot import readable_name, text_features


def top1_photos(scores, labels):
    """How many photos have the highest score on the true country."""
    return int((np.asarray(scores).argmax(axis=1) == np.asarray(labels)).sum())


def best_weight(counts):
    """From a list of (weight, photos right), the weight with the most photos right. A tie goes to
    the smaller weight, because it is listed first."""
    best = counts[0]
    for weight, right in counts:
        if right > best[1]:
            best = (weight, right)
    return best[0]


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

    print(f"\n  Valid photos right at top 1, out of {len(y_valid)} (weight: old names, plain names):")
    old_counts, new_counts = [], []
    for weight in WEIGHTS:
        old = top1_photos(blended_log_probs(clf, X_valid, old_sentences, weight), y_valid)
        new = top1_photos(blended_log_probs(clf, X_valid, new_sentences, weight), y_valid)
        old_counts.append((weight, old))
        new_counts.append((weight, new))
        print(f"  {weight:.1f}: {old}, {new}")
    print(f"\n  Best weight with the old names: {best_weight(old_counts)}")
    print(f"  Best weight with the plain names: {best_weight(new_counts)}")
    print(f"  The weight in use so far: {BLEND_WEIGHT}")

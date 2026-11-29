"""
Follows on from clip_blend_by_country_best.py, where Kosovo came out as the biggest loser from
the sentences and was printed as XK. The name lookup (pycountry) has no entry for XK, so its
sentence was probably "a photo taken in XK". This lists every code that fell back to its code,
gives those countries a proper name, and re-scores the test photos to see what changes. The
classifier is not retrained, because only the sentences change.

Run it with:
    python3 src/clip_name_fix_best.py
"""

import numpy as np
import open_clip
from sklearn.linear_model import LogisticRegression

from clip_blend_by_country_best import country_changes
from clip_joined_l14 import join_features
from clip_per_country import BEST_C
from clip_predict_best import blended_log_probs
from clip_probe import COUNTRY211_DIR
from clip_probe_l14 import CLIP_MODEL_L14, FEATURES_DIR_L14
from clip_probe_l14_dfn2b import FEATURES_DIR_L14_DFN2B
from clip_zero_shot import PROMPT, build_prompts, readable_name, text_features

NAME_FIXES = {"XK": "Kosovo"}


def prompts_with_fixes(codes, fixes, name_of):
    """One sentence per code, in order, using the name in fixes where there is one and name_of(code)
    otherwise."""
    return [PROMPT.format(fixes.get(code, name_of(code))) for code in codes]


if __name__ == "__main__":
    codes = sorted(p.name for p in (COUNTRY211_DIR / "test").iterdir() if p.is_dir())
    folder_name = f"{len(codes)}_countries"
    fell_back = [code for code in codes if readable_name(code) == code]
    print(f"Codes whose name fell back to the code itself: {fell_back}")

    print(f"Loading CLIP ({CLIP_MODEL_L14}, frozen) for the country sentences...")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_L14, pretrained="openai")
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_L14)
    old_sentences = text_features(model, tokenizer, build_prompts(codes))
    new_sentences = text_features(model, tokenizer, prompts_with_fixes(codes, NAME_FIXES, readable_name))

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
    old_pred = blended_log_probs(clf, X_test, old_sentences).argmax(axis=1)
    new_pred = blended_log_probs(clf, X_test, new_sentences).argmax(axis=1)
    print(f"\n  Test top-1 with the old sentences: {(old_pred == y_test).mean():.1%}")
    print(f"  Test top-1 with the fixed sentences: {(new_pred == y_test).mean():.1%}")

    rows = country_changes(y_test, old_pred, new_pred)
    print(f"  Countries whose score changed: {sum(1 for row in rows if row[4] != 0)}")
    for country, count, before, after, change in rows:
        if codes[country] in NAME_FIXES:
            print(f"  {NAME_FIXES[codes[country]]}: {before:.0%} before, {after:.0%} after, {change:+d} photos")

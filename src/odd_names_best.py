"""
Lists the country names that still read oddly inside the sentence "a photo taken in {}", such as
"Virgin Islands, British" with its comma, and shows how each of those countries does on the valid
photos with the best setup. The Kosovo fix only covered a name that was missing; these names exist
but are awkward, so they might be hurting their sentences too. This only lists them and changes
nothing. Valid photos are used so the test photos stay unseen until a name change is chosen.

Run it with:
    python3 src/odd_names_best.py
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
from clip_zero_shot import build_prompts, readable_name, text_features


def is_odd_name(name):
    """True if the name has a comma or a bracket in it, which is how an official register writes
    a name that people would say in a different order, like 'Korea, Republic of'."""
    return "," in name or "(" in name


if __name__ == "__main__":
    codes = sorted(p.name for p in (COUNTRY211_DIR / "test").iterdir() if p.is_dir())
    folder_name = f"{len(codes)}_countries"
    odd = [code for code in codes if is_odd_name(readable_name(code))]
    print(f"Names with a comma or bracket: {len(odd)} of {len(codes)}")

    print(f"Loading CLIP ({CLIP_MODEL_L14}, frozen) for the country sentences...")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_L14, pretrained="openai")
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_L14)
    sentences = text_features(model, tokenizer, build_prompts(codes))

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
    predicted = blended_log_probs(clf, X_valid, sentences).argmax(axis=1)
    print(f"  Valid top-1 for all countries: {(predicted == y_valid).mean():.1%}")

    rows = {row[0]: row for row in country_changes(y_valid, predicted, predicted)}
    print("\n  Odd names, with the share of that country's valid photos guessed right:")
    for code in odd:
        country = codes.index(code)
        count, share = rows[country][1], rows[country][2]
        print(f"  {code}: {readable_name(code)} - {round(share * count)} of {count}")

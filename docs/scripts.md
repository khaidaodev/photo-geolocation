# What each script does

One line per file in `src/`, grouped by what it's for. Each script also says at the top what it
does and how to run it.

## Data and setup checks

- `data_loading.py`: downloads Country211 and loads the photos for each split.
- `check_requirements.py`: compares the pinned versions in `requirements.txt` with what is installed.
- `check_setup.py`: checks the packages import and the photos and saved photo numbers are in place.
- `check_split_overlap.py`: looks for byte for byte identical photos across train, valid and test.
- `check_balance.py`: counts the photos per country in each split.
- `continents.py`: groups the country codes into continents.
- `check_continents.py`: checks the continent table against the country folders on disk.
- `chance_baseline.py`: works out what random guessing would score.

## ResNet experiments (the first approach)

- `baseline_model.py`: frozen ResNet18 plus a logistic regression on 20 countries.
- `finetune_model.py`: fine-tunes a ResNet, saving the best version as it trains.
- `model_loading.py`: rebuilds the right ResNet shape for a saved model file.
- `top_k_accuracy.py`: scores the ResNet's top 1, top 3 and top 5 guesses.
- `confusion_matrix.py`: tests the saved ResNet on the test photos and lists the countries it mixes up.
- `predict.py`: guesses the country of one photo with the saved ResNet.

## CLIP probes (frozen CLIP plus a trained classifier)

- `clip_probe.py`: ViT-B-32, saves the photo numbers and trains the logistic regression.
- `clip_probe_b16.py`: the same with ViT-B-16.
- `clip_probe_l14.py`: the same with ViT-L-14 (OpenAI weights).
- `clip_probe_l14_dfn2b.py`: the same with the DFN-2B weights for ViT-L-14.
- `clip_probe_l14_laion2b.py`: the same with the LAION-2B weights for ViT-L-14.
- `clip_probe_l14_c_grid.py`: a finer search for the classifier's C value on ViT-L-14.
- `clip_classifiers_l14.py`: other simple classifiers on the ViT-L-14 photo numbers.
- `clip_training_size_l14.py`: ViT-L-14 accuracy with fewer training photos.
- `clip_confidence_l14.py`: whether the ViT-L-14 classifier's confidence can be trusted.
- `clip_calibrate_l14.py`: adjusts the ViT-L-14 classifier's confidence.
- `clip_per_country.py`: per-country scores for ViT-B-32.
- `clip_per_country_l14.py`: per-country scores for ViT-L-14 next to ViT-B-32.
- `clip_confusions.py`: where ViT-B-32's wrong guesses go.
- `clip_confusions_l14.py`: whether ViT-L-14 mixes up the same countries as ViT-B-32.

## Zero-shot sentences and joining

- `clip_zero_shot.py`: zero-shot ViT-B-32 with one sentence per country.
- `clip_zero_shot_b16.py`: zero-shot with ViT-B-16.
- `clip_zero_shot_l14.py`: zero-shot with ViT-L-14.
- `clip_zero_shot_wordings.py`: tries a few sentence wordings.
- `clip_blend_l14.py`: blends the ViT-L-14 classifier with the zero-shot sentences.
- `clip_joined_l14.py`: joins the OpenAI and DFN-2B ViT-L-14 photo numbers and trains on both.
- `clip_joined_l14_all.py`: joins the OpenAI, DFN-2B and LAION-2B photo numbers.
- `clip_joined_three.py`: joins ViT-B-16 with the two ViT-L-14 sets.
- `clip_blend_joined_l14.py`: blends the sentences into the joined classifier (the best setup).

## The best setup: using it

- `clip_predict.py`: guesses the country of one photo with the ViT-B-32 setup.
- `clip_predict_l14.py`: guesses the country of one photo with the ViT-L-14 setup.
- `clip_predict_best.py`: trains, saves and uses the best setup on one photo.

## The best setup: checking it

- `clip_per_country_best.py`: per-country scores.
- `clip_confusions_best.py`: where the wrong guesses go.
- `clip_bootstrap_best.py`: puts a range on the test score by resampling the test photos.
- `clip_calibrate_best.py`: how honest the confidence percentages are.
- `clip_coverage_best.py`: accuracy if it only answers when fairly sure.
- `clip_confident_mistakes_best.py`: the wrong guesses it was most sure of.
- `clip_training_size_best.py`: the test score with fewer training photos.
- `clip_continents_best.py`: how often it gets the continent right.
- `clip_continent_confusion_best.py`: where photos go when the continent is wrong.
- `clip_blend_by_continent_best.py`: whether the sentence blend helps every continent.
- `clip_blend_by_country_best.py`: which countries the sentence blend helps or hurts.
- `clip_knn_best.py`: a nearest-neighbours classifier on the same photo numbers.
- `clip_ranks_best.py`: where the true country lands in the full ranked list.
- `clip_valid_vs_test_best.py`: the valid score next to the test score.
- `check_repeatable.py`: trains the best setup twice to check it gives the same answers.
- `check_features_again.py`: makes some saved photo numbers again and compares them.

## The best setup: the country sentences

- `clip_name_fix_best.py`: gives Kosovo a name in its sentence (it showed as XK).
- `clip_name_fix_totals_best.py`: exact photo counts before and after the Kosovo fix.
- `odd_names_best.py`: lists the country names with a comma or bracket.
- `clip_plain_names_best.py`: plainer names for those 10 countries, on the valid photos.
- `clip_plain_names_test_best.py`: the same plain names once on the test photos.
- `clip_weight_plain_names_best.py`: the sentence weight checked again on the valid photos.
- `clip_final_sentences_best.py`: the two final sentence setups side by side on the test photos.
- `clip_names_and_weight_test_best.py`: the names and the weight changed one at a time.
- `clip_weight_bootstrap_best.py`: whether the weight gap is bigger than luck of the test photos.
- `clip_weight_valid_best.py`: the weight gap on the valid photos.

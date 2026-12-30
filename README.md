# Photo Geolocation

Guesses which country a photo was taken in, just from what's in the picture. No GPS metadata,
no filename hints, just pixels.

**Contents**

- [Why this problem](#why-this-problem)
- [Where it's at right now](#where-its-at-right-now)
- [Results so far](#results-so-far)
- [Try it on your own photo](#try-it-on-your-own-photo)
- [How to run this yourself](#how-to-run-this-yourself)
- [Testing and git](#testing-and-git)
- [Tools used](#tools-used)
- [Where the data's from](#where-the-datas-from)

## Why this problem

Basically what GeoGuessr is built on, road markings, plants, architecture, which side of the
road cars drive on, even power line poles, all give away roughly where a photo's from. It's a
really hard visual problem, way more subtle than "spot the object in the frame."

## Where it's at right now

The best I have is 43.5% top 1, 61.9% top 3 and 69.4% top 5 on the 21,100 untouched test photos,
across all 211 countries. Random guessing gets 0.5% for top 1 and 1.4% for top 3. It comes from
CLIP, a model OpenAI trained on photos paired with captions, kept frozen with no fine-tuning, and a
plain logistic regression on top. The setup joins the photo numbers from two versions of ViT-L-14
(OpenAI's and DFN-2B's) and mixes in the zero-shot country sentence scores at weight 0.2, which I
picked on the valid photos only.

The ResNets I fine-tuned first stopped at about 11.4% on 100 countries, however I changed the setup.
Swapping in frozen CLIP took the same 100 countries to 26.1% in 6 minutes 25 seconds, and all 211
countries to 25.9%. After that it was bigger CLIP models and joining them. Not every later
experiment helped (the LAION-2B weights scored lower and a third joined set added nothing), and I've
written those up in "Results so far" the same as the ones that worked.

| Setup | Countries | Top 1 | Top 3 | Top 5 |
|---|---|---|---|---|
| ResNet50, fine-tuned | 100 | 11.4% | 20.8% | 27.6% |
| ResNet101, fine-tuned | 100 | 11.3% | 20.9% | 27.7% |
| CLIP ViT-B-32, trained probe | 211 | 25.9% | 41.9% | 50.1% |
| CLIP ViT-B-16, trained probe | 211 | 31.4% | 48.5% | 57.0% |
| CLIP ViT-L-14 (OpenAI), no training | 211 | 29.5% | 48.3% | 57.2% |
| CLIP ViT-L-14 (OpenAI), trained probe | 211 | 40.4% | 58.6% | 66.9% |
| OpenAI and DFN-2B ViT-L-14 joined | 211 | 42.3% | 60.0% | 67.8% |
| Joined, plus sentence scores (best) | 211 | 43.5% | 61.9% | 69.4% |

The ResNets were only tested on 100 countries, so they aren't a like for like comparison with the
211-country CLIP rows. Everything is one run each. When I resampled the test photos, the best setup
beat OpenAI's ViT-L-14 alone by 2.6 to 3.5 points every time (see "Checking how much luck moves the
score" in "Results so far"). I haven't run that check on the smaller steps, joining on its own (1.9
points) or adding the sentences (1.2 points). Country211 was built by OpenAI to test CLIP, and the
CLIP weights I used were trained on web data, so I haven't ruled out some of the test photos being
in their training data.

**What the later checks found:** I did not change the saved setup after any of these checks. Giving
Kosovo a name in the sentences (it was showing as XK) moved 16 test photos at top 1, from 9,173 to
9,189, and the rounded score stayed at 43.5%. Giving 10 awkward country names plainer ones changed
top 1 by -1 photo on both the valid and the test photos, so I kept the old names. Raising the
sentence weight from 0.2 to 0.3 gained 68 photos at top 3 and 80 at top 5 on the test photos and
lost 16 at top 1, but on the valid photos only the top 5 gain showed up, and only just (+32), so I
kept 0.2. The Kosovo fix and the plain names are only used in those check scripts, not in the saved
setup. Each one is written up in 'Results so far' with the exact counts and run times.

Dataset is Country211, built by OpenAI to test CLIP: 63,300 geotagged Flickr photos, balanced across
211 countries (150 train / 50 valid / 100 test each), about 11GB total. The ResNet work started on
20 well known, visually distinct countries (see `STARTER_COUNTRIES` in `src/data_loading.py`) and
scaled up to 100. The CLIP work uses all 211.

## Results so far

**Baseline:** a frozen pretrained ResNet18 turns each photo into a 512-number summary, then a
logistic regression trained on top guesses the country. 10.6% validation accuracy, vs 5% for
random guessing (20 countries).

**Fine-tuning, attempt 1 (5 epochs, no augmentation):** unfroze the last ResNet block, trained
directly. 99.3% train accuracy, 13.0% valid, classic overfitting.

**Fine-tuning, attempt 2 (5 epochs, with augmentation):** added random crops, flips, colour
jitter to training photos. Train accuracy dropped to 73.3%, gap shrank, valid stayed at 13.9%.

**Fine-tuning, attempt 3 (15 epochs, with augmentation):** trained longer to see if it just
needed time. Valid plateaued around 12-13.6%, train climbed back past 99% by epoch 10, model
overfits regardless of augmentation given enough epochs.

**Fine-tuning, attempt 4 (15 epochs, learning rate lowered 10x to 1e-5):** train and valid
climbed together for the first time, no overfitting gap, but still rising at epoch 15, 13.9%
valid.

**Fine-tuning, attempt 5 (35 epochs, same lower learning rate):** best result was epoch 13,
13.7% valid, then valid drifted down while train kept climbing to 79.9%, confirming the lower
learning rate only delays overfitting rather than fixing it.

**Fine-tuning, attempt 6 (same setup, with early stopping, patience of 8):** training found its
own best point automatically, stopping at epoch 29. Best result yet, 14.2% valid at epoch 21.

**Fine-tuning, attempt 7 (layer3 and layer4 both unfrozen instead of just layer4, ResNet18):**
slightly worse, 14.0% valid at epoch 12, and it overfit sooner. Reverted to layer4-only.

**Fine-tuning, attempt 8 (ResNet50 instead of ResNet18, capped at 15 epochs as a first look):**
new best, 16.1% valid, still climbing steadily when the run hit its cap.

**Fine-tuning, attempt 9 (ResNet50, uncapped up to 35 epochs):** new best, 16.8% valid at epoch
31, but ran the full 35 epochs without early stopping ever triggering, so still not the true
ceiling.

**Fine-tuning, attempt 10 (ResNet50, cap raised to 60 epochs):** early stopping finally
triggered on its own, stopping at epoch 42 after 8 epochs with no improvement. Real best point:
epoch 34, 17.1% valid, the confirmed plateau for this setup. Took 5 hours 17 minutes on CPU.

**Fine-tuning, attempt 11 (ResNet50, layer3+layer4 both unfrozen, capped at 15 epochs as a
quick first look):** 16.5% valid at epoch 14, still climbing when the run hit its cap. Left
inconclusive at the time.

**Fine-tuning, attempt 12 (ResNet50, layer4-only, 20 epochs, with model saving added):** 16.7%
valid at epoch 17. Broadly consistent with the confirmed 17.1% ceiling from attempt 10. Best
model saved to `models/best_model.pt`.

**Final test-set result (20 countries):** ran the saved model against the untouched test
split, never used anywhere else in this project. 16.0% accuracy, close to the 16.7% validation
number from the same run. A confusion matrix surfaced the most common mistakes: Thailand
guessed as South Korea, Japan guessed as South Korea, Australia guessed as South Africa, India
and the US both sometimes guessed as South Africa, all regional visual overlap rather
than random error.

**Fine-tuning, attempt 13 (ResNet50, layer3+layer4 unfrozen, properly uncapped, up to 60
epochs):** settles attempt 11 for good. Early stopping triggered at epoch 32, best epoch 24,
17.0% valid, essentially tied with the confirmed 17.1% layer4-only ceiling. Left running
overnight since 5+ hours was too long to sit and wait for. Layer4-only stays the simpler choice
since it trains faster for the same result, no reason to unfreeze more of the network here.

The 20-country problem is fully solved and understood at this point: ResNet50, layer4-only,
around 17% valid, 16% on unseen test data.

**Fine-tuning, attempt 14 (scaling up to 50 countries, same confirmed 20-country setup, no
new hyperparameters guessed on top of a bigger dataset at the same time):** early stopping
triggered at epoch 31, best epoch 23, 13.0% valid. Down from the 17.1% ceiling on 20 countries,
but still 6.5x better than random guessing across 50 countries (2.0%). This is the expected,
sensible trade-off of a harder problem, not a broken setup, more countries to tell
apart means more ways to be wrong. Took 9 hours 30 minutes, nearly double the 20-country run,
matching the roughly 2.5x more training photos overall.

**Fine-tuning, attempt 15 (ResNet50, layer3+layer4 unfrozen, 50 countries):** re-tested the
layer3 question at the harder 50-country size, since a tie on an easier problem doesn't
automatically carry over to a bigger one. It did. Early stopping triggered at epoch 32, best
epoch 24, 13.0% valid, exactly the same as layer4-only. Took 12 hours 19 minutes, the longest
run so far, for no gain at all. Layer4-only stays the setup to use at both sizes.

**Final test-set result (50 countries):** ran the saved model (the one from attempt 15,
which tied layer4-only at 13.0%) against the untouched test split of 5,000 photos. 12.1%
accuracy, close to the 13.0% validation number, so the model isn't quietly overfit to the
validation photos. About 6x better than random guessing (2.0%). Took about 7 minutes. The most
common mistakes were Kenya guessed as South Africa (19 times) and South Africa guessed as Kenya
(12 times), Kenya guessed as Nigeria (10), China guessed as Vietnam (10) and Malaysia guessed as
Singapore (10). These are countries that look alike, neighbours or the same part of the world,
so the model is getting confused the way a person would rather than guessing blindly.

Same answer at 20 and at 50 countries: unfreezing more of the network doesn't help here, it
just makes training slower. The ceiling for this approach on 50 countries is about 13% valid,
12% on unseen test photos.

**Fine-tuning, attempt 16 (scaling up further to 75 countries, same confirmed setup):** early
stopping triggered at epoch 38, best epoch 30, 11.5% valid. Same trend again,
17.1% at 20 countries, 13.0% at 50, 11.5% at 75, each one an expected trade-off for a
harder problem. Still about 8.8x better than random guessing across 75 countries
(1.3%). Took 20 hours 53 minutes, the longest run yet.

**Final test-set result (75 countries):** ran the saved model against the untouched test
split of 7,500 photos. 11.7% accuracy, matching the 11.5% validation number closely, so the
model isn't quietly overfit to validation. Top-3 accuracy (the right country somewhere in the
3 guesses predict.py shows) was 21.8%, top-5 was 29.1%, both around 5-7x better than random
guessing (1.3% top-1, 4.0% top-3). The confusion matrix showed South Africa and Kenya still
confusing each other in both directions, plus Jordan mistaken for Saudi Arabia and Bangladesh
mistaken for India, both look-alike neighbouring pairs. China mistaken for Qatar was the one
pairing without an obvious explanation, so I've left it unexplained.

**Fine-tuning, attempt 17 (scaling up to 100 countries, same confirmed setup):** early stopping
triggered at epoch 37, best epoch 29, 11.5% valid, essentially flat against the 11.5% at 75
countries rather than continuing the earlier drop (17.1% at 20, 13.0% at 50, 11.5% at 75). Still
11.5x better than random guessing at this size (1.0%). Took 25 hours 51 minutes, the longest run
yet. Whether this is a real plateau for this exact setup, or just how these particular 25
added countries happened to land, isn't clear from one run, so I'm not going to
explain it away.

**Final test-set result (100 countries):** ran the saved model against the untouched test
split of 10,000 photos. 11.4% accuracy, close to the 11.5% validation number, so the plateau
seen at validation holds up on unseen photos too, not just a validation quirk. Top-3
accuracy was 20.8%, top-5 was 27.6%, both around 7x better than random guessing (1.0% top-1,
3.0% top-3). The confusion matrix showed Jordan still mistaken for Saudi Arabia (a repeat from
75 countries), plus new pairs: Ecuador and Costa Rica, South Africa and Tanzania, Croatia and
Greece, all neighbouring or visually similar regions. Nepal mistaken for Peru was the one
pairing without an obvious shared explanation, so I've left it unexplained.

**Project folder moved** from `~/Downloads/photo-geolocation` to
`~/Downloads/github projects/photo-geolocation`, part of organising all the GitHub projects
together. Caused a crash partway through the first ResNet101 attempt (training had saved photo
locations from the old folder, which stopped existing mid-run). Led directly to the autosave
feature below, so a repeat of this never costs hours of training again.

**Fine-tuning, attempt 18 (autosave added):** training now saves a full resume checkpoint after
every single epoch, not just the best one, model weights, optimizer state, and the accuracy
history so far. If a run gets interrupted (a crash, the Mac sleeping, the folder moving), it
picks back up from the last completed epoch instead of starting over from epoch 1. 2 new tests
cover the save and load logic directly, no real training needed to test it.

**Fine-tuning, attempt 19 (ResNet101 instead of ResNet50, 100 countries, same setup):** the
second go at this, after the first one crashed at epoch 15 when the project folder moved. Early
stopping triggered at epoch 36, best epoch 28, 11.8% valid, against 11.5% for ResNet50 at the
same size. That is a gap of 0.3 points from a single run each, small enough to be run-to-run
randomness (the photos get shuffled and augmented differently every time), so this does not
show the deeper model is any better. It did take 48 hours 54 minutes, nearly double the 25 hours
51 minutes ResNet50 needed, so the deeper model cost a lot more time and gave no clear gain.

**Final test-set result (100 countries, ResNet101):** ran the saved ResNet101 model
against the untouched test split of 10,000 photos. 11.3% accuracy, a tie with ResNet50's 11.4%
on the same photos, and 0.5 points under its 11.8% valid score, so it isn't quietly tuned to
the validation photos. Top-3 accuracy was 20.9% and top-5 was 27.7% (ResNet50 got 20.8% and
27.6%), about 7x better than random guessing at top-3 (3.0%). The confusion matrix showed
Jordan guessed as Saudi Arabia 14 times, Ecuador guessed as Costa Rica 11 times, Uganda guessed
as Ghana 10 times, Bahamas guessed as Barbados 9 times and Switzerland guessed as Austria 9
times. Jordan and Saudi Arabia, and Ecuador and Costa Rica, were also ResNet50's top two
mix-ups, so two different networks get tripped up by the same look-alike pairs. The scripts
now work out which ResNet a saved model needs, so they load either one. The confusion matrix
took 46 minutes 1 second and the top-3 numbers 29 minutes 36 seconds, against 18 minutes 41
seconds and 17 minutes 25 seconds for ResNet50.

The picture is the same at 75 and 100 countries, and with ResNet50 and ResNet101: about 11.5%
valid and 11.3 to 11.4% on the test split. A bigger ResNet isn't what's holding it back.

**CLIP as a different starting point (100 countries):** every model so far started from a
ResNet, which learned by sorting about a million photos into 1,000 labelled boxes. CLIP was
trained on hundreds of millions of photos paired with captions, and captions often say where a
photo was taken, so I tried it instead. CLIP stays completely frozen, no fine-tuning at all.
Every photo goes through it once, the 512 numbers it gives back are saved, and a plain logistic
regression on top guesses the country. The regularisation strength C was picked on the valid
split (C=1 gave 24.9%, C=10 gave 26.6%, C=100 gave 23.5%) and the test split was only used once,
at the end. Result on the 10,000 untouched test photos: 26.1% accuracy, against 11.4% for
ResNet50 and 11.3% for ResNet101, and about 26x better than random guessing (1.0%). Top-3 was
42.8% and top-5 was 51.8%, against 20.8% to 20.9% and 27.6% to 27.7% for the two ResNets. The
whole thing took 6 minutes 25 seconds, against 25 hours 51 minutes and 48 hours 54 minutes of
training for the two ResNets.

This is one run of each, but the gap is far bigger than the 0.3 point difference between the
two ResNets. It doesn't tell me why CLIP wins. The captions, the amount of training data, or
CLIP being a different kind of network could each be the reason. I also haven't checked
whether any of these photos were in CLIP's own training data, and Country211 was built by
OpenAI to test CLIP, so that's worth keeping in mind.

**CLIP on all 211 countries:** same setup as the 100-country run and no code changes, I just
unpacked the other 111 country folders from the archive I already had. That's 31,650 train
photos, 10,550 valid and 21,100 test. C=10 won again on the valid split (C=1 gave 22.5%, C=10
gave 26.9%, C=100 gave 24.1%). Result on the 21,100 untouched test photos: 25.9% accuracy,
41.9% top-3 and 50.1% top-5. Random guessing across 211 countries gets 0.5% for top 1 and 1.4%
for top 3, so that's about 55x and 29x better.

Going from 100 countries to 211 barely moved CLIP. Its test accuracy went from 26.1% to 25.9%,
its top-5 from 51.8% to 50.1%, and its valid score from 26.6% to 26.9%. The ResNets' valid
scores fell as countries were added, 17.1% at 20 countries, 13.0% at 50 and 11.5% at 75, then
stayed flat at 11.5% at 100. I only ran CLIP at 100 and 211, so two points aren't a trend. The
ResNets were never run at 211, so it isn't a like for like comparison, but CLIP on the harder
211-country problem still beats both ResNets on the 100-country one (11.4% and 11.3%). The test
score is 1.0 point under the valid score, which is normal because the valid score is the best of
three tries. One run, and it took 14 minutes 32 seconds for all 63,300 photos.

**Zero-shot CLIP, with no training at all (211 countries):** CLIP has two halves that were
trained together, one that turns a photo into 512 numbers and one that turns a sentence into 512
numbers, so a photo and a caption that fits it end up with similar numbers. I wrote one sentence
per country, 'a photo taken in Japan' and so on, turned each one into numbers with the text
half, and for every photo picked the country whose sentence sat closest. The photo numbers are
the ones saved from the 211-country run, so no photos were processed again and nothing was
trained. I chose the wording before running it and didn't change it afterwards. Result on the
21,100 untouched test photos: 16.3% top 1, 30.6% top 3 and 39.0% top 5, against 0.5% and 1.4%
for random guessing, so about 34x and 21x better. The whole run took 7.7 seconds.

Compared with the trained version at 25.9%, my 31,650 training photos added about 9.6 points,
and CLIP already had about 63% of the final score from its own training. It also beats the two
ResNets (11.4% and 11.3%), though those were tested on 100 countries, not 211, so it isn't a
like for like comparison.

A few things to keep in mind. The country names come from pycountry, and a few read oddly as a
sentence, like 'Virgin Islands, British' and 'Holy See (Vatican City State)'. I haven't measured
how much that costs. Country211 was built by OpenAI to test CLIP, and zero-shot is the way they
test it, and I haven't checked whether any of these photos were in CLIP's own training data.

**How the 25.9% is spread across the 211 countries:** an average can hide a lot, so I worked
out CLIP's accuracy for each country on its own. The classifier wasn't saved from the earlier
run, so I trained it again from the saved photo numbers with the same C (10), and the overall
test accuracy came out at 25.9% again, which is the check that nothing was wired wrong. Each
country has 100 test photos, so each score is a fraction out of 100.

The score is spread out, not carried by a few easy countries. The middle country scored 22%, no
country scored exactly 0%, 16 of the 211 scored 50% or more and 18 scored under 10%, which
leaves 177 in between. Even the lowest, at 4%, is about 8x random guessing (0.5%).

Best 10: Panama 79%, Jordan 61%, Greenland 60%, Faroe Islands 59%, Antarctica 57%, North Korea
57%, San Marino 57%, Bhutan 56%, Liechtenstein 56%, South Georgia and the South Sandwich Islands
55%. Worst 10: Austria 4%, Chile 4%, Germany 4%, Colombia 5%, Mozambique 5%, Poland 5%, Romania
5%, Tanzania 6%, Bulgaria 7%, Ghana 7%.

My reading is that the best ones are mostly small or remote places with a distinctive look, and
the worst are mostly bigger countries with look-alike neighbours. That's a guess from the lists,
I haven't looked at any photos. Because each country only has 100 test photos, a score can move
by several points on a different 100, so the pattern is more trustworthy than the exact order
of two close countries (Austria, Chile and Germany at 4% can't be told apart from Colombia at
5%). A few of the 211 are territories, not countries, like Antarctica, Greenland and the Faroe
Islands. It took 9.4 seconds.

**Where CLIP's wrong guesses go (211 countries):** the per-country scores showed which countries
do badly, but not what their photos get guessed as, so I looked at that. Same setup as before:
the classifier trained again from the saved photo numbers (C=10), and the overall test accuracy
came out at 25.9% again. Each country has 100 test photos, so a count of 3 or 4 is weak
evidence and a count of 20 is not.

The 15 most common mix-ups are mostly twins or places in the same area: Jersey guessed as
Guernsey (21 times), Namibia as Botswana (19), South Georgia and the South Sandwich Islands as
the Falkland Islands (17) and the Falklands back as South Georgia (15), Svalbard and Jan Mayen
as Greenland (16), the British Virgin Islands as the US Virgin Islands (16), Burkina Faso as
Mali (13), India as Bangladesh (13), Afghanistan as Tajikistan (12), Bhutan as Nepal (12),
Botswana as Namibia (12), Switzerland as Liechtenstein (12), Italy as the Holy See (12), Kenya
as Botswana (12) and Kyrgyzstan as Tajikistan (12). Kenya as Botswana is the one that doesn't
fit the neighbour idea, those two don't share a border.

For the low scorers, the photos mostly went to small or nearby countries. Austria (4 of 100
right) went to Liechtenstein (8), Andorra (7) and Slovenia (6). Germany (4 right) went to
Liechtenstein (7), Luxembourg (7) and the Netherlands (7). Poland (5 right) went to Czechia (6),
Slovakia (5) and the Åland Islands (4). Romania (5 right) went to Belarus (5), Andorra (4) and
Slovakia (4). Bulgaria (7 right) went to Andorra (6), Albania (5) and Belarus (4). Chile (4
right) went to Mexico (5), Argentina (3) and Poland (3). Colombia (5 right) went to Mexico (4),
Costa Rica (3) and Guatemala (3).

So my guess from the last section held up for most of them, the mistakes are mostly look-alike
neighbours. Some have no obvious reason, like Andorra showing up for Austria, Romania and
Bulgaria, and Mexico showing up for Chile and Colombia, and I haven't looked at the photos to
find out why. It could be that the small countries pick up a lot of loose guesses, but I
haven't tested that. It took 8.1 seconds.

**Guessing a photo with CLIP:** clip_predict.py is the CLIP version of predict.py. I run it
once with `train`, which trains the classifier again from the saved photo numbers (C=10) and
saves it to models/clip_classifier.joblib. That folder is git-ignored, like the other model
files. The test accuracy it prints for the saved classifier is 25.9% on all 211 countries, the
same as clip_probe.py, so the saved one is the right one. After that I give it a photo and it
prints the top 3 guesses.

I tried it on a photo I saved as japan.png: Japan 98.1%, South Korea 1.4%, Taiwan 0.2%. That is
one photo, so it's a demo and not a score. The 25.9% is the real number.

**Does the wording of the zero-shot sentence matter?** I picked "a photo taken in {}" up front
and never tuned it, so I tried five wordings and an average of all five, still with no training
and still on the ViT-B-32 numbers. I picked the best one on the valid photos and only then looked
at the test photos, once. On valid: "a photo taken in {}" 17.1%, "a photo of {}" 15.9%, "a photo
from {}" 17.1%, "a photo of a place in {}" 16.5%, the bare country name 14.9%, and all five
averaged 17.1%. Three tied at the top and the script picked the averaged one.

On the test photos the averaged wordings got 16.5% top 1, 30.8% top 3 and 39.3% top 5. The original
wording got 16.3%, 30.6% and 39.0%. That is 0.2 points better at top 1 and top 3 and 0.3 at top 5. I
hadn't measured how much luck moves a score when I ran this, so I'm not calling this an improvement.
The wording doesn't seem to matter much, and the only one that did clearly worse on valid was the
bare country name. It took 19.0 seconds.

**A bigger CLIP model (ViT-B-16):** every CLIP number up to here used the smallest model, ViT-B-32.
clip_probe_b16.py is the same probe with ViT-B-16 swapped in and nothing else changed: same 31,650
training photos, same C values, C picked on the valid photos only, and the test photos read once at
the end. Its photo numbers go in their own folder, results/clip_features_vit_b16, so the ViT-B-32
ones are left alone.

On valid it got 32.2%. On the test photos it got 31.4% top 1, 48.5% top 3 and 57.0% top 5, against
25.9%, 41.9% and 50.1% for ViT-B-32. That is 5.5 points better at top 1, 6.6 at top 3 and 6.9 at top
5, and the model size is the only thing that changed. It took 1 hour 8 minutes 16 seconds.

**An even bigger model (ViT-L-14):** clip_probe_l14.py is the same probe again with OpenAI's
ViT-L-14 swapped in, so the model is the only thing that changed. Its photo numbers go in
results/clip_features_vit_l14.

On valid it got 41.1%. On the test photos it got 40.4% top 1, 58.6% top 3 and 66.9% top 5. That is
9.0 points better than ViT-B-16 at top 1 (10.1 at top 3 and 9.9 at top 5) and 14.5 points better
than ViT-B-32 (16.7 and 16.8). The gain didn't level off going from ViT-B-16 to ViT-L-14. It took 3
hours 19 minutes 56 seconds.

**The same bigger models with no training (zero-shot):** clip_zero_shot_b16.py and
clip_zero_shot_l14.py are the zero-shot script again with ViT-B-16 and ViT-L-14 swapped in. Same
sentence, "a photo taken in {}", and no training photos used at all.

ViT-B-16 got 20.9% top 1, 36.7% top 3 and 45.6% top 5, and took 8.5 seconds. ViT-L-14 got 29.5%,
48.3% and 57.2%, and took 14.3 seconds. ViT-B-32 got 16.3%, 30.6% and 39.0%, so ViT-L-14 is 13.2
points better at top 1 without seeing a single training photo.

Next to the trained scores, training added 9.6 points at top 1 for ViT-B-32 (16.3% to 25.9%), 10.5
for ViT-B-16 (20.9% to 31.4%) and 10.9 for ViT-L-14 (29.5% to 40.4%). So it adds roughly 10 points
whichever model it sits on. Of the 14.5 points ViT-L-14 gains over ViT-B-32 once trained, 13.2 were
already there with no training.

**Country by country with ViT-L-14:** clip_per_country_l14.py is the same per-country breakdown as
before, done with ViT-L-14's photo numbers. Each country has 100 test photos, so each score is a
fraction out of 100.

The middle country went from 22% with ViT-B-32 to 38%. The number of countries scoring 50% or more
went from 16 to 54, and the number under 10% went from 18 to 0. ViT-L-14 did better on 207 of the
211 countries, the same on 2 and worse on 2. It took 13.0 seconds.

So the gain is spread across almost every country, not carried by a few. A single country can move
by several points on a different 100 photos, but 207 out of 211 is hard to put down to luck.

**Where ViT-L-14's wrong guesses go:** clip_confusions_l14.py takes the 15 most common mix-ups from
the ViT-B-32 check and counts how often ViT-L-14 makes each one. ViT-L-14 made fewer of them in 11
of the 15. In the other 4 it made the same number or more. It took 18.2 seconds.

**Guessing a photo with ViT-L-14:** clip_predict_l14.py is clip_predict.py with ViT-L-14. I run it
once with `train`, which trains the classifier from the saved photo numbers and saves it to
models/clip_classifier_l14.joblib. That file is git-ignored, like the other model files. After that
I give it a photo and it prints the top 3 guesses.

On the same japan.png photo as before it gave Japan 92.5%, South Korea 4.0% and Hong Kong 0.6%,
against Japan 98.1%, South Korea 1.4% and Taiwan 0.2% from ViT-B-32. That is one photo, so it's a
demo and not a score. The 40.4% is the real number.

**Mixing the classifier with the country sentences (ViT-L-14):** clip_blend_l14.py mixes the trained
classifier's guesses with the country-sentence guesses, with a weight for how much the sentences
count. I picked the weight, 0.2, on the valid photos only and read the test photos once.

The blend got 41.2% top 1, 59.9% top 3 and 68.0% top 5, against 40.4%, 58.6% and 66.9% for the
classifier alone. That is 0.8, 1.3 and 1.1 points better. I hadn't measured how much luck moves a
score when I ran this, so I'm treating it as a small gain, not a big one. It took 19.1 seconds.

**Is C=10 the right setting for ViT-L-14?** clip_probe_l14_c_grid.py tries C = 3, 5, 10, 20 and 30
on ViT-L-14's photo numbers. The original probe only tried 1, 10 and 100. On valid, C=3 got 40.5%,
C=5 got 40.9%, C=10 got 41.1%, C=20 got 40.1% and C=30 got 39.7%. So 10 is still the best, and the
score falls away on both sides, but only a little close to 10 (C=5 is 0.2 points lower), so the
setting isn't touchy. On the test photos C=10 gave 40.4% again, the same as before. It took 29.8
seconds.

**Can ViT-L-14's confidence be trusted?** When the classifier says 80%, is it right about 80% of the
time? clip_confidence_l14.py sorts the test photos into 10 bands by how confident ViT-L-14 was in
its top guess, then compares what it said with how often it was right in each band.

It was under-confident, meaning it was right more often than it claimed, not less.

**Fixing ViT-L-14's confidence (temperature scaling):** clip_calibrate_l14.py rescales the
classifier's probabilities with one number, called the temperature, to see if the confidence can be
made to match how often it's right. I picked the temperature, 0.9, on the valid photos only and read
the test photos once.

The average gap between what it said and how often it was right went from 5.3% to 2.3%. Top-1
accuracy didn't change, which is expected because rescaling doesn't change which country is on top.
It took 9.6 seconds.

**Does the number of training photos matter (ViT-L-14)?** clip_training_size_l14.py trains the
classifier on a share of the training photos, the same share from every country, and scores it on
the test photos. With 10% of the training photos it got 26.8% top 1, with 25% it got 33.1%, with 50%
it got 36.9% and with all of them it got 40.4%. Each share is one random pick with a fixed seed, so
the small ones can wobble a little. It took 15.4 seconds.

The curve hasn't flattened: going from half the photos to all of them still added 3.5 points. With
only 10% of the photos, ViT-L-14 already scored slightly higher than ViT-B-32 trained on all of them
(26.8% against 25.9%).

**Is logistic regression the right classifier (ViT-L-14)?** clip_classifiers_l14.py tries two
simpler ways of guessing the country from ViT-L-14's photo numbers. Nearest centroid averages each
country's training photos into one point and picks the country whose point is closest. Nearest
neighbours lets the k closest training photos vote. I picked k on the valid photos only and it ended
up as k=1, so the single closest photo decides. On the test photos, logistic regression got 40.4%
top 1, nearest neighbours 30.2% and nearest centroid 28.8%. It took 32.0 seconds.

So logistic regression is clearly the better choice, by 10 points or more.

**A different ViT-L-14 (DFN-2B weights):** clip_probe_l14_dfn2b.py is the same probe with the DFN-2B
version of ViT-L-14 in place of OpenAI's. It's the same size of model trained on different data, so
only the weights changed. Its photo numbers go in results/clip_features_vit_l14_dfn2b.

On valid it got 37.0%. On the test photos it got 36.7% top 1, 53.7% top 3 and 61.5% top 5. OpenAI's
ViT-L-14 got 40.4%, 58.6% and 66.9%, so DFN-2B was 3.7, 4.9 and 5.4 points worse. It took 3 hours 44
minutes 40 seconds.

DFN-2B was trained on web data, so some of the Country211 test photos could be in its training data.
I haven't checked, the same as for OpenAI's CLIP.

**A third ViT-L-14 (LAION-2B weights):** clip_probe_l14_laion2b.py is the same probe with the
LAION-2B version of ViT-L-14. Again only the weights changed. Its photo numbers go in
results/clip_features_vit_l14_laion2b.

On valid it got 35.5%. On the test photos it got 35.2% top 1, 52.1% top 3 and 60.0% top 5. That is
5.2, 6.5 and 6.9 points worse than OpenAI's ViT-L-14, and 1.5, 1.6 and 1.5 points worse than DFN-2B.
It took 4 hours 32 minutes 13 seconds.

So of the three sets of ViT-L-14 weights, OpenAI's is the best on this task by a clear margin, and
they are not interchangeable. LAION-2B was also trained on web data, so I haven't ruled out overlap
with the Country211 test photos there either.

**Joining two sets of ViT-L-14 photo numbers:** clip_joined_l14.py sticks the OpenAI and DFN-2B
photo numbers for each photo side by side and trains one classifier on the joined list. The idea is
that two different sets of weights might notice different things.

On the test photos it got 42.3% top 1, 60.0% top 3 and 67.8% top 5. OpenAI's alone got 40.4%, 58.6%
and 66.9%, so joining added 1.9, 1.4 and 0.9 points. Against DFN-2B alone (36.7%, 53.7% and 61.5%)
it is 5.6, 6.3 and 6.3 points better. It took 41.2 seconds.

That is more than the 0.8 points the country-sentence blend added at top 1.

**Joining a third set (ViT-B-16 as well):** clip_joined_three.py joins the ViT-B-16 photo numbers
onto the OpenAI and DFN-2B ViT-L-14 ones and trains one classifier on all three.

On the test photos it got 42.0% top 1, 59.6% top 3 and 67.7% top 5. That is 0.3, 0.4 and 0.1 points
lower than the two-set join (42.3%, 60.0% and 67.8%), and 1.6, 1.0 and 0.8 points better than
OpenAI's ViT-L-14 alone. I hadn't measured how much luck moves a score when I ran this, so I'm
treating the third set as neither helping nor clearly hurting. It took 45.6 seconds.

**Joining the LAION-2B numbers too:** clip_joined_l14_all.py tries two more joins of the ViT-L-14
photo numbers. One is OpenAI with LAION-2B, the other is all three ViT-L-14 sets together.

OpenAI with LAION-2B got 41.2% top 1, 59.1% top 3 and 66.7% top 5. That is 0.8 and 0.5 points better
than OpenAI alone at top 1 and top 3, 0.2 worse at top 5, and 1.1, 0.9 and 1.1 points below the
OpenAI and DFN-2B join (42.3%, 60.0% and 67.8%). All three sets got 42.1% top 1, 60.1% top 3 and
67.5% top 5, which is 0.2 below, 0.1 above and 0.3 below that same join. I hadn't measured how much
luck moves a score when I ran this, so I'm treating the LAION-2B numbers as not adding anything to
the OpenAI and DFN-2B join. Both script checks matched the earlier runs (42.3% and 35.2%), and the
whole script took 1 minute 25 seconds.

**Blending the sentences into the join:** clip_blend_joined_l14.py does the same blend as before,
but on top of the classifier trained on the OpenAI and DFN-2B photo numbers joined together. The
sentences are still "a photo taken in {}", scored with the OpenAI ViT-L-14 numbers. The weight on
the sentence scores was picked on the valid photos only.

On the valid photos the weights scored 43.3% at 0.0, 43.9% at 0.1, 44.5% at 0.2 and 44.4% at 0.3, so
0.2 was used. On the test photos that gave 43.5% top 1, 61.9% top 3 and 69.4% top 5. That is 1.2,
1.9 and 1.6 points better than the join alone (42.3%, 60.0% and 67.8%), and 3.1, 3.3 and 2.5 points
better than OpenAI's ViT-L-14 alone. It is the best result so far. It took 23.4 seconds.

**Guessing a photo with the best setup:** clip_predict_best.py runs one photo through both ViT-L-14
models (OpenAI and DFN-2B), joins the two sets of numbers, scores them with the joined classifier
and blends in the sentence scores at weight 0.2. Run it with `train` once to save the classifier,
then give it a photo. It saves under its own name in models/, so the earlier classifiers are left
alone.

On the same japan.png photo as before it gave Japan 95.7%, South Korea 2.1% and China 0.5%, against
Japan 92.5% for ViT-L-14 alone and 98.1% for ViT-B-32. That is one photo, so it says nothing about
which setup is better. The test photos do that, and there it scored 43.5% against 40.4% and 25.9%.
The run took 24.4 seconds. The percentages are the blended scores turned back into probabilities,
and I only checked how honest percentages are for the single OpenAI classifier, so I wouldn't treat
these as exact odds.

**Country by country with the best setup:** clip_per_country_best.py trains ViT-L-14 on its own and
the best setup side by side, and scores each country for both. Each country has 100 test photos, so
each score is a fraction out of 100. Both overall scores matched the earlier runs (40.4% and 43.5%).

The middle country went from 38% with ViT-L-14 alone to 41%. The number of countries scoring 50% or
more went from 54 to 71. The best setup did better on 151 of the 211 countries, the same on 14 and
worse on 46. The best countries were the Faroe Islands at 81% and Panama at 79%. The lowest were
Austria and Colombia at 16%, then Jamaica and Mozambique at 17%, and Ukraine, Venezuela and Kosovo
at 18%. It took 25.5 seconds.

Of the 10 countries ViT-L-14 alone scored lowest on, 9 went up and Austria stayed at 16%, but 7 of
those 10 are still in the best setup's bottom 10. So it helped them without fixing them. I picked
those 10 from one model's results, so some would creep up on a re-run by chance, and the 46
countries that got worse show the gain is not even. With 100 photos a country, small differences
wobble.

**Where the best setup's wrong guesses go:** clip_confusions_best.py takes the 15 most common
mistakes of ViT-L-14 on its own and counts how often the best setup makes each one. Both overall
scores matched the earlier runs (40.4% and 43.5%).

The best setup made fewer of these mistakes in 10 of the 15 pairs, more in 4 and the same in 1.
Israel as Palestine went from 14 to 8, Bhutan as Nepal from 13 to 8, Cyprus as Greece from 13 to 9
and South Georgia as the Falklands from 17 to 11. Kosovo as Bosnia and Herzegovina went up from 16
to 20 and Latvia as Estonia from 13 to 17. It took 24.4 seconds.

The best setup's own most common mistakes include Kosovo as Bosnia and Herzegovina (20), Latvia as
Estonia (17), Finland as Sweden (16), Peru as Bolivia (16) and Tanzania as Kenya (16), all nearby
countries. For the low scoring countries, Austria, Bulgaria, Romania, Chile and Colombia mostly went
to neighbours or near neighbours, but not all of it is tidy. Some of the odd ones are Poland photos
going to Latvia (9) and Colombia photos going to Paraguay (7).

I picked those 15 pairs because they were ViT-L-14's worst, so some would drop by chance alone, and
counts of 4 to 11 out of 100 are weak evidence. I haven't looked at the photos, so I'm leaving the
reasons out.

**How honest the best setup's percentages are:** clip_calibrate_best.py does the same check as
clip_calibrate_l14.py, but on the blended scores. It tries one number that makes every percentage a
bit sharper or flatter, and picks it on the valid photos only by lowest log loss. The test photos
were read once at the end.

The best number was 0.95, which is barely a change. The valid log loss was 2.3338 at 0.90, 2.3310 at
0.95 and 2.3346 at 1.00, so it is flat there and I'd say about 0.95, not exactly 0.95. The average
gap between what it said and how often it was right went from 3.0% to 2.0%. ViT-L-14 on its own
started at 5.3%, so blending in the sentences already made the percentages more honest before any
rescaling. Top 1 stayed at 43.5%, as it has to, since the order of the countries for each photo does
not change. It took 27.0 seconds.

After rescaling, the low bins are a little too sure of themselves (10% to 20% said 15.0% and was
right 13.5%). The 70% to 90% bins are still modest by about 4 points (80% to 90% said 85.0% and was
right 88.8%). The top bin, 90% to 100%, said 95.8% and was right 97.2%, so very confident guesses
can be trusted. So the percentages are mostly honest and slightly modest in the middle, and I
wouldn't call them exact odds.

**Checking how much luck moves the score:** earlier I wrote that luck alone moves a score by about
0.3 points, but that was a guess and I hadn't measured it. clip_bootstrap_best.py measures it. It
picks 21,100 photos at random from the test photos, with repeats allowed, scores a setup on that
pick, and does this 1000 times. The middle 95% of those scores is the range. Both setups are scored
on the same picks each time, so the gap between them is fair.

Both full-test scores came back as before (40.4% for OpenAI's ViT-L-14 alone and 43.5% for the best
setup). Over the 1000 resamples, OpenAI's ViT-L-14 alone ranged from 39.7% to 41.1% top 1, and the
best setup ranged from 42.8% to 44.2%. The gap between them ranged from 2.62 to 3.51 points, and the
best setup scored higher than OpenAI alone in 100.0% of the resamples. So my 0.3 guess was too
small. Luck moves one score by about 0.7 points either way, and the best setup is still clearly
ahead of OpenAI's ViT-L-14 alone. I haven't run this on the smaller steps, so I can't say whether
joining on its own (1.9 points) or adding the sentences (1.2 points) would hold up. The run took 1
minute 36.40 seconds, which includes downloading the 1.71GB OpenAI weights again.

**Checking the splits don't share photos:** a test photo that was also in the training photos would
make the test scores look better than they are. check_split_overlap.py reads every photo in the
train, valid and test splits, makes a short fingerprint of each file's bytes (a SHA-256 hash), and
looks for the same fingerprint in more than one split, or twice inside one split.

It found 0 fingerprints that appear in more than one split, and 0 repeated photos inside train,
valid or test. This only catches files that are identical byte for byte. A resized or re-saved copy
of the same picture would get a different fingerprint and slip through, so it rules out exact copies
and nothing more. It also says nothing about whether CLIP's own training data had any of these
photos in it. The run took 24.276 seconds.

**Checking how much the training photos matter:** clip_training_size_best.py trains the best setup
(the joined classifier with the sentences blended in at 0.2) on a share of each country's training
photos, then scores all 21,100 test photos. Each share is picked 5 times with different random
seeds, so I can see how much it matters which photos get picked. I kept C at 10.0 and did not pick
it again for the smaller shares.

Top 1 averaged 32.7% with 10% of the training photos (lowest 32.4%, highest 33.2%), 37.8% with 25%
(37.5% to 38.0%) and 40.6% with 50% (40.2% to 41.0%). With all of them it was 43.5%, from one run
since there is nothing to pick. The five picks landed within 0.8 points of each other at every
share. Going from 50% to all of the photos added 2.9 points, almost as much as going from 25% to 50%
(2.8 points), so the curve had not flattened out by the end. Country211 only has 150 training photos
per country, so I can't test with more. The run took 53.299 seconds.

**Answering only when it's confident:** clip_coverage_best.py keeps only the test photos where the
best setup was most sure of its top guess (the highest probability it gave any country) and measures
how often that top guess is right on just those. The share kept is the coverage. With all 21,100
photos it was right 43.5% of the time, which matched the earlier runs.

| Share kept | Photos | Lowest confidence kept | Top 1 right |
|---|---|---|---|
| 100% | 21,100 | 2.4% | 43.5% |
| 80% | 16,880 | 15.3% | 51.9% |
| 60% | 12,660 | 26.0% | 62.5% |
| 50% | 10,550 | 32.7% | 68.6% |
| 40% | 8,440 | 41.3% | 75.2% |
| 20% | 4,220 | 68.8% | 91.2% |
| 10% | 2,110 | 87.3% | 97.0% |

So the more confident the setup is, the more often it is right, and the 10% it is surest about it
gets right 97.0% of the time. The catch is that answering only those leaves 90% of the photos
unanswered. The run took 7 minutes 22.69 seconds, but most of that was downloading the 1.71GB OpenAI
weights again, so it is not how long the script itself takes.

**Looking at the confident mistakes:** clip_confident_mistakes_best.py lists the test photos the
best setup got wrong while being most sure of itself, and counts how many wrong guesses sit above
each confidence level. The top 1 score was 43.5% again, which matched the earlier runs.

The 20 most confident wrong guesses were all at 92.7% or higher, the top one at 98.3% (a Spanish
photo guessed as Portugal). By my own reading of a map, 14 of the 20 guessed a country next to the
real one, for example Sudan as South Sudan (twice), Thailand as Laos or Cambodia, Zambia as
Zimbabwe, San Marino as Italy and Italy as Holy See. The other 6 were further off, such as Bulgaria
as Andorra, Poland as Luxembourg and Azerbaijan as Macao. I have not opened the photos yet, so I
can't say why it was so sure.

| Confidence at least | Wrong | Photos |
|---|---|---|
| 90% | 44 | 1,779 |
| 70% | 333 | 4,082 |
| 50% | 1,308 | 6,822 |

So high confidence does not rule out mistakes: 44 photos were wrong even at 90% or more. Among the
100 most confident mistakes no pair of countries came up often. The most common was Israel guessed
as Palestine, 3 times, then Zambia as Zimbabwe, Uganda as Rwanda, India as Bangladesh and Sudan as
South Sudan, 2 times each. The run took 19.421 seconds.

**Putting the countries into continents:** continents.py is a table that gives each country code a
continent, and check_continents.py checks it against the 211 country folders in Country211. Every
one of the 211 folders is in the table. The table also has 39 countries that Country211 doesn't use,
which I left in.

| Continent | Countries in Country211 |
|---|---|
| Europe | 52 |
| Asia | 51 |
| Africa | 44 |
| North America | 36 |
| South America | 13 |
| Oceania | 13 |
| Antarctica | 2 |

That adds up to 211. A few countries sit on two continents, Russia and Turkey for example, so where
they go was my own call, and the later continent numbers depend on those choices. The check took
13.028 seconds.

**Checking the continent:** clip_continents_best.py takes the best setup's top guess for each test
photo and checks whether the guessed country is on the same continent as the real one, using the
continent table. The top 1 score was 43.5% again, which matched the earlier runs. The right
continent came out at 77.0%, and 59.4% of the wrong country guesses were still on the right
continent.

| Real continent | Photos | Right country | Right continent |
|---|---|---|---|
| Europe | 5,200 | 40.8% | 84.2% |
| Asia | 5,100 | 49.8% | 78.7% |
| Africa | 4,400 | 43.1% | 78.0% |
| North America | 3,600 | 38.7% | 75.7% |
| South America | 1,300 | 37.8% | 55.7% |
| Oceania | 1,300 | 45.3% | 63.3% |
| Antarctica | 200 | 70.5% | 75.5% |

South America had the lowest right continent score, 55.7%, and Europe the highest, 84.2%. I haven't
looked into why. Antarctica has only 200 photos, so its numbers move a lot with a few photos, and
where a country sits in my continent table changes these scores, so I wouldn't read much into small
gaps. The run took 34.472 seconds, which included downloading the 1.71GB OpenAI weights again.

**Which continents get mixed up:** clip_continent_confusion_best.py counts, for the photos from each
real continent, which continent the best setup's top guess landed on. Each row below is a real
continent and adds up to about 100%, and each column is the continent it guessed. The top 1 score
was 43.5% again, which matched the earlier runs.

| Real continent | Africa | Asia | Europe | North America | South America | Oceania | Antarctica |
|---|---|---|---|---|---|---|---|
| Africa | 78.0% | 6.9% | 3.3% | 6.1% | 3.2% | 2.5% | 0.1% |
| Asia | 6.3% | 78.7% | 6.8% | 4.1% | 2.0% | 2.0% | 0.1% |
| Europe | 2.6% | 7.1% | 84.2% | 2.9% | 2.2% | 0.8% | 0.3% |
| North America | 5.6% | 4.8% | 4.9% | 75.7% | 4.6% | 4.2% | 0.2% |
| South America | 7.3% | 8.0% | 9.1% | 15.7% | 55.7% | 2.8% | 1.5% |
| Oceania | 5.8% | 7.1% | 3.7% | 16.9% | 2.8% | 63.3% | 0.5% |
| Antarctica | 1.0% | 0.5% | 9.0% | 4.5% | 8.0% | 1.5% | 75.5% |

The diagonal matches the right continent scores from the last step. The two biggest mix-ups were
Oceania photos guessed as North America (16.9%) and South America photos guessed as North America
(15.7%). I haven't looked into why. The run took 43.018 seconds.

**Does blending help every continent:** clip_blend_by_continent_best.py scores the classifier alone,
the country sentences alone and the blend (sentences at 0.2) separately on the test photos from each
real continent. Across all 21,100 test photos it gave 42.3% for the classifier, 29.5% for the
sentences and 43.5% for the blend, which matched the earlier runs.

| Real continent | Photos | Classifier alone | Sentences alone | Blend |
|---|---|---|---|---|
| Europe | 5,200 | 39.5% | 32.2% | 40.8% |
| Asia | 5,100 | 48.9% | 37.9% | 49.8% |
| Africa | 4,400 | 41.7% | 26.0% | 43.1% |
| North America | 3,600 | 36.8% | 21.5% | 38.7% |
| Oceania | 1,300 | 44.5% | 26.5% | 45.3% |
| South America | 1,300 | 37.5% | 22.4% | 37.8% |
| Antarctica | 200 | 71.5% | 29.0% | 70.5% |

The blend scored higher than the classifier alone on 6 of the 7 continents. Going by the rounded
numbers, the gain was biggest for North America (about 1.9 points) and Africa (about 1.4) and
smallest for South America (about 0.3). Antarctica went the other way, down about 1.0 point, but it
only has 200 photos. The sentences alone were the weakest everywhere. I haven't measured how much
luck moves these per continent scores, and the smaller continents have few photos, so I wouldn't
read much into the small gaps. The run took 1 minute 29.62 seconds, which included downloading the
1.71GB OpenAI weights again.

**A plain walkthrough:** HOW_IT_WORKS.md explains the whole setup in plain words, from the photo to
the guess, using only numbers from the runs above. It also says where the test photos were used to
compare setups, so the best score has had a small push from that choice that I haven't measured.

**Letting the closest photos vote:** clip_knn_best.py skips the classifier. For each photo it finds
the closest training photos, using the best setup's joined photo numbers, and the country that most
of them come from is the guess. I tried 1, 5, 10, 20 and 50 voters and picked the number on the
valid photos only, then read the test photos once.

| Voters | Valid top 1 |
|---|---|
| 1 | 31.2% |
| 5 | 32.0% |
| 10 | 31.9% |
| 20 | 30.6% |
| 50 | 28.7% |

5 voters won on valid. On the test photos that gave 32.1% top 1, 44.4% top 3 and 49.4% top 5. The
best setup got 43.5%, 61.9% and 69.4%, so the vote was 11.4, 17.5 and 20.0 points lower. The
classifier is clearly better than letting the closest photos vote. The scores for 5 and 10 voters
were within 0.1 points on valid, so I wouldn't read anything into 5 over 10. The run took 29.942
seconds.

**Checking the splits are balanced:** check_balance.py counts the photos in every country folder of
each split and lists any country that has a different count from the rest. I wanted to be sure each
country really has the same number of photos before leaning on the scores, because an uneven split
would make a country look easier or harder.

| Split | Countries | Photos per country | Photos in total | Uneven countries |
|---|---|---|---|---|
| Train | 211 | 150 | 31,650 | none |
| Valid | 211 | 50 | 10,550 | none |
| Test | 211 | 100 | 21,100 | none |

Every country has exactly the same number of photos within each split, so the split sizes I've been
quoting are right and no country gets more weight because it has more photos. It only counts the
files in the folders. It doesn't say anything about whether the photos are good ones. The check took
1.768 seconds.

**How far down the list the right country sits:** clip_ranks_best.py ranks all 211 countries for
each test photo, best guess first, and finds where the real country landed. The top 1, 3 and 5
scores are the ones from the earlier runs, and it also checks further down the list.

| Right country inside the top | Share of test photos |
|---|---|
| 1 | 43.5% |
| 3 | 61.9% |
| 5 | 69.4% |
| 10 | 78.5% |
| 20 | 86.3% |
| 50 | 94.1% |

The median rank of the real country was 2 out of 211, so for at least half the photos it was in the
top 2 guesses. For 5.9% of photos it was still outside the top 50. I haven't looked at which photos
those are. The run took 44.627 seconds.

**Checking it gives the same answer twice:** check_repeatable.py trains the best setup twice in a
row on the saved photo numbers (C=10.0, sentences blended in), scores the test photos each time and
compares the two sets of guesses. If the two runs disagreed, the small differences between setups
would be harder to trust.

| Check | Result |
|---|---|
| Top 1, run 1 | 43.5% |
| Top 1, run 2 | 43.5% |
| Photos where both runs pick the same country | 100.0% |
| Biggest difference between any two scores | 0.00e+00 |

The two runs gave identical guesses, so on my laptop training the best setup gave the same answer
both times. That only tells me about my own laptop, and I haven't tried a different machine or a
different version of the libraries. It also only covers training on the saved photo numbers. The
saved numbers themselves are checked in the next step. The run took 31.793 seconds.

**Checking the saved photo numbers:** every CLIP score so far rests on photo numbers I saved once
and reused, so check_features_again.py takes every 200th test photo, which came to 106 photos, runs
it through the OpenAI ViT-L-14 model again and compares the new numbers with the saved ones.

| Check | Result |
|---|---|
| Photos re-checked | 106 |
| Labels match the saved ones | True |
| Biggest difference between any two numbers | 0.00e+00 |
| Lowest cosine similarity | 1.000000 |

The new numbers were identical to the saved ones for those 106 photos. That covers the OpenAI
ViT-L-14 numbers for a sample of the test photos, on my laptop. I did not re-check the DFN-2B
numbers, the train and valid photos or the other test photos, so it is a spot check and not proof
that every saved number is right. The run took 26.609 seconds.

**What pure guessing would score:** chance_baseline.py works out what a guesser that knows nothing
would get across 211 countries, which is the number of guesses allowed divided by 211. That is fair
here because every country has the same number of photos in the test split (the balance check
above), so no country is easier to guess by luck.

| Guesses allowed | Pure guessing | Best setup | Best setup compared with guessing |
|---|---|---|---|
| Top 1 | 0.47% | 43.5% | 91.8 times |
| Top 3 | 1.42% | 61.9% | 43.5 times |
| Top 5 | 2.37% | 69.4% | 29.3 times |

So the best setup is far above chance, and the times-better number shrinks as more guesses are
allowed, because guessing gets easier too. Earlier in this README I rounded these chance numbers to
0.5% and 1.4%. The check took 0.019 seconds.

**Valid score against test score:** clip_valid_vs_test_best.py scores the best setup on the 10,550
valid photos and on the 21,100 test photos and shows the gap. I picked C and the sentence weight on
the valid photos, so I'd expect the valid score to be the same or a bit higher.

| Guesses allowed | Valid | Test | Test minus valid |
|---|---|---|---|
| Top 1 | 44.5% | 43.5% | -1.0 points |
| Top 3 | 62.1% | 61.9% | -0.2 points |
| Top 5 | 69.5% | 69.4% | -0.1 points |

The test scores came out a little lower than the valid ones, by 1.0 point at top 1 and almost
nothing at top 3 and top 5. The test score is not higher than the valid score, so there is no sign
here that comparing setups on the test photos made the test score look better. I haven't measured
how much of the 1.0 point is the settings being picked on valid and how much is luck, and the valid
split has half as many photos as the test split, so its own luck range is wider than the test range
I measured earlier. The run took 22.336 seconds.

**Which countries the sentences help and hurt:** clip_blend_by_country_best.py scores each of the
211 countries with the classifier alone and with the sentences blended in, and counts how many of
its 100 test photos changed. Overall it was 42.3% without the sentences and 43.5% with them. The
blend helped 134 countries, hurt 60 and left 17 unchanged.

| Biggest gains | Right without | Right with | Photos gained |
|---|---|---|---|
| Bonaire, Sint Eustatius and Saba | 33% | 44% | +11 |
| Burkina Faso | 39% | 47% | +8 |
| Senegal | 35% | 43% | +8 |
| Antigua and Barbuda | 38% | 45% | +7 |
| Bosnia and Herzegovina | 35% | 42% | +7 |
| Japan | 64% | 71% | +7 |
| Namibia | 40% | 47% | +7 |
| Svalbard and Jan Mayen | 65% | 72% | +7 |

| Biggest losses | Right without | Right with | Photos lost |
|---|---|---|---|
| Kosovo | 36% | 18% | -18 |
| Yemen | 60% | 51% | -9 |
| Georgia | 37% | 29% | -8 |
| Virgin Islands, British | 33% | 26% | -7 |
| French Polynesia | 40% | 33% | -7 |
| Papua New Guinea | 44% | 38% | -6 |
| Falkland Islands (Malvinas) | 70% | 64% | -6 |
| Zimbabwe | 36% | 31% | -5 |

Each country has only 100 test photos, so a change of a few photos could be luck. Kosovo stands out,
losing 18 of its 100 photos, far more than any other country. The script's output shows Kosovo as
XK, because the package I use to turn country codes into names has no name for it, so my guess is
that its sentence says "a photo taken in XK", which CLIP can't make sense of. I haven't tested that
yet. The run took 23.373 seconds.

**Giving Kosovo its name:** the last step showed Kosovo dropping from 36% to 18% when the sentences
were blended in. clip_name_fix_best.py checks which country codes have no name in the package I use,
and the answer was just one, XK, which means Kosovo's sentence was "a photo taken in XK". It swaps
in the name Kosovo for that one code, leaves every other sentence alone, and scores the test photos
again.

| Check | Result |
|---|---|
| Codes with no name in the package | XK only |
| Test top 1 with the old sentences | 43.5% |
| Test top 1 with the fixed sentences | 43.5% |
| Countries whose score changed | 4 |
| Kosovo, before and after | 18% and 38%, +20 photos |

So the guess was right: with a real name in its sentence, Kosovo went from 18% to 38%, which is also
above the 36% it got without any sentences. The overall score did not move at one decimal place. 20
photos out of 21,100 is under 0.1 points, and 4 countries changed in total, but the output only
shows Kosovo's change, so I can't say how the other three moved. My reading is that Kosovo now takes
some photos that were going to other countries, but I haven't checked that. Kosovo was the only code
with no name at all, though a few other names still read oddly as a sentence, like Virgin Islands,
British. The run took 23.542 seconds.

**Counting the name fix exactly:** clip_name_fix_totals_best.py counts the test photos, out of
21,100, that have the real country inside the top 1, 3 and 5 guesses, with the old sentences and
with Kosovo's fixed name, and lists the countries whose top 1 result changed.

| Real country inside the top | Photos before | Photos after | Change |
|---|---|---|---|
| 1 | 9,173 | 9,189 | +16 |
| 3 | 13,058 | 13,062 | +4 |
| 5 | 14,644 | 14,644 | +0 |

| Country whose top 1 changed | Photos right before | Photos right after | Change |
|---|---|---|---|
| Kosovo | 18 | 38 | +20 |
| Bosnia and Herzegovina | 42 | 41 | -1 |
| Lithuania | 31 | 30 | -1 |
| North Macedonia | 33 | 31 | -2 |

So the fix added 16 photos at top 1, about 0.08 points, which is why the rounded score stayed at
43.5%. Kosovo gained 20 and the other three countries lost 4 between them, and 20 minus 4 is the 16.
That answers the open question from the last step about the other three countries. I only applied
the fix in this one script, so every other score in this README still uses the old sentence for
Kosovo. One run, with 100 photos a country, so I'd treat the small changes as noise and only
Kosovo's +20 as a real effect. The run took 24.050 seconds.

**Country names that read oddly:** odd_names_best.py lists the country names with a comma or bracket
in them, which is how the name register writes them, and shows how each of those countries does on
the valid photos with the best setup. It only lists them and changes nothing.

10 of the 211 names have a comma or bracket. The whole valid split scored 44.5% with the old
sentences, and each country has 50 valid photos.

| Code | Name in the sentence | Valid photos right, out of 50 |
|---|---|---|
| BQ | Bonaire, Sint Eustatius and Saba | 17 |
| CD | Congo, The Democratic Republic of the | 19 |
| FK | Falkland Islands (Malvinas) | 33 |
| MF | Saint Martin (French part) | 15 |
| PS | Palestine, State of | 28 |
| SH | Saint Helena, Ascension and Tristan da Cunha | 25 |
| SX | Sint Maarten (Dutch part) | 18 |
| VA | Holy See (Vatican City State) | 32 |
| VG | Virgin Islands, British | 18 |
| VI | Virgin Islands, U.S. | 13 |

Several of these are low, with Virgin Islands, U.S. at 13 of 50, but small island territories look
alike and were probably hard anyway, so a low score here does not show that the name is the cause.
The next step tests that directly. I used the valid photos so the test photos stay unseen until the
names are chosen. The run took 19.621 seconds.

**Plainer names, scored on the valid photos:** clip_plain_names_best.py gives those 10 countries
plainer names, for example Vatican City instead of Holy See (Vatican City State). I wrote the names
before running anything and did not adjust them afterwards. Both versions keep the Kosovo fix, so
only these 10 names differ, and the classifier is not retrained.

| Real country inside the top | Valid photos before | Valid photos after | Change |
|---|---|---|---|
| 1 | 4,696 | 4,695 | -1 |
| 3 | 6,554 | 6,562 | +8 |
| 5 | 7,328 | 7,323 | -5 |

| Renamed country | Plain name | Photos right before | Photos right after | Change |
|---|---|---|---|---|
| FK | the Falkland Islands | 33 | 35 | +2 |
| MF | Saint Martin | 15 | 17 | +2 |
| BQ | Bonaire | 17 | 17 | +0 |
| CD | the Democratic Republic of the Congo | 19 | 19 | +0 |
| PS | Palestine | 28 | 28 | +0 |
| SX | Sint Maarten | 18 | 18 | +0 |
| VG | the British Virgin Islands | 18 | 18 | +0 |
| SH | Saint Helena | 25 | 24 | -1 |
| VI | the US Virgin Islands | 13 | 12 | -1 |
| VA | Vatican City | 32 | 29 | -3 |

This is a null result. The plainer names did not help: top 1 moved by -1 photo out of 10,550, top 3
by +8 and top 5 by -5, which is a few photos either way. Among the 10 renamed countries two gained 2
each, five did not move, and three lost a total of 5, with Vatican City the biggest loss at 3. The
10 renamed countries add up to -1 at top 1, the same as the overall change, and 6 other countries
also changed result, so I think those are photos moving between a renamed country and its
neighbours, but I have not checked that. One run, with 50 photos a country, so none of these changes
is large enough to trust. The run took 23.035 seconds.

**Plainer names, scored on the test photos:** clip_plain_names_test_best.py scores the same old and
plain sentences once on the test photos. None of the 10 names changed after I saw the valid result,
and the Kosovo fix and the trained classifier are the same as before.

| Real country inside the top | Test photos before | Test photos after | Change |
|---|---|---|---|
| 1 | 9,189 | 9,188 | -1 |
| 3 | 13,062 | 13,053 | -9 |
| 5 | 14,644 | 14,651 | +7 |

| Renamed country | Plain name | Photos right before | Photos right after | Change |
|---|---|---|---|---|
| FK | the Falkland Islands | 64 | 70 | +6 |
| SH | Saint Helena | 52 | 55 | +3 |
| VG | the British Virgin Islands | 26 | 29 | +3 |
| CD | the Democratic Republic of the Congo | 30 | 31 | +1 |
| PS | Palestine | 40 | 40 | +0 |
| SX | Sint Maarten | 36 | 36 | +0 |
| VI | the US Virgin Islands | 36 | 36 | +0 |
| MF | Saint Martin | 35 | 33 | -2 |
| VA | Vatican City | 62 | 60 | -2 |
| BQ | Bonaire | 44 | 40 | -4 |

Another null result. Top 1 moved by -1 photo out of 21,100, top 3 by -9 and top 5 by +7. The 10
renamed countries add up to +5 at top 1 and the 13 other countries that changed result add up to -6,
which gives the overall -1. The valid and test results do not agree country by country: Saint Martin
was +2 on valid and -2 on test, and Bonaire was 0 on valid and -4 on test, so I read these as noise.
The plainer names did not make the best setup better. The run took 22.315 seconds.

**Sentence weight checked again:** clip_weight_plain_names_best.py tries every weight from 0.0 to
1.0 in steps of 0.1 on the valid photos, with the Kosovo fix, once with the old names and once with
the 10 plain names, and counts the valid photos, out of 10,550, that are right at top 1. The test
photos are not used.

| Weight on the sentences | Old names | Plain names |
|---|---|---|
| 0.0 | 4,564 | 4,564 |
| 0.1 | 4,639 | 4,637 |
| 0.2 | 4,696 | 4,695 |
| 0.3 | 4,691 | 4,699 |
| 0.4 | 4,610 | 4,624 |
| 0.5 | 4,475 | 4,484 |
| 0.6 | 4,266 | 4,266 |
| 0.7 | 4,027 | 4,012 |
| 0.8 | 3,725 | 3,708 |
| 0.9 | 3,438 | 3,404 |
| 1.0 | 3,153 | 3,119 |

With the old names the best weight is still 0.2. With the plain names it moves to 0.3, at 4,699
photos right. That is 3 photos more than the old names at 0.2, out of 10,550, and 4 more than the
plain names at 0.2, so the weight is not sensitive here: 0.2 and 0.3 are close either way and I am
keeping 0.2. The run took 23.297 seconds.

**Final sentences, side by side on the test photos:** clip_final_sentences_best.py scores two setups
once on the 21,100 test photos. One is the current best, the old names with the Kosovo fix and a
weight of 0.2. The other is what the valid photos liked best, the 10 plain names with a weight of
0.3. Nothing in the saved setup changed.

| Setup | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Old names, weight 0.2 | 9,189 (43.5%) | 13,062 (61.9%) | 14,644 (69.4%) |
| Plain names, weight 0.3 | 9,175 (43.5%) | 13,123 (62.2%) | 14,715 (69.7%) |

The plain setup is 14 photos lower at top 1 and 61 and 71 photos higher at top 3 and top 5, so the
43.5% top 1 score stays the same and top 3 and top 5 go up by about 0.3 points. Two things changed
at once, the names and the weight, so I cannot say which one caused the top 3 and top 5 gain, and
the weight was picked on the valid photos by top 1 only. This is one run with 100 photos a country,
so I am keeping the saved setup as it is and treating the difference as small. The run took 22.562
seconds.

**Names and weight separated:** clip_names_and_weight_test_best.py scores all four combinations of
old or plain names with a weight of 0.2 or 0.3, once on the 21,100 test photos, so the names and the
weight can be told apart. Nothing is tuned and the saved setup is unchanged.

| Setup | Top 1 | Top 3 | Top 5 |
|---|---|---|---|
| Old names, weight 0.2 | 9,189 (43.5%) | 13,062 (61.9%) | 14,644 (69.4%) |
| Old names, weight 0.3 | 9,173 (43.5%) | 13,130 (62.2%) | 14,724 (69.8%) |
| Plain names, weight 0.2 | 9,188 (43.5%) | 13,053 (61.9%) | 14,651 (69.4%) |
| Plain names, weight 0.3 | 9,175 (43.5%) | 13,123 (62.2%) | 14,715 (69.7%) |

The weight is what moves the scores, not the names. Going from 0.2 to 0.3 with the old names changes
top 1 by -16 photos, top 3 by +68 and top 5 by +80, and with the plain names it changes them by -13,
+70 and +64. At a fixed weight the plain names against the old names are -1, -9 and +7 at 0.2 and
+2, -7 and -9 at 0.3, which is a few photos in either direction. So the top 3 and top 5 gain from
the last step came from the weight and not from the plain names. The first, third and fourth rows
match the earlier steps exactly. The run took 24.575 seconds.

A higher weight trades about 13 to 16 top 1 photos for about 65 to 80 at top 3 and top 5, out of
21,100. The 0.2 was picked on the valid photos by top 1 only, so which weight is better depends on
which score matters. I have not changed the saved setup.

**Is the weight gap more than luck:** clip_weight_bootstrap_best.py resamples the 21,100 test photos
with replacement 1000 times, picking the same photos for both weights each time, with the old names
and the Kosovo fix, and reports the middle 95% of the gap between weight 0.3 and weight 0.2. Nothing
is tuned and the saved setup is unchanged.

| Real country inside the top | Photos, 0.3 minus 0.2 | Middle 95% of the gap, in points | Resamples where 0.3 is higher |
|---|---|---|---|
| 1 | -16 | -0.33 to +0.17 | 24.7% |
| 3 | +68 | +0.11 to +0.54 | 99.7% |
| 5 | +80 | +0.17 to +0.57 | 100.0% |

At top 3 and top 5 the whole range is above zero, so the gain from the higher weight looks real for
these test photos. At top 1 the range runs from -0.33 to +0.17, which includes zero, so I cannot say
the higher weight is worse at top 1. The data does not show it either way. The photo differences
match the last step exactly. The run took 22.950 seconds.

Two limits. This only resamples the test photos, so it does not cover retraining the classifier. And
the 0.2 was picked on the valid photos while I only looked at 0.3 on the test photos afterwards, so
this is not a fair test of 0.3. I have not changed the saved setup.

**The weight gap on the valid photos:** clip_weight_valid_best.py scores weight 0.2 and weight 0.3
on the 10,550 valid photos at top 1, top 3 and top 5, with the old names and the Kosovo fix, and
puts the same resampling range on each gap. The test photos are not used, nothing is tuned and the
saved setup is unchanged.

| Real country inside the top | Valid photos at 0.2 | Valid photos at 0.3 | Photos, 0.3 minus 0.2 | Middle 95% of the gap, in points | Resamples where 0.3 is higher |
|---|---|---|---|---|---|
| 1 | 4,696 | 4,691 | -5 | -0.37 to +0.26 | 38.9% |
| 3 | 6,554 | 6,558 | +4 | -0.27 to +0.34 | 57.3% |
| 5 | 7,328 | 7,360 | +32 | +0.04 to +0.61 | 98.2% |

The picture on the valid photos is mixed. At top 1 and top 3 the range includes zero, so there is no
clear difference. At top 5 the range runs from +0.04 to +0.61, only just above zero. So the valid
photos do not back up the test result at top 3, where 0.3 was 68 photos ahead and clearly above
zero, and they back the top 5 gain only weakly. The top 1 figures match the weight check from
before, and the top 3 and top 5 figures at 0.2 match the valid names check. The run took 22.388
seconds.

I am keeping the saved weight at 0.2. The case for 0.3 is a clear gain at top 3 and top 5 on the
test photos, a weak gain at top 5 only on the valid photos, and a small top 1 cost that neither
split can tell apart from zero.

**Next real step:** decide whether the top 3 and top 5 scores should count for more than top 1 in
this project, since that choice is what would make 0.3 worth switching to, and write the choice down
before changing the weight.

## Try it on your own photo

For the best results use the CLIP version. It runs each photo through both ViT-L-14 models, scores
it with the joined classifier and mixes in the sentence scores. Run `train` once to save the
classifier, then give it a photo and it prints the top 3 guesses:

```bash
python3 src/clip_predict_best.py train
python3 src/clip_predict_best.py path/to/your/photo.jpg
```

The `train` step needs the photo numbers that `clip_probe_l14.py` and `clip_probe_l14_dfn2b.py`
save, so run those first. The saved classifier goes in `models/`, which git ignores. On my japan.png
demo photo it gave Japan 95.7%, South Korea 2.1% and China 0.5%. That is one photo, so it's a demo
and not a score. The percentages are only mostly honest, a bit modest in the middle, so I wouldn't
treat them as exact odds.

`clip_predict.py` (ViT-B-32) and `clip_predict_l14.py` (ViT-L-14 alone) are the smaller versions,
and they're run the same way.

**The ResNet version:**

`src/predict.py` loads the best saved model and predicts the top 3 most likely countries for
any photo you give it, with a confidence percentage for each (not just a raw guess).
Prints the full country name next to its code (Japan (JP)), not just the code on its own.

**How good are those top 3 guesses, really?** Measured properly against the untouched test
split (50 countries): the right country was the single best guess 12.1% of the time, somewhere
in the top 3 guesses 23.4% of the time, and in the top 5 guesses 31.2% of the time. Random
guessing across 50 countries would get 2.0% for the top guess and 6.0% for the top 3, so the
model's three guesses do capture the right answer far more often than one guess
alone, even when its single best pick is wrong. Fits the earlier confusion matrix, the right
answer is often sitting just behind a look-alike country the model picked first. Took 9 minutes
28 seconds on the test split's 5,000 photos.

```bash
python3 src/predict.py path/to/your/photo.jpg
```

Only works on JPG or PNG, not HEIC (the default iPhone format), convert first if needed:
```bash
sips -s format jpeg photo.HEIC --out photo.jpg
```

Since the model only learns outdoor, geographic clues (landscapes, architecture, road signs), a
photo with nothing geographic in it will come back with low, scattered confidence rather than a
strong guess, that's expected behaviour, not a bug.

## How to run this yourself

The packages in `requirements.txt` are pinned to the exact versions I ran everything with, on Python
3.14.7. `python3 src/check_requirements.py` compares them with what is installed on your machine and
lists any that differ.

`python3 src/check_setup.py` checks that the packages import, whether torch can see a GPU, and that
the photos and saved photo numbers are where the scripts look for them. It only reads, nothing is
downloaded or changed. On my Mac all 6 packages imported, torch could see the Mac's GPU (MPS), but
the scripts here all run on the CPU, each split had 211 country folders, and all 6 saved photo
number files for the best setup were there. It took 14.932 seconds.

```bash
pip3 install -r requirements.txt
python3 src/data_loading.py
python3 src/baseline_model.py
python3 src/finetune_model.py
python3 src/predict.py path/to/your/photo.jpg
python3 src/confusion_matrix.py
```

First script downloads Country211 (~11GB, one-time). The archive stays on disk after
extraction, so pulling out more countries later doesn't mean re-downloading.

Third script trains the model on whatever countries have actually been extracted, and saves
the best version to `models/best_model.pt` as it trains. Stops itself automatically once
validation accuracy plateaus. With ResNet50 and more countries, expect real training runs to
take many hours, sometimes overnight, on a CPU.

`build_model` in `src/finetune_model.py` currently builds a ResNet101. For the ResNet50 setup from
earlier, swap `resnet101` and `ResNet101_Weights` in that function for `resnet50` and
`ResNet50_Weights`.

Last script runs the saved model against the untouched test split for a final accuracy
number, plus prints the most commonly confused country pairs.

**The CLIP scripts:** these read photo numbers that an earlier script saved, so they go in order.
Each probe script extracts the photo numbers the first time and saves them to `results/` (git
ignored), and reuses them after that. The first run of each CLIP model downloads its weights through
open_clip, so that run needs internet.

```bash
python3 src/clip_probe.py
python3 src/clip_probe_l14.py
python3 src/clip_probe_l14_dfn2b.py
python3 src/clip_joined_l14.py
python3 src/clip_blend_joined_l14.py
python3 src/clip_predict_best.py train
```

That's the path to the best result. `clip_probe_b16.py`, `clip_probe_l14_laion2b.py`, the
`clip_zero_shot*.py` scripts and the other `clip_` scripts are the side experiments from "Results so
far", and each one says at the top what it needs and how to run it. The ViT-L-14 probes were the
slow ones, between 3 hours 19 minutes and 4 hours 32 minutes each on my Mac, and ViT-B-16 took 1
hour 8 minutes. After the probes, `clip_joined_l14.py` took 41.2 seconds and
`clip_blend_joined_l14.py` took 23.4 seconds.

## Testing and git

`docs/scripts.md` lists all 66 scripts in `src/` with one line each on what they do, grouped by what
they're for. `tests/test_scripts_index.py` fails if a script is added or removed without the list
being updated.

`tests/` covers the bits that don't need the full dataset, country code lookups, folder scanning,
both models' feature extraction, layer-freezing, augmentation, learning rate, best-epoch, early
stopping, and checkpoint saving logic, the prediction script's ranking and model-loading logic, and
the confusion matrix's counting and mix-up-finding logic. The CLIP scripts have tests for their
small functions too, like the top-k scoring, the sentence blend, the temperature scaling, the scores
for each country, the nearest centroid, the training-size sampling and the joining and column
picking. All of them use made-up numbers and fake models, so none of them needs the dataset or a
downloaded model.

The tests also run on GitHub on every push (`.github/workflows/tests.yml`), on Ubuntu with Python
3.14, the CPU builds of torch 2.14.0 and torchvision 0.29.0, and the rest of the pinned versions
from `requirements.txt`. `tests/test_workflow.py` checks that the workflow and `requirements.txt`
pin the same torch and torchvision versions.

`data/`, `models/` and `results/` are git-ignored, so the dataset, the saved classifiers and the
saved photo numbers never go in the repo.

## Tools used

Python, PyTorch/torchvision, scikit-learn, open_clip, pycountry, pytest.

## Where the data's from

[Country211](https://github.com/openai/CLIP/blob/main/data/country211.md), built by OpenAI from
YFCC100M geotagged Flickr photos. Used here under the same terms, the photos themselves are
whatever Creative Commons licence their original uploaders picked.

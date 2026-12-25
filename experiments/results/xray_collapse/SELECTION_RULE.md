# X-ray: how the setting and the number of rounds are chosen (fixed before the 20-round validation runs finished)

Written 2026-12-25 at 11:10 IST (file time), while the 20-round validation runs were at about round 16 of 20.

Disclosure: a few minutes earlier (about 11:05) a progress check printed the last line of each held-out test log, cut to 60
characters, so accuracy and part of the macro-F1 at rounds 14-16 were shown. No held-out number is used below;
the choice is made on validation results only.

1. Candidates: `current` (no class weights, learning rate 3e-3, no batch-norm recalibration) and `balanced+recal`
   (class weights plus batch-norm recalibration), 20 rounds each, model seeds 0, 1 and 2, validation split
   (data seed 7, n = 250, finding share 0.41).
2. Score of (setting, R) for R = 3..20: the validation macro-F1 averaged over rounds R-2, R-1 and R (the same
   3-round window as the 10-round selection), then averaged over the three seeds.
3. Choose the (setting, R) with the highest score. Any candidate within 0.01 of the best counts as equal; among
   equals, take the smallest R, then `current` (fewer changes).
4. Held-out report (data seed 2024): the chosen setting at round R, per seed and as mean and SD over seeds:
   accuracy, macro-F1, recall per class and the confusion matrix. Round 3 (what the demo trains) is reported
   too, for both settings, for context.
5. Counts as working only if, on held-out data at round R, every seed predicts both classes (recall of each
   class at least 0.2) and the mean macro-F1 is at least 0.60. The app's X-ray model counts as fixed only if the
   app actually trains that many rounds; otherwise X-ray is labelled experimental.

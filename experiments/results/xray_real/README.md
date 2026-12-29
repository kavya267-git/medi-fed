# X-ray on real images (added 29 December 2026)

Run after the project report was printed; no number in the report comes from here. The protocol, in
`experiments/xray_real.py`, was fixed before the first run and was not changed after seeing a result.

Data: Kermany, Zhang and Goldbaum (2018), Mendeley Data, doi 10.17632/rscbjbr9sj.2, CC BY 4.0. Children aged 1 to 5,
one hospital in Guangzhou, normal or pneumonia. The images are not in this repository. About 1,200 training images were
divided by patient over four simulated hospitals; the test set is the dataset's own 624 images. 457 training images
whose patient number also occurs in the test set were removed first.

Mean ± sample standard deviation over 3 seeds, final round:

| Method | Accuracy, training images | Accuracy, new images | Macro-F1, new images | Healthy recognised | Pneumonia recognised |
| --- | --- | --- | --- | --- | --- |
| One hospital alone | 0.927 ± 0.023 | 0.731 ± 0.021 | 0.629 ± 0.031 | 0.342 ± 0.051 | 0.965 ± 0.004 |
| Pooled data | 0.984 ± 0.012 | 0.752 ± 0.058 | 0.668 ± 0.105 | 0.358 ± 0.169 | 0.988 ± 0.010 |
| FedAvg | 0.968 ± 0.012 | 0.786 ± 0.016 | 0.734 ± 0.026 | 0.474 ± 0.049 | 0.973 ± 0.005 |
| Always "pneumonia" | - | 0.625 | 0.385 | 0 | 1 |

How to read it:

- **The model overfits.** It is right on 93 to 98% of the images it trained on and on 73 to 79% of new ones.
- It misses few pneumonias but calls about half or more of the healthy children ill. It is not usable for diagnosis.
- FedAvg has the best mean, but the pooled runs vary a lot (macro-F1 0.558, 0.679 and 0.768), so three seeds do not
  show that FedAvg is better than pooling.
- The smallest hospital (120 images) learned nothing alone: on every seed its own model says "pneumonia" for every image.
- Limits: few images, 64 x 64 pixels, random initialisation, no augmentation, one source hospital, children only.
- The 0.990 on the dashboard and in the report is on simple SIMULATED images and says nothing about real X-rays.

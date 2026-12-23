# The official split, not the model: specificity collapse and failed confidence-based rejection on the Kermany paediatric pneumonia benchmark

**Draft, 15 December 2026.** Author: *[name to be added by the project lead]*. Status: internal study complete; external validation on VinDr-PCXR prepared but not yet run (Section 4.4). Not peer reviewed.

## Abstract

**Background.** The paediatric chest X-ray dataset of Kermany et al. (2018) is a widely used pneumonia benchmark. Models trained on it often reach high AUROC but low specificity on its official test set. We asked whether this gap belongs to the model or to the official train/test split, and whether rejecting low-confidence predictions protects against the resulting errors.

**Methods.** We fine-tuned an ImageNet-pretrained MobileNetV3-Small at 512 px with an identical, prespecified recipe on (a) the official split and (b) five grouped random re-splits of the same 5,371 de-duplicated images, with five training seeds each (30 models). All re-splits kept images sharing a filename-derived identifier together and matched the official subset sizes and class counts exactly. The protocol, its amendment, all 30 checkpoints and the evaluation code were published on GitHub before any test prediction existed. The primary endpoint was the error among the 80 % most confident test cases (R80), official minus re-split, with seed, split and grouped-bootstrap uncertainty reported separately.

**Results.** R80 was 11.3 % on the official split and 0.6 % after re-splitting (difference +10.7 percentage points; all 25 paired contrasts positive; grouped bootstrap 95 % range 7.3 to 14.4). Specificity fell from 93.7 % on the calibration set to 49.0 % on the official test set, but stayed at 92.5 % → 92.3 % after re-splitting. A confidence threshold fixed on calibration data did not prevent the errors: among normal test images it accepted, 43.8 % were false alarms on the official split versus 1.1 % after re-splitting. A separate CNN distinguished official-test from official-training normal images with out-of-fold AUROC 0.869, and its score correlated with the pneumonia logit (Spearman ρ 0.24 to 0.58), also after controlling for image size.

**Conclusion.** On this benchmark, most of the specificity gap is a property of the official split. High model confidence offered no protection exactly where the shift acted. Results on the official test set should not be read as evidence of clinical specificity, and confidence-based rejection should be validated under the shift it is meant to catch.

## 1 Introduction

Deep learning models for chest radiographs can perform well inside one data source and poorly outside it (Zech et al., 2018). They may also rely on features unrelated to disease, a behaviour termed shortcut learning (Geirhos et al., 2020; DeGrave et al., 2021). A common safeguard is selective prediction: the model abstains when its confidence is low, and only confident predictions are used (Hendrycks & Gimpel, 2017; Geifman & El-Yaniv, 2019). This safeguard assumes that wrong predictions are less confident than right ones. Under distribution shift that assumption can fail (Ovadia et al., 2019).

The Kermany paediatric chest X-ray dataset (Kermany et al., 2018) is used both directly and through derived benchmarks such as PneumoniaMNIST (Yang et al., 2023). In our earlier work with this dataset, a fine-tuned model reached AUROC 0.967 but only 54.5 % specificity on the official test set, while specificity on held-out images from the official training set was about 98 %. A threshold chosen for 95 % specificity on calibration data reached only 52.4 % on the test set.

We tested two questions that were fixed in advance:

- **H1:** Does the error among accepted cases depend on the split, that is, does it shrink when the same images are re-split at random by patient group?
- **H2:** Does confidence-based rejection catch the false-positive normal images?

We also asked, as prespecified secondary analyses, whether official-test and official-training normal images can be told apart from the image alone, whether that distinction is related to the pneumonia model's output, and how much a change of resize kernel alters decisions.

We did not carry out a systematic literature search. Others may have described the shift of the Kermany test set; our contribution is a controlled, prespecified quantification of the split effect together with its consequence for selective prediction.

## 2 Methods

### 2.1 Data

We used the official archive `ChestXRay2017.zip` of Kermany, Zhang & Goldbaum (2018), Mendeley Data, DOI 10.17632/rscbjbr9sj.2, CC BY 4.0, verified by SHA-256. Of 5,856 images we removed 32 exact pixel duplicates and 453 training images whose filename-derived identifier also occurs in the official test set, leaving 5,371 images (1,579 normal, 3,792 pneumonia). Images sharing a filename-derived identifier form a group (presumably one child). These groups are not confirmed patient identities.

The official arm keeps the official test set (618 images: 231 normal, 387 pneumonia) and divides the remaining official training images into training (3,842), model selection (442) and calibration (469) by a stratified group split.

### 2.2 Grouped re-splits

Five re-splits (seeds 20261112 to 20261116) pool all 5,371 images and assign each group to exactly one subset with integer programming (HiGHS 1.8.0). Hard constraints reproduce the official arm's subset sizes and class counts exactly; the objective uses random weights drawn from the split seed. No image content, label noise or model output entered the split. Between 66 and 94 of each re-split's 618 test images come from the official test set. Two re-split test sets share 78 to 106 images, so the re-splits are not independent.

### 2.3 Model and training

Every run starts from Torchvision MobileNetV3-Small with ImageNet-1K-V1 weights (Howard et al., 2019). Images are converted to greyscale, resized with Pillow Lanczos to a longest edge of 512 px, centred on a black square, repeated to three channels and ImageNet-normalised. A logistic head is first fitted on frozen features (C chosen by model-selection NLL). Then the last inverted-residual blocks, the final projection block and the head are fine-tuned for three epochs with AdamW (encoder learning rate 1e-5, head 1e-4, weight decay 1e-4, batch 16); earlier layers and all batch-normalisation parameters stay frozen. The epoch (0 to 3) with the lowest model-selection NLL is kept. Frozen early-layer features are computed once and reused; their cache was checked against direct computation. We trained 5 official and 25 re-split models with training seeds 17, 42, 83, 123 and 2026.

### 2.4 Evaluation

Each model is evaluated on its own test set. Pneumonia is predicted at probability ≥ 0.5. Confidence is max(p, 1 − p).

- **R80 (primary):** error among the 80 % most confident test images. Images tied at the border share a fractional weight.
- **Fixed rejection threshold:** the 20th percentile of confidence on the model's own calibration set, applied unchanged to the test set. Unlike R80, its test coverage is not fixed.
- Specificity and sensitivity at 0.5, and acceptance and error separately for normal and pneumonia images.

The primary contrast is official R80 minus re-split R80 for each of the 25 split/seed pairs, averaged. We report three uncertainty ranges separately: across training seeds and across splits (t-intervals, four degrees of freedom), and a joint bootstrap over filename groups (2,000 draws, shared multiplicities across all models). H1 counts as supported only if the mean contrast is positive and all three ranges lie above zero. These ranges are not combined into a single interval.

### 2.5 Secondary analyses

- **Source classifier:** a separate MobileNetV3-Small trained only on normal images to predict official origin (test versus training), with five grouped outer folds and inner model selection. We report the out-of-fold AUROC.
- **Correlation:** Spearman correlation between the out-of-fold origin score and the pneumonia logit on each model's normal test images, overall and within each origin. A size-adjusted partial correlation (log width and height) was added after seeing these results and is labelled post hoc.
- **Resize kernel (exploratory):** all 30 frozen models were re-evaluated with bilinear instead of Lanczos resizing. This effect had been observed before on the same test set, so the analysis is not confirmatory.

### 2.6 Prespecification and chronology

The protocol (`598d26c`) and its amendment after an internal review (`c44117a`) were pushed to GitHub before any new training. Split manifests and the run plan were pushed after training had started but before any test inference. All 30 checkpoints (`8592f3a`) and the evaluation code (`1bc3851`) were pushed before test inference started. Push times were retrieved from the GitHub server and archived. This is not an external preregistration, and the official test images were known from earlier work.

## 3 Results

### 3.1 H1: the gap belongs to the split

All 30 runs finished on the first attempt. R80 was 11.29 % for the official models and 0.63 % for the re-split models. The mean contrast was **+10.66 percentage points**. All 25 contrasts were positive (range 9.30 to 11.61). The uncertainty ranges were 10.07 to 11.26 across seeds, 10.13 to 11.20 across splits and 7.29 to 14.41 for the grouped bootstrap. The prespecified support rule was met.

Specificity at 0.5 fell from 93.7 % (calibration) to **49.0 %** (test) on the official split but stayed at 92.5 % → **92.3 %** after re-splitting (Figure 1A). Re-splitting came at a cost in sensitivity: 99.7 % (official) versus 97.5 % (re-split).

![Figure 1](../reports/original_512/thoraxis_30/paper_figure.png)

*Figure 1. A: Specificity on each model's calibration set and test set. B: False alarms among normal test images accepted by the fixed confidence threshold. Thin lines and dots are individual models; thick lines and bars are model means.*

### 3.2 H2: confidence does not catch the errors

With the fixed threshold, the official models accepted 68.5 % of test images and the re-split models 78.6 %. The threshold rejected 76.1 % of false alarms on the official split, but it also rejected 68.0 % of correctly classified normal images (re-split: 89.8 % and 27.1 %). Of the normal images that it accepted, **43.8 %** were false alarms on the official split, compared with **1.1 %** after re-splitting (Figure 1B). Among accepted pneumonia images, errors were rare in both arms (0.1 % and 0.3 %).

Within the re-split test sets, normal images that originally came from the official test set remained harder: specificity 72.4 % versus 95.7 % for normal images from the official training set (29 to 37 versus 194 to 202 normal images per test set, so the first value is imprecise).

### 3.3 Origin is visible in the image

The source classifier separated official-test from official-training normal images with out-of-fold AUROC **0.869** (grouped bootstrap 95 % range 0.844 to 0.891; 1,579 images, 231 from the official test set). All five source models selected the last epoch, so this value is likely a lower bound.

The origin score correlated with the pneumonia logit on normal test images: mean ρ 0.24 (official) and 0.58 (re-split). The correlation persisted within the official-training origin (ρ 0.52), so it is not only a mixing artefact. After controlling for image size (post hoc), the correlations were 0.44 and 0.61.

### 3.4 Resize kernel (exploratory)

Switching from Lanczos to bilinear resizing changed 22 to 26 of 618 decisions per official model. It raised official R80 by 4.5 percentage points (bootstrap 3.0 to 6.2) and lowered official specificity by 10.2 points. For re-split models the R80 change was 0.1 points (−0.04 to 0.31), specificity fell by 1.5 points and 3 to 13 decisions changed.

## 4 Discussion

### 4.1 Main findings

On the Kermany benchmark, the low specificity of a carefully trained model is mostly a property of the official split. With identical training, re-splitting the same images by patient group removed almost the whole calibration-to-test drop in specificity. Confidence-based rejection, tuned on data from the training source, did not catch the false alarms caused by this shift. In the official arm, almost half of the normal images that the model "trusted" were wrong. Models working under the shift were also more sensitive to a small preprocessing change.

### 4.2 Possible explanations

The official-test normal images differ systematically from the official-training normal images, and a CNN can detect this difference. Images that look more like official-test images receive higher pneumonia scores, and this holds within one origin and after controlling for image size. Plausible but untested explanations include differences in patient age, acquisition settings or label boundaries: some official-test "normal" images may be borderline cases. We have no age, device or second-reader data to separate these explanations. Part of the gap remains after mixing: official-test normals stay harder (72.4 % versus 95.7 % specificity) even when similar images are in the training data.

### 4.3 Implications

1. Specificity and selective-prediction results on the official Kermany test set measure transfer across this particular split, not clinical specificity.
2. A rejection threshold must be validated on data that contain the shift it is meant to catch. Calibration data from the training source can give a false sense of safety.
3. The resize kernel is part of the model. Deployment code, for example a mobile app, must match training preprocessing exactly.

### 4.4 Limitations

- Re-splitting changes training and test composition at the same time, so the split effect is not a causal effect of origin alone.
- Filename groups are not confirmed patients; repeated images of one child could inflate agreement.
- The official test images were known from earlier analyses; the study is prespecified but not externally preregistered.
- 16 of 30 medical models and all five source models chose the last allowed epoch; longer training was not tested.
- Five re-splits overlap and share one set of official reference models; they do not represent all possible splits.
- One architecture, one resolution and one dataset. No clinical validation.
- **External validation is pending.** A protocol and an offline evaluation script for the official VinDr-PCXR test set (1,397 paediatric radiographs, another hospital) are published (`fdd4ff5`, `4f3e47f`). Under the PhysioNet data use agreement the data cannot be processed in our cloud environment, so the run must happen on a local machine. It will test whether re-split models also transfer better to an independent hospital.

## Data and code availability

Code, protocols, split manifests, all 30 checkpoints, all test predictions and the push-time records are available at https://github.com/paploooov/medical-ai-reliability-lab. All numbers in this draft are recomputed from the saved predictions by `scripts/build_thoraxis_paper_numbers.py` (output `reports/original_512/thoraxis_30/paper_numbers.json`); Figure 1 is drawn by `scripts/plot_thoraxis_paper.py`. Stage reports: `docs/THORAXIS_H1_H2.md`, `docs/THORAXIS_ETAPPE3.md`.

## Use of AI tools

Code, analyses and text drafts were produced with AI coding agents (OpenAI Codex and Anthropic Claude). The research question, the decisions at each stage gate and the review of results were made by the project lead and are recorded in `docs/ENTSCHEIDUNGEN.md`. Every headline number was recomputed independently from saved predictions.

## References

- DeGrave AJ, Janizek JD, Lee S-I. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence* 2021;3:610–619. doi:10.1038/s42256-021-00338-7
- Geifman Y, El-Yaniv R. SelectiveNet: a deep neural network with an integrated reject option. *ICML* 2019. https://proceedings.mlr.press/v97/geifman19a.html
- Geirhos R, Jacobsen J-H, Michaelis C, et al. Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2020;2:665–673. doi:10.1038/s42256-020-00257-z
- Hendrycks D, Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR* 2017. arXiv:1610.02136
- Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. *ICCV* 2019. arXiv:1905.02244
- Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell* 2018;172:1122–1131. doi:10.1016/j.cell.2018.02.010
- Kermany D, Zhang K, Goldbaum M. Labeled optical coherence tomography (OCT) and chest X-ray images for classification. Mendeley Data, v2, 2018. doi:10.17632/rscbjbr9sj.2
- Ovadia Y, Fertig E, Ren J, et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS* 2019. arXiv:1906.02530
- Yang J, Shi R, Wei D, et al. MedMNIST v2 – a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 2023;10:41. doi:10.1038/s41597-022-01721-8
- Zech JR, Badgeley MA, Liu M, et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLOS Medicine* 2018;15:e1002683. doi:10.1371/journal.pmed.1002683

*Reporting follows TRIPOD+AI (Collins et al., BMJ 2024;385:e078378) where applicable; a completed checklist is still to be added as an appendix.*

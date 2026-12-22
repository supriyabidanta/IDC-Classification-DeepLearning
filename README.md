# Breast cancer patch classification with patient-level testing

This project classifies small breast tissue images as invasive ductal carcinoma (IDC+) or not (IDC−). It compares a CNN on the original images, the same CNN on SVD-compressed images, and a two-input CNN that sees both.

**Main result: combining the original and SVD images did not help.** The plain CNN had the highest average AUC, 0.92, on patients it had never seen, and beat the combined model in all five folds.

## Results

Average and standard deviation over five folds. Every patient is in the test set once, and never in the training and test sets of the same fold.

| Model | AUC | Balanced accuracy | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| CNN, original images | **0.920 ± 0.021** | 0.826 ± 0.027 | 0.822 ± 0.077 | 0.639 ± 0.190 | 0.824 ± 0.137 |
| CNN, SVD images | 0.913 ± 0.017 | 0.818 ± 0.022 | 0.832 ± 0.046 | 0.656 ± 0.162 | 0.780 ± 0.137 |
| Two inputs, original + SVD | 0.902 ± 0.012 | 0.809 ± 0.025 | 0.823 ± 0.037 | 0.625 ± 0.138 | 0.774 ± 0.132 |
| Two inputs, original twice (control) | 0.897 ± 0.007 | 0.814 ± 0.027 | 0.820 ± 0.042 | 0.620 ± 0.137 | 0.791 ± 0.143 |
| Darkness of the patch, no model | 0.819 ± 0.041 | | | | |

- Always answering IDC− would give an accuracy of 0.76, so AUC and balanced accuracy say more here.
- Ranking patches by how dark they are already gives an AUC of 0.82, because tumour areas hold more dark-stained nuclei. The CNN adds about 0.10 to that.
- The control has the same size as the combined model but gets the original image twice. The two score about the same, so the SVD images add little information.
- Precision and recall change a lot between folds. With 31 patients, results depend on who is in the test set.

The scores for each fold are in `results/`.

## Data

`Images/` has 32,173 patches from 31 patients, 23% of them IDC+. They are part of the public [Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) dataset. The code skips 319 patches that were cut off at the slide edge and are not 50×50 pixels.

## Method

- **Split:** five folds, grouped by patient. Some training patients are set aside in each fold for validation.
- **Model choice:** the validation patients decide when to stop training and which threshold to use. The test patients are only used for the final score.
- **Imbalance:** IDC+ patches get a higher weight in the loss. Training patches are flipped and rotated at random.
- **SVD images:** each colour channel is rebuilt from its 10 largest components.

## What changed from the 2024 notebook

`BreastCancerDetection-64.ipynb` is the original version and is kept as a record. This README used to report its AUC of up to 0.95, but those scores were not reliable:

- Patches from the same patient were in both the training and test sets.
- The test set was also used to choose when to stop training.
- The single-input models trained on one batch per epoch, while the two-input model trained on all the data. That made the combination look better than it was.
- The SVD images kept 50 components of images that started at 50×50 pixels, so they were almost the same as the originals.
- The GAN images turned almost black because of a scaling mistake, and some were in the test set.

The GAN and ResNet50 experiments have not been repeated.

## Run it

```bash
git clone https://github.com/supriyabidanta/IDC-Classification-DeepLearning.git
cd IDC-Classification-DeepLearning
pip install -r requirements.txt

python -m pytest             # quick checks
python train.py              # all four models and five folds
python summarize.py results  # results table
python baseline.py           # score by darkness alone
```

The full run took about an hour on four CPU cores, with four runs at a time. Use `--experiments` and `--folds` to run a part of it.

## Limitations

- 31 patients is a small sample, and all patches come from one dataset.
- Each model was trained once per fold, for at most eight epochs, with no tuning.
- The single-input and two-input models also differ in their final layers, so the gap between them is not only about the number of inputs.
- Stain differences between slides are not corrected.
- This is a research exercise and not a diagnostic tool.

## Author

Supriya Bidanta, Indiana University Bloomington

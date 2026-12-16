# Computer Vision

Assignments for the **Computer Vision** course (a.y. 2025/26), University of Palermo.

The repository contains three self-contained projects, each with its source code, the assignment text, and a written report (a Beamer slide deck, in Italian) in its `relazione/` folder. The first one is a classical, optimisation-based registration problem; the other two tackle the same task — classifying aerial scenes from the 21-class **UC Merced Land Use** dataset — with, respectively, a hand-crafted Bag-of-Visual-Words pipeline and a deep residual CNN.

| # | Assignment | Task | Key techniques | Headline result | Report |
|---|---|---|---|---|---|
| 1 | [`01-image-registration`](01-image-registration) | Multimodal image registration (thermal ↔ RGB aerial images) | Mutual information, multi-scale optimisation, Nelder–Mead / Powell / BFGS | Nelder–Mead, 64 bins: **4.95 px** mean translation error and **0.04°** mean rotation error on the validation set | [`main.pdf`](01-image-registration/relazione/main.pdf) |
| 2 | [`02-bag-of-visual-words`](02-bag-of-visual-words) | Aerial scene classification with a shallow pipeline | SIFT, MiniBatchKMeans vocabulary, BoVW histograms, SVM / Random Forest / Logistic Regression | SVM (RBF), K = 500: **F1 = 0.734** (3-fold CV) | [`main.pdf`](02-bag-of-visual-words/relazione/main.pdf) |
| 3 | [`03-cnn-scene-classification`](03-cnn-scene-classification) | Aerial scene classification with a deep network | Custom residual CNN (Keras), pre-training on AID, fine-tuning on UC Merced | Pre-train + fine-tune: **F1 = 0.917** on the test set | [`main.pdf`](03-cnn-scene-classification/relazione/main.pdf) |

Each assignment folder also has its own README describing the files and how to run them.

## Assignments in detail

### 1. Multimodal image registration

**Goal.** Given a reference image and a moving image acquired by different sensors (one thermal, one RGB), estimate the rigid transformation (translation + rotation, 3 parameters) that aligns them, by maximising their **mutual information**: `T* = argmax_T MI(I_R, T(I_M))`.

**What was implemented.**
- Mutual information computed from scratch via the 2-D joint histogram and the marginal/joint entropies.
- A multi-scale (5-level) coarse-to-fine optimisation with Gaussian blurring to smooth the MI surface, warping with `cv2.warpAffine` (bilinear interpolation).
- A grid search over the number of histogram bins (64 / 128 / 256) and the optimiser (Powell, Nelder–Mead, BFGS) on the validation set, followed by a single evaluation of the best configuration on the test set.

**Findings.**
- Nelder–Mead with 64 bins gave the best validation results; accuracy degrades as the bin count grows, since the coarse pyramid levels have too few pixels to fill finer histograms.
- BFGS is unsuited to this non-smooth objective (identical results regardless of bins); Powell often falls outside the correct basin of attraction.
- On the test set, 6 of 8 pairs are registered accurately. The two failures share the same reference image, whose MI surface is not informative enough.

**Deliverables.** Code, aligned and difference images for each test pair, and a slide report with quantitative tables, qualitative results and MI-versus-iteration plots.

### 2. Bag-of-Visual-Words scene classification

**Goal.** Classify aerial images into 21 classes without deep learning, using a Bag-of-Visual-Words representation and a shallow classifier.

**What was implemented.**
- A visual vocabulary of K words learned with MiniBatchKMeans on L2-normalised SIFT descriptors extracted from **AID** images (labels unused), built once and cached to disk.
- Each **UC Merced** image is encoded as a normalised histogram of its descriptors' nearest visual words.
- SVM (RBF), Random Forest and Logistic Regression, tuned by grid search with stratified 3-fold cross-validation, for K ∈ {50, 100, 500, 1000}.
- A prediction script that classifies any new image with the best saved model.

**Findings.**
- SVM (RBF) is consistently the best classifier; the best configuration is **K = 500** (F1 = 0.734, accuracy = 0.737). Going to K = 1000 gives no further gain.
- Random Forest is the weakest on these sparse histograms.

### 3. Residual CNN scene classification

**Goal.** Improve on the previous approach with a convolutional network, and compare two training strategies.

**What was implemented.**
- A residual network written from scratch in TensorFlow-Keras (no predefined ResNet): a custom residual block, 4 stages with 32→256 filters, global max pooling (average pooling was not allowed), and an MLP head with batch normalisation and dropout. 128×128 inputs, about 1.3 M parameters. All image handling is done with OpenCV.
- **Strategy 1:** supervised pre-training on AID (30 classes), then partial fine-tuning on UC Merced (last two residual blocks and the classifier unfrozen, lower learning rate).
- **Strategy 2:** training from scratch directly on UC Merced.
- Fixed stratified 70/15/15 split shared by both strategies, data augmentation on the training set only, and early stopping everywhere.
- A top-3 inference script for single images.

**Findings.**

| | Validation F1 | Validation accuracy |
|---|---|---|
| Strategy 1: pre-train + fine-tune | **0.949** | 0.949 |
| Strategy 2: from scratch | 0.846 | 0.848 |

Strategy 1 was selected on validation F1 (about +10 points) and reaches **accuracy 0.965 / F1 0.917 on the test set**. Transfer from AID is clearly beneficial given the small size of UC Merced.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13:

```bash
uv sync
```

Run the scripts from inside the folder of the assignment you are working on, for example:

```bash
cd 03-cnn-scene-classification
uv run python inference.py images/airplane.jpg
```

## Datasets

The datasets are not included in the repository:

- **AID** and **UC Merced Land Use** (assignments 2 and 3) are downloaded automatically with `kagglehub` the first time you run the code.
- The assignment 1 dataset was provided by the course; place it in `01-image-registration/DATASET/` (see that assignment's README for the expected layout).

## License

Released under the [MIT License](LICENSE).

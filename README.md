# Indonesian Sentiment Analysis with RNN and LSTM

Comparing a vanilla RNN (`SimpleRNN`) and an LSTM on 3-class Indonesian sentiment classification (negative / neutral / positive), using the SmSA dataset from the IndoNLU benchmark.

**Course:** Deep Learning | **Author:** Reydeuss
**Notebook:** [`GSLC_2_Deep_Learning.ipynb`](GSLC_2_Deep_Learning.ipynb) (Google Colab, GPU runtime)

## Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#6-references)

---

## 1. Introduction

Recurrent neural networks process sequences one step at a time and carry a hidden state forward, which makes them a natural fit for text, where meaning depends on word order and context. A vanilla RNN can model order but struggles to retain information across longer spans because gradients vanish during training. The LSTM adds gated memory (input, forget, and output gates) to address this.

This project applies both architectures to a real text classification task and compares them under an identical protocol: same architecture apart from the recurrent layer, same data splits, same training rules, and multiple random seeds.

## 2. Case Description

**Problem.** Organisations receive more user comments and reviews than they can read manually. Automatic sentiment classification lets them track complaints and praise at scale. Indonesian is a lower-resource language than English, and informal online text (slang, abbreviations, mixed English) makes the task harder.

**Task.** 3-class sequence classification. The input is a short Indonesian text; the output is a probability distribution over negative, neutral, and positive.

**Question.** Does an LSTM outperform a vanilla RNN on this task, and by how much?

**Evaluation.** Accuracy and macro-F1 on a held-out test set. Macro-F1 is reported because the classes are imbalanced and accuracy alone can hide weak performance on minority classes. A majority-class predictor is included as a reference point.

## 3. Data Description

**Dataset.** SmSA (Sentence-level Sentiment Analysis) from the [IndoNLU benchmark](https://github.com/IndoNLP/indonlu). It contains Indonesian comments and reviews collected from multiple online platforms and annotated by Indonesian linguists with three labels: positive, neutral, negative.

**Files used.** Loaded directly from the IndoNLU repository (`dataset/smsa_doc-sentiment-prosa/`): `train_preprocess.tsv` for training and `valid_preprocess.tsv` for testing. The official test file has masked labels, so the official validation file serves as the test set here.

**Class distribution (original training file, 11,000 rows).**

| Class | Rows |
|---|---|
| positive | 6,416 |
| negative | 3,436 |
| neutral | 1,148 |

In the test set the positive class makes up 58.3% of rows (this is the accuracy of the majority-class baseline).

**Preprocessing and splits.**

- **Undersampling:** every class in the training file was randomly reduced to the size of the smallest class (1,148 each, 3,444 rows total, about 31% of the original). The test set was not rebalanced.
- **Stratified 80/20 split:** the balanced training data is split into a fit set and a validation set (919 / 918 / 918 rows per class in the fit set). Validation is used for early stopping only.
- **Vectorisation:** a Keras `TextVectorization` layer (10,000-token vocabulary, sequences padded or truncated to 100 tokens), fitted on the fit set only so that validation text does not leak into the vocabulary. Text is lowercased by default; no stemming or other cleaning was applied.
- **Labels:** mapped to integers (negative=0, neutral=1, positive=2).

## 4. Performance Analysis

### 4.1 Setup

- **Architecture:** `TextVectorization → Embedding(10000, 64, mask_zero=True) → SimpleRNN(64) | LSTM(64) → Dense(3, softmax)`. `mask_zero=True` makes the recurrent layer ignore padding tokens.
- **Training:** Adam, sparse categorical cross-entropy, batch size 128, up to 15 epochs with early stopping on validation loss (patience 2, best weights restored).
- **Protocol:** 3 seeds (0, 1, 2) per model; the test set is used only for final scoring.

### 4.2 Results

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) | Time per run |
|---|---|---|---|
| Majority baseline | 0.583 | 0.246 | n/a |
| RNN | 0.764 ± 0.039 | 0.708 ± 0.053 | 30 s |
| LSTM | 0.821 ± 0.007 | 0.785 ± 0.003 | 5 s |

Std is the population standard deviation over 3 seeds.

**Per-seed results.**

| Model | Seed | Accuracy | Macro-F1 | Epochs run |
|---|---|---|---|---|
| RNN | 0 | 0.710 | 0.633 | 5 |
| RNN | 1 | 0.785 | 0.744 | 6 |
| RNN | 2 | 0.798 | 0.748 | 6 |
| LSTM | 0 | 0.829 | 0.789 | 7 |
| LSTM | 1 | 0.812 | 0.782 | 6 |
| LSTM | 2 | 0.822 | 0.784 | 9 |

![Training curves and confusion matrices (seed 0)](figures/curves_confusion.png)

![Mean and per-seed accuracy and macro-F1](figures/bars.png)

*The bar chart's y-axis starts at 0.6, which visually exaggerates differences.*

**Per-class recall (seed 0, row-normalised confusion matrix).**

| Model | Negative | Neutral | Positive |
|---|---|---|---|
| RNN | 0.49 | 0.82 | 0.81 |
| LSTM | 0.78 | 0.88 | 0.84 |

### 4.3 Analysis

**Comparison.** The LSTM outperformed the RNN on all three seeds (mean accuracy 0.821 vs 0.764, macro-F1 0.785 vs 0.708), and the seed ranges do not overlap. Most of the gap comes from RNN instability: its accuracy standard deviation is 0.039 against 0.007 for the LSTM, and the per-seed accuracy gap ranges from 11.9 points (seed 0) to about 2.5 points (seeds 1 and 2). On the more stable RNN seeds the two models are much closer.

**Training behaviour.** Both models overfit. On seed 0, validation loss was lowest at epoch 3 for the RNN and epoch 5 for the LSTM, after which training accuracy kept rising (about 0.98) while validation accuracy stalled or fell (RNN about 0.70, LSTM about 0.86-0.88). Early stopping restored the best weights in every run.

**Speed.** The RNN took longer per run (about 30 s vs 5 s). This is probably an implementation effect: Keras can use a fused cuDNN kernel for LSTM but not for SimpleRNN. It was not profiled, so it should not be read as an inherent architectural difference.

**Per-class errors.** Neutral recall was the highest or near the highest for both models, and negative recall was the lowest. The RNN misclassified 39% of negative examples as neutral. Undersampling gives neutral far more weight in training than its share of the test set, which may explain this pattern; it was not tested, and precision was not inspected.

### 4.4 Limitations

- Only 3 seeds and no significance test.
- Seed 0, used for the figures, is the RNN's weakest seed, so the plots overstate the typical gap.
- Undersampling discarded about 69% of the training rows.
- The validation set is balanced while the test set is not.
- No hyperparameter tuning.
- The test set is the official validation file, so scores are not comparable to the IndoNLU leaderboard.

## 5. Coding

### 5.1 Environment

Google Colab with a GPU runtime. Libraries: TensorFlow / Keras, pandas, NumPy, scikit-learn, matplotlib.

### 5.2 Running the notebook

1. Open `GSLC_2_Deep_Learning.ipynb` in Google Colab (or upload it).
2. Set the runtime to GPU (Runtime → Change runtime type).
3. Run all cells top to bottom (Runtime → Run all). Data is downloaded from GitHub automatically; no manual upload is needed. Training takes a few minutes, most of it the SimpleRNN runs.

### 5.3 Code walkthrough

**Load data.**

```python
base = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/"
cols = ["text", "label"]
train = pd.read_csv(base + "train_preprocess.tsv", sep="\t", header=None, names=cols)
test  = pd.read_csv(base + "valid_preprocess.tsv", sep="\t", header=None, names=cols)
```

**Undersample the training data** (the original is kept for the baseline).

```python
train_full = train.copy()
min_count = train["label"].value_counts().min()
train = train.groupby("label", group_keys=False).apply(
    lambda x: x.sample(n=min_count, random_state=42))
train = train.sample(frac=1, random_state=42).reset_index(drop=True)
```

**Prepare labels and split; fit the vectoriser on the fit set only.**

```python
lab = {"negative": 0, "neutral": 1, "positive": 2}
x_tr, y_tr = train.text.astype(str).values, train.label.map(lab).values
x_te, y_te = test.text.astype(str).values, test.label.map(lab).values

x_fit, x_val, y_fit, y_val = train_test_split(
    x_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)

vec = layers.TextVectorization(max_tokens=10000, output_sequence_length=100)
vec.adapt(x_fit)
```

**Model.** The two models differ only in the recurrent layer.

```python
def build(kind, seed):
    tf.keras.utils.set_random_seed(seed)
    rnn = layers.SimpleRNN(64) if kind == "RNN" else layers.LSTM(64)
    m = models.Sequential([
        vec, layers.Embedding(10000, 64, mask_zero=True), rnn,
        layers.Dense(3, activation="softmax"),
    ])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
```

**Benchmark loop** (3 seeds per model, early stopping, test-set scoring).

```python
for kind in ["RNN", "LSTM"]:
    for seed in [0, 1, 2]:
        m = build(kind, seed)
        h = m.fit(x_fit, y_fit, validation_data=(x_val, y_val),
                  epochs=15, batch_size=128, verbose=0,
                  callbacks=[callbacks.EarlyStopping(
                      monitor="val_loss", patience=2, restore_best_weights=True)])
        pred = m.predict(x_te, verbose=0).argmax(1)
        acc, f1 = (pred == y_te).mean(), f1_score(y_te, pred, average="macro")
```

The full notebook also stores histories and predictions for plotting, computes the majority-class baseline from `train_full`, and draws the training curves, confusion matrices, and bar charts.

### 5.4 Repository structure

```
.
├── README.md
├── GSLC_2_Deep_Learning.ipynb
├── LICENSE.md
└── figures/
    ├── curves_confusion.png
    └── bars.png
```

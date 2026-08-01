# IMDb Sentiment Analysis: TF-IDF vs. BERT

A binary sentiment-classification project that compares a traditional **TF-IDF + Logistic Regression** baseline with a fine-tuned **BERT** transformer on the IMDb Large Movie Review Dataset.

The project provides a reproducible pipeline for loading the dataset, creating a shared training/validation split, training both models, evaluating them on the official test set, exporting detailed BERT predictions, and comparing the final metrics.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat&logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

---

## Full analysis

The detailed motivation, methodology, experiment design, results, interpretation, and future-work discussion are available in the project notebook:

**[Open the full analysis notebook](./project.ipynb)**

The README focuses on what the repository contains and how to run it. The notebook contains the full project report.

---

## Why this project?

Classifying a review as positive or negative is simple to describe, but the task becomes more interesting when comparing models from different eras of natural language processing.

This project asks:

- How strong is a traditional bag-of-words-style baseline on IMDb reviews?
- How much does a contextual transformer improve over that baseline?
- Can both models be evaluated using the same data split and metrics?
- What is gained in predictive performance, and what is added in computational cost?
- How can the experiment be organized into a repeatable Python pipeline?

The comparison shows the difference between statistical word-feature methods and modern contextual language modeling.

---

## Highlights

- **Binary sentiment classification** of positive and negative IMDb movie reviews
- **Shared train/validation split** used by both models for a fair comparison
- **TF-IDF features** with unigrams and bigrams
- **Logistic Regression baseline** implemented with scikit-learn
- **Fine-tuned `bert-base-uncased` model** implemented with PyTorch and Hugging Face Transformers
- **Accuracy and binary F1-score** evaluation
- **Best-checkpoint saving** based on BERT validation accuracy
- **Detailed prediction export** with class probabilities and review snippets
- **Saved JSON metrics** for repeatable reporting
- **Single pipeline command** that runs training, prediction export, and comparison
- **Jupyter notebook report** with the full analysis

---

## Project workflow

```mermaid
flowchart LR
    Dataset[IMDb Dataset] --> Utils[Data Loading and Shared Split]

    Utils --> Baseline[TF-IDF + Logistic Regression]
    Utils --> BERT[Fine-Tuned BERT]

    Baseline --> BaselineMetrics[baseline_metrics.json]
    Baseline --> BaselineModel[Saved Baseline Model]

    BERT --> BERTMetrics[bert_metrics.json]
    BERT --> BERTModel[Saved BERT Checkpoint]

    BERTModel --> Predictions[Detailed BERT Predictions]

    BaselineMetrics --> Compare[Model Comparison]
    BERTMetrics --> Compare

    Compare --> Report[comparison.txt]
    BaselineMetrics --> Notebook[Analysis Notebook]
    BERTMetrics --> Notebook
```

---

## Models

### 1. TF-IDF + Logistic Regression

The baseline transforms each review into a sparse TF-IDF feature vector and trains a Logistic Regression classifier.

Configuration:

| Setting | Value |
| --- | --- |
| Maximum features | `50,000` |
| N-gram range | `(1, 2)` |
| Features | Unigrams and bigrams |
| Stop words | scikit-learn English stop-word list |
| Maximum optimizer iterations | `1,000` |

The vectorizer is fitted only on the training partition. The same fitted vectorizer is then used to transform the validation and test reviews, preventing validation or test information from leaking into training.

### 2. Fine-tuned BERT

The transformer model fine-tunes `bert-base-uncased` for two-class sequence classification.

Configuration:

| Setting | Value |
| --- | --- |
| Base model | `bert-base-uncased` |
| Maximum sequence length | `256` tokens |
| Batch size | `16` |
| Epochs | `3` |
| Learning rate | `2e-5` |
| Optimizer | AdamW |
| Learning-rate schedule | Linear schedule with 10% warmup |
| Checkpoint rule | Best validation accuracy |

BERT can model context and word order, allowing it to represent phrases such as “not good” differently from the word “good” in isolation.

---

## Dataset

The project uses the **IMDb Large Movie Review Dataset** introduced by Maas et al.

| Split | Reviews |
| --- | ---: |
| Official training set | 25,000 |
| Official test set | 25,000 |
| Total labeled reviews | 50,000 |

The official training set is divided into:

| Project partition | Reviews |
| --- | ---: |
| Training partition | 22,500 |
| Validation partition | 2,500 |

The test set remains untouched until final evaluation.

Dataset page:

- [IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

The dataset is not included in this repository. Download and extract it locally before running the pipeline.

---

## Results

The saved experiment outputs report:

| Model | Test accuracy | Test F1-score |
| --- | ---: | ---: |
| Majority-class baseline | 50.00% | N/A |
| TF-IDF + Logistic Regression | 88.14% | 0.8817 |
| Fine-tuned BERT | 92.18% | 0.9226 |

BERT improves test accuracy by approximately **4.03 percentage points** over the TF-IDF + Logistic Regression baseline.

These values come from the saved experiment metrics. See the **[analysis notebook](./source/project_github_ready.ipynb)** for the complete interpretation and comparison with the original IMDb dataset paper.

---

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Traditional machine learning | scikit-learn |
| Deep learning | PyTorch |
| Transformer model | Hugging Face Transformers |
| Numerical operations | NumPy |
| Progress reporting | tqdm |
| Result tables | pandas |
| Model serialization | joblib |
| Experiment report | Jupyter Notebook |
| Metric storage | JSON |

---

## Project structure

The scripts currently expect the source code to be inside a directory named `source`, with the IMDb dataset one level above it.

```text
.
├── aclImdb/                          # Downloaded IMDb dataset; not included
│   ├── train/
│   │   ├── pos/
│   │   └── neg/
│   └── test/
│       ├── pos/
│       └── neg/
├── source/
│   ├── baseline.py                   # TF-IDF + Logistic Regression training
│   ├── compare.py                    # Loads and compares saved metrics
│   ├── config.py                     # Paths and experiment hyperparameters
│   ├── output.py                     # Exports detailed BERT predictions
│   ├── project.ipynb                 # Full analysis and report
│   ├── requirements.txt              # Python dependencies
│   ├── run_all.py                    # Runs the complete pipeline
│   ├── train_bert.py                 # BERT training and evaluation
│   ├── utils.py                      # Data loading, splitting, and Dataset class
│   ├── models/                       # Generated model artifacts
│   ├── outputs/                      # Generated detailed predictions
│   └── results/                      # Generated metrics and comparison files
└── README.md
```

The `models`, `outputs`, and `results` directories are created automatically by `config.py`.

---

# Local development

## Prerequisites

Install:

- Python 3.10 or newer
- Git
- An environment capable of installing PyTorch
- A CUDA-capable GPU is recommended for BERT training, but the code can fall back to CPU

Clone the repository:

```bash
git clone https://github.com/ducmanhto/NLP-sentiment-analysis.git
cd NLP-sentiment-analysis
```

---

## 1. Create a virtual environment

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

---

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r source/requirements.txt
```

PyTorch installation can vary by operating system and GPU configuration. When necessary, install the appropriate PyTorch build first and then install the remaining requirements.

---

## 3. Download the dataset

Download the IMDb dataset from Stanford:

- [IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

Extract it at the repository root so the path is:

```text
<repository-root>/aclImdb
```

The source configuration currently uses:

```python
DATA_DIR = "../aclImdb"
```

That path is resolved while commands are run from the `source` directory.

---

## 4. Run the complete pipeline

Move into the source directory:

```bash
cd source
```

Then run:

```bash
python run_all.py
```

The pipeline performs four stages:

1. Train and evaluate the TF-IDF + Logistic Regression baseline.
2. Fine-tune and evaluate BERT.
3. Generate detailed BERT prediction output.
4. Compare the final model metrics.

`run_all.py` intentionally checks that it is executed from a directory named `source`.

---

## Run individual stages

From the `source` directory:

```bash
python baseline.py
python train_bert.py
python output.py
python compare.py
```

The order matters:

- `output.py` requires the saved BERT checkpoint from `train_bert.py`.
- `compare.py` requires metric files from both training scripts.

---

## Generated files

### Results

```text
results/
├── baseline_metrics.json
├── bert_metrics.json
├── comparison.txt
└── train_val_split.npz
```

### Models

```text
models/
├── baseline_logreg.joblib
├── tfidf_vectorizer.joblib
└── bert_sentiment/
```

### Detailed predictions

```text
outputs/
└── bert_predictions.txt
```

The prediction file contains:

```text
id
true_label
pred_label
prob_neg
prob_pos
last_tokens
review_snippet
```

---

## Reproducibility

The project uses a shared random seed:

```python
SEED = 42
```

The generated training and validation indices are saved to:

```text
results/train_val_split.npz
```

Both model scripts load the same saved indices, ensuring that they use the same training and validation examples.

For a completely new split, delete `results/train_val_split.npz` before rerunning the pipeline.

Exact BERT results may still vary slightly across hardware, CUDA versions, PyTorch versions, and low-level GPU operations.

---

## Notebook usage

The notebook reads the generated metric files from the `results` directory.

To run it locally:

```bash
cd source
jupyter notebook project.ipynb
```

Run the model pipeline before executing the notebook cells so these files exist:

```text
results/baseline_metrics.json
results/bert_metrics.json
```

GitHub can render the notebook with its saved Markdown, code, tables, and outputs without executing it.

---

## Design decisions

### Why use a shared validation split?

A comparison is more meaningful when both models are trained and validated using the same examples. Saving the split prevents separate scripts from accidentally producing different partitions.

### Why keep a traditional baseline?

A strong conventional baseline shows whether the added complexity of a transformer produces a meaningful improvement. TF-IDF + Logistic Regression is fast, interpretable at the feature level, and competitive on many text-classification tasks.

### Why save the best BERT checkpoint?

The final epoch is not always the strongest one. Saving the model whenever validation accuracy improves allows final test evaluation to use the best observed validation checkpoint.

### Why keep the official test set separate?

The test set represents final, held-out evaluation. It is not used to select hyperparameters or choose checkpoints.

### Why export individual predictions?

Aggregate accuracy and F1 scores do not show which examples failed. The prediction export provides probabilities, labels, token information, and snippets that can support later error analysis.

---

## Limitations

- Reviews are truncated to a maximum of 256 BERT tokens.
- Only one BERT configuration is evaluated.
- Hyperparameters are fixed rather than selected through a systematic search.
- The output script processes predictions one review at a time, which is simple but slower than batched inference.
- Accuracy and F1 summarize performance but do not explain specific error categories.
- BERT requires substantially more time, memory, and storage than the baseline.

---

## Future work

- Compare BERT with RoBERTa, DistilBERT, or DeBERTa.
- Run systematic hyperparameter optimization.
- Add confusion matrices, precision, recall, and confidence calibration.
- Perform qualitative error analysis on sarcasm, negation, mixed sentiment, and long reviews.
- Batch the detailed prediction export for faster inference.
- Add automated tests for data loading, splitting, output formats, and metric files.
- Add command-line arguments so paths and hyperparameters can be changed without editing `config.py`.
- Record training time and hardware usage for a performance-versus-cost comparison.

---

## References

- Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. *Learning Word Vectors for Sentiment Analysis*. ACL, 2011.
- Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL, 2019.
- [IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/)

---

## What I learned

This project demonstrates how the same classification problem can be approached with two very different representations of language.

The TF-IDF baseline shows the strength of sparse statistical features and a linear classifier. BERT shows the value of transfer learning and contextual representations, while also making the computational trade-off visible.

The project also reinforced the importance of:

- keeping validation and test data separate;
- using the same split for fair model comparisons;
- saving reproducible experiment outputs;
- separating configuration, utilities, training, inference, and reporting;
- checking that written analysis matches the implementation and saved metrics.

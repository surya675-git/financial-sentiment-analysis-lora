# Financial Sentiment Analysis using LoRA

A transformer-based NLP project for classifying financial text into **Positive, Negative, and Neutral** sentiment using **DistilBERT** and **LoRA (Low-Rank Adaptation)**.

## Overview

This project fine-tunes `distilbert-base-uncased` on the **Financial PhraseBank** dataset using Parameter-Efficient Fine-Tuning (PEFT).

The model performs 3-class financial sentiment classification:

| Label | Sentiment |
| ----- | --------- |
| 0     | Positive  |
| 1     | Negative  |
| 2     | Neutral   |

## Objectives

* Perform financial sentiment classification.
* Fine-tune DistilBERT using LoRA.
* Reduce trainable parameters and memory usage.
* Evaluate the model using Accuracy, Precision, Recall, and F1.
* Perform sentiment inference on new financial text.
* Save, load, and merge LoRA weights.

## Model

**Base Model:** `distilbert-base-uncased`

**Task:** Sequence Classification

LoRA configuration:

```text
Rank (r): 16
Alpha: 32
Dropout: 0.1
Target Modules: q_lin, v_lin
```

LoRA allows efficient fine-tuning by training a small number of additional parameters instead of updating the complete transformer.

## Dataset

**Financial PhraseBank**

Configuration:

```text
sentences_allagree
```

The dataset contains financial sentences labeled as Positive, Negative, or Neutral.

Data split:

```text
80% Training
10% Validation
10% Testing
```

Random seed: `42`

## Tokenization

The project uses the DistilBERT tokenizer with:

```text
Maximum Length: 128
Padding: max_length
Truncation: Enabled
```

## Training

Training is performed using the Hugging Face `Trainer` API.

| Parameter             | Value |
| --------------------- | ----: |
| Epochs                |     5 |
| Train Batch Size      |    16 |
| Evaluation Batch Size |    32 |
| Learning Rate         |  3e-4 |
| Weight Decay          |  0.01 |
| Warmup Steps          |   100 |
| Gradient Accumulation |     2 |
| Seed                  |    42 |

The best model is selected using F1 score.

## Evaluation

The model evaluates:

* Accuracy
* Weighted Precision
* Weighted Recall
* Weighted F1

The exact test results are generated when the notebook is executed.

## Inference

The notebook includes an inference pipeline that accepts financial text and returns:

* Predicted sentiment
* Confidence score
* Class probabilities

Example:

```text
Input:
The company's revenue exceeded expectations.

Output:
Positive
```

## Model Output

The trained LoRA adapter is saved to:

```text
financial_sentiment_lora_final/
```

Model information and evaluation metrics are stored in:

```text
model_info.json
```

The notebook also demonstrates merging LoRA weights into the base model for standalone deployment.

## Technologies

* Python
* PyTorch
* Hugging Face Transformers
* PEFT
* Hugging Face Datasets
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Seaborn

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/financial-sentiment-analysis-lora.git
cd financial-sentiment-analysis-lora
pip install -r requirements.txt
```

## Run

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
financial_sentiment_analysis_lora.ipynb
```

Run the notebook cells sequentially.

## Project Structure

```text
financial-sentiment-analysis-lora/
├── financial_sentiment_analysis_lora.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Applications

Potential applications include:

* Financial news analysis
* Company announcement analysis
* Earnings report analysis
* Investor sentiment monitoring
* Financial document classification

This model is intended for NLP research and sentiment analysis, **not financial investment or trading advice**.

## Future Improvements

* Experiment with FinBERT and RoBERTa.
* Perform hyperparameter optimization.
* Train on larger financial datasets.
* Build a FastAPI inference API.
* Create a web-based sentiment analysis application.
* Compare LoRA with full fine-tuning.


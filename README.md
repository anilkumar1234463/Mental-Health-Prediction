# Mental Health Prediction Based on Social Media Text

A collaborative final-year NLP project comparing deep learning and transformer models for mental health text classification. The system classifies text into Anxiety, Depression, Normal and Suicidal categories. RoBERTa is the highest-performing model among the four notebooks included here.

## Repository files

| Notebook | Model | Recorded test accuracy |
| --- | --- | ---: |
| `01_CNN.ipynb` | 1D CNN | 73.39% |
| `02_BiLSTM_GloVe.ipynb` | Bidirectional LSTM with GloVe embeddings | 72.88% |
| `03_XLNet.ipynb` | XLNet | Approximately 88% |
| `04_RoBERTa.ipynb` | Fine-tuned RoBERTa-base | 93.35% |

Results are saved notebook outputs on 992 test examples, not independently reproduced. RoBERTa also records 93.33% macro F1. The experiments use different preprocessing and training settings; the comparison is descriptive rather than a controlled benchmark.

## Technologies

Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, PyTorch, Hugging Face Transformers and Datasets, GloVe, Matplotlib, Seaborn, LIME, deep-translator, Jupyter Notebook and Kaggle.

## Workflow

1. Load training and test data and encode class labels.
2. Prepare text, split training and validation data, and calculate class weights.
3. Tokenize text and train the CNN, BiLSTM, XLNet or RoBERTa model.
4. Evaluate predictions using classification metrics and confusion matrices.
5. Compare saved test results and select RoBERTa as the main model in this repository.
6. Explore LIME explanations, multilingual translation and confidence scores using RoBERTa.

RoBERTa defines text cleaning but tokenizes the original text column. Its severity demonstration uses a fixed label-to-level mapping (Normal, Mild, Severe, Critical), not an independently trained severity model.

## Dataset

[Mental Health Text Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/priyangshumukherjee/mental-health-text-classification-dataset)

Required CSV files: `mental_heath_unbanlanced.csv` and `mental_health_combined_test.csv`. The BiLSTM notebook additionally downloads Stanford GloVe 6B embeddings and uses `glove.6B.100d.txt`. Obtain data from the original sources and check licenses and privacy conditions before redistribution.

## How to run

### Kaggle (recommended)

Import the desired notebook, attach the dataset, verify input paths and enable GPU and internet access as needed. Run cells in order in a fresh session. BiLSTM requires the GloVe download; transformer models require pretrained model downloads. Translation requires network access.

### Local setup (suggested, not runtime-tested)

Use Python 3.10 or 3.11 in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Replace Kaggle-specific paths with local paths. Adapt shell download commands for your operating system and skip Kaggle-specific package installation cells when appropriate. Separate environments may be needed for TensorFlow and PyTorch GPU support. No trained checkpoints are supplied. Dependency versions are suggested, not a verified lockfile.

## Research context and limitations

The wider research paper, *Explainable Multi-Task Mental Health Prediction Using Domain-Adaptive RoBERTa and Ordinal Severity Modeling*, reports 94% accuracy for RoBERTa + DAPT. That implementation, a learned ordinal severity model and a Flask application are not included here. This repository presents the four supplied comparison experiments, not the entire proposed research framework.

This is an academic text classification project, not a clinical diagnosis or crisis screening tool. Confidence and fixed severity labels are not clinically validated. Dataset bias, overlap and generalization require further assessment. LIME provides approximate local explanations.

## Credits

Collaborative final-year group project. Original Kaggle notebooks:

- [RoBERTa — jahnavikukunuru](https://www.kaggle.com/code/jahnavikukunuru/mental-health-best-epoch-13-05-comparision)
- [CNN — chnagasowmyasri](https://www.kaggle.com/code/chnagasowmyasri/mental-cnn-24-04)
- [BiLSTM + GloVe — chnagasowmyasri](https://www.kaggle.com/code/chnagasowmyasri/mental-bilstm6-glove-24-04)
- [XLNet — chnagasowmyasri](https://www.kaggle.com/code/chnagasowmyasri/mental-xlnet-24-04)

Obtain teammates' permission before public redistribution. No publication status or software license is asserted.

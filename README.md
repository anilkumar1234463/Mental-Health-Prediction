# Mental Health Prediction Based on Social Media Text

A collaborative B.Tech final-year research project using Natural Language Processing (NLP) to compare deep learning and transformer models for mental health text classification. The system classifies text into Anxiety, Depression, Normal and Suicidal categories. RoBERTa is the highest-performing model among the four notebooks included here.

## Problem statement

Social media posts may contain language associated with mental health concerns. This project investigates how NLP models can classify such text and provide interpretable predictions for research purposes.

## Model comparison and notebooks

| Notebook | Model | Recorded test accuracy |
| --- | --- | ---: |
| [01_CNN.ipynb](01_CNN.ipynb) | 1D CNN | 73.39% |
| [02_BiLSTM_GloVe.ipynb](02_BiLSTM_GloVe.ipynb) | Bidirectional LSTM with GloVe embeddings | 72.88% |
| [03_XLNet.ipynb](03_XLNet.ipynb) | XLNet | Approximately 88% |
| [04_RoBERTa.ipynb](04_RoBERTa.ipynb) | Fine-tuned RoBERTa-base | 93.35% |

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

## Research paper

**Title:** Explainable Multi-Task Mental Health Prediction Using Domain-Adaptive RoBERTa and Ordinal Severity Modeling

**Associated proceedings details (from the publication agreement template):**

- Conference: ADCIS 2026
- Publisher: Springer Nature Switzerland AG
- Proceedings: Advances in Data-driven Computing and Intelligent Systems: Selected Papers from ADCIS 2026, Volume 1
- Series: Lecture Notes in Networks and Systems

Publication status and DOI have not yet been independently verified.

## Research scope and limitations

The wider research paper, *Explainable Multi-Task Mental Health Prediction Using Domain-Adaptive RoBERTa and Ordinal Severity Modeling*, reports 94% accuracy for RoBERTa + DAPT. That implementation, a learned ordinal severity model and a Flask application are not included here. This repository presents the four supplied comparison experiments, not the entire proposed research framework.

This is an academic text classification project, not a clinical diagnosis or crisis screening tool. Confidence and fixed severity labels are not clinically validated. Dataset bias, overlap and generalization require further assessment. LIME provides approximate local explanations.

## Conclusion

RoBERTa achieved the highest recorded test accuracy (93.35%) among the four models included in this repository. The experiments illustrate the potential of contextual language models and explainable AI for mental health text classification.

## Credits

## Credits

## Credits

This project was developed collaboratively by our B.Tech final-year project team as part of our academic research. We sincerely thank our project guide, faculty members, and institution for their valuable guidance and support.

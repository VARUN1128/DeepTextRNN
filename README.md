

#  Advanced Sequence Modeling with RNNs, LSTMs & Bidirectional Networks

This project presents an in-depth comparison of Recurrent Neural Network (RNN), Long Short-Term Memory (LSTM), and Bidirectional LSTM (BiLSTM) architectures for binary sequence classification using the IMDB dataset. It demonstrates advanced deep learning workflows including model benchmarking, layer customization, and result visualization.

---

##  Overview

Sequence models are critical in Natural Language Processing (NLP) and time-series prediction. This project highlights:

* How memory mechanisms in LSTMs outperform naive RNNs
* Why bidirectional contexts lead to higher performance in natural language understanding
* Training and evaluating deep sequence models with high reproducibility

---

## 🏗 Architectures Implemented

### 1. **Vanilla RNN**

* Single-directional RNN with `tanh` activation
* Short memory span, susceptible to vanishing gradients
* Acts as a baseline model

### 2. **LSTM**

* Gated architecture with forget, input, and output gates
* Retains long-term dependencies efficiently
* Mitigates vanishing gradient problems

### 3. **Bidirectional LSTM**

* Two LSTM layers: forward and backward
* Access to both past and future context in sequence
* Yields superior performance on language tasks

---

## 📊 Dataset

**IMDB Movie Reviews**

* 25,000 labeled training samples + 25,000 testing samples
* Pre-tokenized, integer-encoded sequences
* Binary classification: Positive / Negative sentiment

---

## 📦 Dependencies

```bash
pip install tensorflow matplotlib numpy
```

---

##  Project Structure

```
sequence-models-rnn-lstm-bilstm/
├── rnn_lstm_bilstm_comparison.ipynb   # Jupyter notebook with training & evaluation
├── README.md                          # Project documentation
├── outputs/                           # Training logs, plots (optional)
└── assets/                            # Architecture diagrams, visual aids (optional)
```

---

## 📈 Performance Summary

| Model              | Test Accuracy | Training Time | Params  |
| ------------------ | ------------- | ------------- | ------- |
| Vanilla RNN        | \~83%         | ⚡ Fast        | \~80K   |
| LSTM               | \~87%         | ⚠️ Moderate   | \~130K  |
| Bidirectional LSTM | \~89%         | 🐢 Slower     | \~250K+ |

> Note: These are approximate results on default IMDB split. Actual results may vary with hyperparameter tuning.

---

## 🧪 Experiments & Insights

* **Embedding Layer**: Initialized with random weights (could be swapped for GloVe or FastText)
* **Model Depth**: Each model uses a single recurrent layer followed by a dense classifier
* **Loss Function**: Binary Crossentropy with `sigmoid` activation
* **Optimizer**: Adam with learning rate 0.001
* **Padding**: Sequences padded to uniform length (e.g., 500 tokens)

---

##  Future Scope

* Integrate **Attention Mechanisms** or **Transformer blocks**
* Fine-tune pre-trained models like **BERT** or **DistilBERT**
* Expand to **multiclass classification** or **sequence generation tasks**

---

##  References

* Hochreiter & Schmidhuber, *Long Short-Term Memory*, 1997
* Graves, *Supervised Sequence Labelling with Recurrent Neural Networks*, 2012
* TensorFlow 2.x & Keras API Docs
* IMDB Sentiment Classification Dataset

---

## 👤 Author

**Varun Haridas**
AI/ML Intern @ DRDO | Deep Learning Researcher
🔗 [GitHub](https://github.com/VARUN1128) | 🔗 [LinkedIn](https://linkedin.com/in/varun-haridas)

---

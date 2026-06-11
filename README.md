# ML, DL & NLP — Learning Notebooks

A personal learning collection of **Jupyter notebooks** covering **Machine Learning**, **Deep Learning**, and **Natural Language Processing**, primarily from **CampusX / CampsX** courses.

---

## Repository Structure

```
ML_DL_NLP/
├── Complete ML by CampusX/     # Classical ML (32 notebooks)
├── Complete DL by CampsX/      # Deep learning with Keras/TensorFlow
│   ├── CNN_Project/          # Cats vs Dogs CNN + data augmentation
│   └── Tuning/               # Hyperparameter tuning with Keras Tuner
└── NLP/                        # NLP fundamentals and projects
    ├── Modelling_Evaluation/   # IMDB text classification
    ├── nlp_game_of_thrones/    # Word2Vec on GoT books
    └── NLP_Quora/              # Quora duplicate question detection (full project)
```

---

## 01 — Machine Learning (`Complete ML by CampusX`)

| Topic | Notebooks |
|-------|-----------|
| **Regression** | Linear, Ridge, Lasso, Elastic Net (from scratch + sklearn) |
| **Classification** | Logistic, KNN, Naive Bayes, Decision Tree, SVM |
| **Ensemble** | Bagging, Random Forest, AdaBoost, Gradient Boosting |
| **Unsupervised** | KMeans clustering, PCA |
| **Optimization** | Gradient descent, perceptron, softmax, polynomial logistic regression |
| **Model tuning** | Iris ensemble, cross-validation, feature importance |

**Suggested order:** regression → classification → ensemble → clustering/PCA

---

## 02 — Deep Learning (`Complete DL by CampsX`)

| Topic | Notebooks |
|-------|-----------|
| **Fundamentals** | Perceptron, backpropagation, hinge loss, vanishing gradients |
| **Training** | Batch vs stochastic GD, Xavier/He init, zero initialization |
| **Regularization** | Dropout, batch norm, L1/L2 regularization |
| **Architectures** | MNIST classification, functional API, SimpleRNN, LSTM |
| **NLP (DL)** | Integer encoding, sentiment analysis, Keras padding |
| **Transfer learning** | Feature extraction, fine-tuning, data augmentation |
| **CNN** | `CNN_Project/Cats_Dogs_CNN.ipynb`, visualising CNN filters |
| **Tuning** | `Tuning/hyperparameter_tuning.ipynb` |

### CNN dataset (not included in repo)

The Cats vs Dogs training images (`PetImages/`) are excluded because of size (~25k images). Download the dataset and place it here:

```
Complete DL by CampsX/CNN_Project/PetImages/
├── Cat/
└── Dog/
```

Sample images (`cat.jpg`, `dog.jpg`) are included for quick demos.

---

## 03 — NLP (`NLP/`)

| Topic | Notebooks / Files |
|-------|-------------------|
| **Basics** | Bag of Words, Word2Vec, POS tagging |
| **Applications** | Email spam detection (`mail_data.csv`) |
| **Evaluation** | IMDB sentiment classification (`Modelling_Evaluation/`) |
| **Project** | Game of Thrones Word2Vec (`nlp_game_of_thrones/`) |
| **End-to-end** | Quora duplicate detection (`NLP_Quora/` — API, preprocessing, models) |

---

## Quick Start

```bash
git clone https://github.com/MrMax3757/ML_DL_NLP.git
cd ML_DL_NLP

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install jupyter numpy pandas scikit-learn matplotlib seaborn
pip install tensorflow keras-tuner   # for DL notebooks
pip install nltk gensim spacy      # for NLP notebooks
```

Open any `.ipynb` file in Jupyter Lab or VS Code.

For the Quora project, see `NLP/NLP_Quora/README.md` and `requirements.txt`.

---

## Stats

| Section | Notebooks | Notes |
|---------|-----------|-------|
| Machine Learning | 32 | scikit-learn focused |
| Deep Learning | ~27 | Keras / TensorFlow |
| NLP | ~10+ | Includes one full-stack project |
| **Total** | **~71** | Educational notebooks |

---

## Notes

- This is a **learning repo**, not a production codebase.
- Large datasets and Keras Tuner trial folders are **gitignored** — regenerate locally when needed.
- Some notebook filenames retain course naming (e.g. `Day 5- NLP Word2vec...`).

---

## License

Personal learning material. Use freely for educational purposes.

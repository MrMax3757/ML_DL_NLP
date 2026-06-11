# Jupyter Notebook - Quora Duplicate Detection Complete Tutorial

## Instructions to Create the Notebook

Due to the complexity and size of a complete Jupyter notebook, here's how to create it yourself:

### Option 1: Use the Provided Python Files

1. **Create a new Jupyter notebook**:
```bash
jupyter notebook
```

2. **Create cells with the following structure**:

```python
# Cell 1: Setup and Imports
import sys
sys.path.append('..')
from preprocessing import QuestionPreprocessor
from feature_extraction import FeatureExtractor
from models import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Cell 2: Load Data
df = pd.read_csv('data/quora_questions.csv')
df.head()

# Cell 3: Preprocessing
preprocessor = QuestionPreprocessor()
df['q1_cleaned'] = df['question1'].apply(lambda x: preprocessor.preprocess(x, level='standard')['text'])
df['q2_cleaned'] = df['question2'].apply(lambda x: preprocessor.preprocess(x, level='standard')['text'])

# Cell 4: Feature Extraction
extractor = FeatureExtractor({'use_sbert_features': True})
features_list = []
for idx, row in df.iterrows():
    features = extractor.extract_all_features(row['q1_cleaned'], row['q2_cleaned'])
    features_list.append(features)
X = pd.DataFrame(features_list)

# Cell 5: Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, df['is_duplicate'], test_size=0.2)

# Cell 6: Train XGBoost
xgb_model = XGBoostModel()
xgb_model.train(X_train, y_train, X_test, y_test)

# Cell 7: Evaluate
y_pred = xgb_model.predict(X_test)
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

# Cell 8: Train Sentence-BERT
sbert_model = SentenceBERTModel()
# Use for inference

# Cell 9: Visualizations
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.show()

# Cell 10: Feature Importance
if hasattr(xgb_model.model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': xgb_model.model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    plt.barh(feature_importance['feature'][:20], feature_importance['importance'][:20])
    plt.xlabel('Importance')
    plt.title('Top 20 Most Important Features')
    plt.show()
```

### Option 2: Complete Walkthrough Notebook Structure

Create a notebook with these sections:

1. **Introduction & Setup**
   - Project overview
   - Import libraries
   - Load data

2. **Exploratory Data Analysis**
   - Data statistics
   - Question length distribution
   - Class distribution
   - Sample questions

3. **Text Preprocessing**
   - Cleaning examples
   - Lemmatization demo
   - NER extraction
   - POS tagging

4. **Feature Engineering**
   - Lexical features
   - Fuzzy features
   - Semantic features
   - Feature correlation matrix

5. **Model Training**
   - Baseline models
   - XGBoost training
   - Sentence-BERT fine-tuning
   - Ensemble model

6. **Evaluation**
   - Confusion matrix
   - ROC curve
   - Precision-Recall curve
   - Error analysis

7. **Deployment Preview**
   - API testing
   - Latency analysis
   - Production considerations

## Quick Start Template

Save this as `tutorial.ipynb`:

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Quora Duplicate Question Detection\\n\\nComplete NLP Pipeline Tutorial"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Your code here"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

## Running the Notebook

```bash
# Start Jupyter
jupyter notebook

# Or use JupyterLab
jupyter lab

# Navigate to the notebook and run cells sequentially
```

## Tips

1. **Run cells in order** - Each cell builds on previous ones
2. **Save checkpoints** - Save models after training
3. **Visualize results** - Use matplotlib and seaborn
4. **Experiment** - Try different model parameters
5. **Document** - Add markdown cells explaining your findings

## Resources

- [Jupyter Documentation](https://jupyter.org/documentation)
- [Pandas Cheat Sheet](https://pandas.pydata.org/Pandas_Cheat_Sheet.pdf)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

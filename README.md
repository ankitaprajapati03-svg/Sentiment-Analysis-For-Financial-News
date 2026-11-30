# Sentiment Analysis on Financial & General Text Data

A machine learning project built in Python that performs multi-class sentiment classification (`negative`, `neutral`, and `positive`) on text data using Natural Language Processing (NLP) preprocessing, TF-IDF feature extraction, and six supervised classification algorithms.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Text Preprocessing Pipeline](#text-preprocessing-pipeline)
- [Feature Engineering & Data Splitting](#feature-engineering--data-splitting)
- [Models Trained & Evaluated](#models-trained--evaluated)
- [Model Performance Comparison](#model-performance-comparison)
- [Custom Prediction Function](#custom-prediction-function)
- [Tech Stack & Libraries](#tech-stack--libraries)
- [How to Run](#how-to-run)
- [Limitations & Future Scope](#limitations--future-scope)

---

## 🎯 Project Overview
The objective of this project is to classify text sentences/reviews into three sentiment categories—**Negative**, **Neutral**, and **Positive**—and systematically compare the performance of six classic machine learning classifiers. The workflow covers end-to-end data cleaning, NLP text normalization, TF-IDF vectorization, model evaluation via accuracy, classification reports, and confusion matrices, as well as an interactive inference function for custom inputs.

---

## 📊 Dataset Description
- **Source File:** `all-data.csv` (encoded in `latin1`)
- **Initial Shape:** `4,846` rows × `2` columns (`sentiment`, `text`)
- **Missing Values:** None (`0` null values across both columns)
- **Duplicates Removed:** `6` duplicate rows dropped
- **Empty Post-Cleaning Rows Removed:** `1` row removed after stopword/punctuation filtering, resulting in **`4,839` clean samples**

### Class Distribution (After Deduplication)
| Sentiment Class | Encoded Label | Sample Count | Share (%) |
| :--- | :---: | :---: | :---: |
| **Neutral** | `1` | 2,873 | 59.36% |
| **Positive** | `2` | 1,363 | 28.16% |
| **Negative** | `0` | 604 | 12.48% |

> **Note:** The dataset exhibits noticeable class imbalance, with **Neutral** statements making up nearly 60% of the records.

---

## 🔍 Exploratory Data Analysis (EDA)
During EDA, the following checks and visualizations were performed:
1. Inspected dataset dimensions (`df.shape`) and data types (`df.info()`).
2. Identified and removed duplicate entries (`df.duplicated().sum()`).
3. Analyzed target class distribution using `.value_counts()` and visualized class frequencies with a `seaborn.countplot()`.

---

## 🧹 Text Preprocessing Pipeline
Each text entry is normalized via a custom `clean_text()` pipeline before vectorization:
1. **Lowercasing:** Converts all characters to lowercase (`text.lower()`).
2. **Digit Removal:** Strips numerical digits using regex (`re.sub(r'\d+', '', text)`).
3. **Punctuation Removal:** Removes non-alphanumeric and non-whitespace characters (`re.sub(r'[^\w\s]', '', text)`).
4. **Whitespace Normalization:** Collapses extra spaces and trims leading/trailing whitespace.
5. **Stopword Removal:** Filters out standard English stopwords using `nltk.corpus.stopwords`.
6. **Stemming:** Reduces words to their root forms using NLTK's `PorterStemmer`.

---

## ⚙️ Feature Engineering & Data Splitting
- **Label Encoding:** Target categories (`negative`, `neutral`, `positive`) are mapped to integer labels (`0`, `1`, `2`) using `LabelEncoder`.
- **Train-Test Split:** `80%` training set and `20%` test set (`968` test samples) using `train_test_split(..., test_size=0.2, random_state=42)`.
- **Vectorization:** Converted cleaned text into numerical feature matrices using `TfidfVectorizer()` (`fit_transform` on training data, `transform` on test data).

---

## 🤖 Models Trained & Evaluated
Six supervised classification models from `scikit-learn` were trained and evaluated using **Accuracy**, **Precision/Recall/F1-Score (`classification_report`)**, and **Confusion Matrices (`seaborn.heatmap`)**:

1. **Random Forest Classifier** (`RandomForestClassifier`)
2. **Logistic Regression** (`LogisticRegression`)
3. **Support Vector Machine** (`SVC`)
4. **Decision Tree Classifier** (`DecisionTreeClassifier`)
5. **Multinomial Naive Bayes** (`MultinomialNB`)
6. **K-Nearest Neighbors** (`KNeighborsClassifier`)

---

## 📈 Model Performance Comparison

| Rank | Model | Test Accuracy | Macro F1-Score | Weighted F1-Score |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **Random Forest** | **75.21%** (`0.7521`) | **0.66** | **0.73** |
| **2** | **Logistic Regression** | **73.45%** (`0.7345`) | 0.62 | 0.71 |
| **3** | **Support Vector Machine (SVM)** | **72.42%** (`0.7242`) | 0.61 | 0.69 |
| **4** | **Decision Tree** | **70.87%** (`0.7087`) | 0.65 | 0.71 |
| **5** | **Multinomial Naive Bayes** | **67.36%** (`0.6736`) | 0.44 | 0.61 |
| **6** | **K-Nearest Neighbors (KNN)** | **66.94%** (`0.6694`) | 0.58 | 0.66 |

<img width="632" height="607" alt="image" src="https://github.com/user-attachments/assets/f106b8ef-3407-413e-8a14-0f3c5d3232d8" />

### Key Takeaways
- **Best Overall Performer:** **Random Forest** achieved the highest test accuracy (**75.21%**) and highest weighted F1-score (**0.73**), followed closely by **Logistic Regression** (**73.45%**) and **SVM** (**72.42%**).
- **Impact of Class Imbalance:** Most models achieved high recall on the majority `neutral` class (`0.80–0.98`), while recall on the minority `negative` class was lower—particularly for `MultinomialNB` (`0.03` recall) and `LogisticRegression` (`0.34` recall).

---

## 💬 Custom Prediction Function
The notebook includes an interactive inference helper `predict_sentiment(text)` that preprocesses raw user input, transforms it using the fitted TF-IDF vectorizer, and returns the predicted sentiment label:

```python
def predict_sentiment(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = lr_model.predict(vectorized)
    sentiment = label_encoder.inverse_transform(prediction)[0]
    return sentiment
```

---

## 🛠️ Tech Stack & Libraries
- **Language:** Python 3
- **Environment:** Google Colab / Jupyter Notebook (`P| Sentiment Analysis.ipynb`)
- **Data Manipulation:** `numpy`, `pandas`
- **NLP & Text Processing:** `re`, `nltk` (`stopwords`, `PorterStemmer`)
- **Machine Learning:** `scikit-learn` (`LabelEncoder`, `train_test_split`, `TfidfVectorizer`, `LogisticRegression`, `KNeighborsClassifier`, `SVC`, `MultinomialNB`, `DecisionTreeClassifier`, `RandomForestClassifier`, `metrics`)
- **Data Visualization:** `matplotlib`, `seaborn`

---

## 🚀 How to Run
1. **Clone or open the notebook** (`P| Sentiment Analysis.ipynb`) in **Google Colab** or **Jupyter Notebook**.
2. **Install dependencies** (if running locally):
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn nltk
   ```
3. **Upload the dataset:** Ensure `all-data.csv` is placed in the working directory (or `/content/all-data.csv` in Google Colab).
4. **Run all cells** sequentially to preprocess the data, train all six models, view evaluation metrics/heatmaps, and test custom reviews.

---

## 🔮 Limitations & Future Scope
- **Handling Negations in Stopwords:** Standard NLTK English stopwords remove words like `"not"`, `"no"`, and `"very"`, which can flip sentiment polarity (e.g., `"very bad"` losing `"very"` or `"not good"` becoming `"good"`). Customizing the stopword list to preserve negation words will improve accuracy.
- **Addressing Class Imbalance:** Applying class weighting (`class_weight='balanced'`), oversampling (SMOTE), or stratified splitting can boost recall for the underrepresented `negative` class.
- **Model & Feature Upgrades:** Experimenting with TF-IDF n-grams (`ngram_range=(1, 2)`), hyperparameter tuning (`GridSearchCV`), or transformer-based models (such as FinBERT or DistilBERT) can further improve classification performance.

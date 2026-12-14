# 📩 SMS Spam Classifier

An end-to-end Machine Learning project that classifies SMS messages as **Spam** or **Ham (Normal)** using Natural Language Processing (NLP) and Multinomial Naive Bayes.

The project includes data preprocessing, TF-IDF feature extraction, model comparison, hyperparameter tuning, evaluation visualizations, and an interactive Streamlit web application.

## ✨ Features

- SMS dataset exploration and analysis
- Text cleaning and preprocessing
- TF-IDF feature extraction
- Multinomial Naive Bayes classification
- Logistic Regression comparison
- Hyperparameter tuning using GridSearchCV
- 5-fold stratified cross-validation
- Model evaluation and confusion matrix
- Interactive Streamlit web interface
- Message history

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## 📂 Project Structure

```text
SMS-Spam-Classifier/
│
├── data/
│   ├── SMSSpamCollection
│   └── cleaned_sms.csv
│
├── graphs/
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── spam_performance.png
│
├── models/
│   └── sms_spam_model.joblib
│
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_text_preprocessing.py
│   ├── 03_tfidf_vectorization.py
│   ├── 04_model_training.py
│   ├── 05_test_model.py
│   ├── 06_model_improvement.py
│   ├── 07_model_comparison.py
│   ├── 08_cross_validation.py
│   ├── 09_save_model.py
│   └── 10_model_visualizations.py
│
├── src/
│   └── predict.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747

## 🤖 Machine Learning Workflow

1. Load and explore the dataset.
2. Clean and preprocess SMS messages.
3. Convert text into numerical features using TF-IDF.
4. Train Multinomial Naive Bayes and Logistic Regression models.
5. Compare model performance.
6. Tune hyperparameters using GridSearchCV.
7. Evaluate the selected model.
8. Save the trained pipeline using Joblib.
9. Build an interactive Streamlit application.

## 📈 Model Performance

The selected model was Multinomial Naive Bayes with `alpha=0.1`.

Development holdout results:

| Metric | Score |
|---|---:|
| Accuracy | 98.48% |
| Spam Precision | 100% |
| Spam Recall | 89% |
| Spam F1-score | 94% |

5-fold cross-validation best average spam F1-score: **0.9459**.

*Note: The development holdout was used during earlier model experiments and is not an untouched final test set.*

## 📉 Visualizations

### 1. Dataset Class Distribution

![Class Distribution](graphs/class_distribution.png)

### 2. Model Comparison

![Model Comparison](graphs/model_comparison.png)

### 3. Confusion Matrix

![Confusion Matrix](graphs/confusion_matrix.png)

### 4. Spam Detection Performance

![Spam Performance](graphs/spam_performance.png)

## 🚀 Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd SMS-Spam-Classifier
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## 💻 Command-Line Prediction

You can also run the prediction script:

```bash
python src/predict.py
```

## 🎯 Project Objective

The objective of this project is to understand and implement an end-to-end text classification workflow using Machine Learning and NLP.

It demonstrates practical skills in Python programming, data preprocessing, feature extraction, model evaluation, hyperparameter tuning, and application development.

## 👩‍💻 Author

B.Tech Artificial Intelligence and Machine Learning Student

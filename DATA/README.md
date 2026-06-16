# Email Spam Detection Model

## Overview

This project is a Machine Learning-based Email Spam Detection system that classifies emails as **Spam** or **Ham (Not Spam)**.

The model uses:

* CountVectorizer for text feature extraction
* Multinomial Naive Bayes for classification
* Scikit-learn for model training and evaluation

## Dataset

The dataset contains:

* `email_text` : Email content
* `label` : Spam or Ham

## Technologies Used

* Python
* Pandas
* Scikit-learn

## Machine Learning Pipeline

1. Load email dataset
2. Convert text into numerical features using CountVectorizer
3. Split data into training and testing sets
4. Train a Multinomial Naive Bayes model
5. Evaluate model performance using Accuracy Score

## Project Structure

```text
email-spam-detection-model/
│
├── DATA/
│   └── email.csv
├── main.py
└── README.md
```

## Installation

```bash
git clone https://github.com/Sujeet-Hole/email-spam-detection-model.git
cd email-spam-detection-model
pip install pandas scikit-learn
```

## Run the Project

```bash
python main.py
```

## Output

The model predicts whether an email is spam or not and displays the classification accuracy on the test dataset.

## Future Improvements

* Text preprocessing (stopword removal, stemming)
* TF-IDF feature extraction
* Hyperparameter tuning
* Model deployment using Flask or FastAPI

## Author

Sujeet Hole

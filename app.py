

# Email Spam Prediction Flask API
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import os
import pickle


from flask import render_template_string
app = Flask(__name__)
@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    message = ''
    if request.method == 'POST':
        message = request.form.get('message', '')
        if message:
            features = vectorizer.transform([message])
            prediction = model.predict(features)[0]
            result = 'ham' if prediction == 0 else 'spam'
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Email Spam Prediction</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {
                background: linear-gradient(120deg, #f6d365 0%, #fda085 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .card {
                border-radius: 1rem;
                box-shadow: 0 4px 24px rgba(0,0,0,0.10);
            }
            .btn-custom {
                background: #fda085;
                color: #fff;
                border: none;
            }
            .btn-custom:hover {
                background: #f6d365;
                color: #333;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="row justify-content-center">
                <div class="col-md-7 col-lg-6">
                    <div class="card p-4 mt-5">
                        <h2 class="mb-4 text-center">Email Spam Prediction</h2>
                        <form method="post">
                            <div class="mb-3">
                                <label for="message" class="form-label">Enter your message:</label>
                                <textarea class="form-control" id="message" name="message" rows="5" required>{{ message }}</textarea>
                            </div>
                            <div class="d-grid">
                                <button type="submit" class="btn btn-custom btn-lg">Predict</button>
                            </div>
                        </form>
                        {% if result is not none %}
                            <div class="alert mt-4 {{ 'alert-success' if result == 'ham' else 'alert-danger' }}" role="alert">
                                <strong>Prediction:</strong> {{ result|capitalize }}<br>
                                {% if result == 'ham' %}
                                    <span>This message is likely <b>not spam</b>.</span>
                                {% else %}
                                    <span>This message is likely <b>spam</b>.</span>
                                {% endif %}
                            </div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </div>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    ''', result=result, message=message)

MODEL_PATH = 'spam_model.sav'
VECTORIZER_PATH = 'tfidf_vectorizer.sav'
DATA_PATH = 'mail_data.csv'  # User-provided dataset

def train_and_save_model():
    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    df = df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'message'})
    df = df[['label', 'message']]
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    X = df['message']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer()
    X_train_features = vectorizer.fit_transform(X_train)
    model = MultinomialNB()
    model.fit(X_train_features, y_train)
    # Save model and vectorizer
    pickle.dump(model, open(MODEL_PATH, 'wb'))
    pickle.dump(vectorizer, open(VECTORIZER_PATH, 'wb'))
    # Optionally print accuracy
    X_test_features = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_features)
    print('Test Accuracy:', accuracy_score(y_test, y_pred))

# Load or train model
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    train_and_save_model()
model = pickle.load(open(MODEL_PATH, 'rb'))
vectorizer = pickle.load(open(VECTORIZER_PATH, 'rb'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    message = data.get('message', '')
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    label = 'ham' if prediction == 0 else 'spam'
    return jsonify({'prediction': label})

if __name__ == '__main__':
    app.run(debug=True)

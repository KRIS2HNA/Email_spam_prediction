
# Email Spam Prediction Web App

This project is a beautiful, modern Flask web application that predicts whether an email message is spam or not using a machine learning model trained on your own dataset (`mail_data.csv`).

## Features
- Modern Bootstrap-based web interface for easy use
- REST API endpoint for programmatic access
- Trains a model using scikit-learn and TF-IDF

## Requirements
- Python 3.7+
- Flask
- scikit-learn
- pandas
- numpy

## Setup
1. Clone or download this repository.
2. Place your dataset as `mail_data.csv` in the project folder. The first column should be the label (`ham` or `spam`), the second column the message.
3. Install dependencies:
   ```bash
   pip install flask scikit-learn pandas numpy
   ```

## Running the App
```bash
python app.py
```
The app will be available at [http://localhost:5000/](http://localhost:5000/).

## Usage

### Web Interface
1. Open your browser and go to [http://localhost:5000/](http://localhost:5000/).
2. Enter your email message in the form and click **Predict**.
3. The prediction ("ham" or "spam") will be shown on the page with a beautiful alert.

### API Endpoint
Send a POST request to `/predict` with JSON data:
```json
{
  "message": "Your email text here"
}
```
Response:
```json
{
  "prediction": "ham" // or "spam"
}
```

## Notes
- The model is trained automatically on first run using your dataset.
- For production deployment, use a WSGI server like Gunicorn.

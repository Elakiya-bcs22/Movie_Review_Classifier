from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained components
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    vector = vectorizer.transform([review])
    prediction = model.predict(vector)
    sentiment = label_encoder.inverse_transform(prediction)[0]
    return render_template('index.html', prediction_text=f"Predicted Sentiment: {sentiment}")

if __name__ == "__main__":
    app.run(debug=True)

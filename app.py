from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load model and tokenizer
model = tf.keras.models.load_model("sentiment_lstm.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 200

app = Flask(__name__)

# Home route
@app.route("/", methods=["GET"])
def home():
    return "✅ Flask Sentiment Analysis API is running!<br> \
            - Use POST /predict (with JSON)<br> \
            - Or try /predict_form in the browser."

# API endpoint for predictions (JSON POST)
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        review = data["review"]

        seq = tokenizer.texts_to_sequences([review])
        padded = pad_sequences(seq, maxlen=max_len)
        prediction = model.predict(padded)[0][0]

        result = "Positive" if prediction > 0.5 else "Negative"
        return jsonify({"review": review, "sentiment": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# Web form for predictions
@app.route("/predict_form", methods=["GET", "POST"])
def predict_form():
    if request.method == "POST":
        review = request.form["review"]

        seq = tokenizer.texts_to_sequences([review])
        padded = pad_sequences(seq, maxlen=max_len)
        prediction = model.predict(padded)[0][0]

        result = "Positive" if prediction > 0.5 else "Negative"
        return render_template_string("""
            <h2>Review: {{review}}</h2>
            <h3>Sentiment: {{result}}</h3>
            <a href="/predict_form">Go back</a>
        """, review=review, result=result)

    # GET method → show form
    return render_template_string("""
        <h2>Sentiment Analysis</h2>
        <form method="POST">
            <textarea name="review" rows="4" cols="50"
             placeholder="Enter your review here"></textarea><br><br>
            <input type="submit" value="Analyze Sentiment">
        </form>
    """)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

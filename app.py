from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import whisper
from deep_translator import GoogleTranslator
import os

app = Flask(__name__)
CORS(app)

# Load Whisper model
model = whisper.load_model("base")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/translate-audio', methods=['POST'])
def translate_audio():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']
        upload_path = os.path.join(os.getcwd(), "temp_audio.wav")
        file.save(upload_path)

        # Transcribe Hindi audio
        result = model.transcribe(upload_path, language="hi")
        hindi_text = result["text"]

        # Translate to English using deep-translator
        english_text = GoogleTranslator(source='hi', target='en').translate(hindi_text)

        # Remove temporary file
        if os.path.exists(upload_path):
            os.remove(upload_path)

        return jsonify({
            "hindi_text": hindi_text,
            "english_text": english_text
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)

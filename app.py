from flask import Flask, request, jsonify, render_template
from transformers import pipeline
import logging
import os

# إعداد التطبيق
app = Flask(__name__)

# إعداد ملف تسجيل الأخطاء والنشاطات
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# تحميل النماذج
try:
    # نموذج GPT-2 لتوليد النصوص
    text_generator = pipeline('text-generation', model='gpt2')
    logging.info("GPT-2 text generation model loaded successfully.")

    # نموذج BART لتلخيص النصوص
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    logging.info("BART summarization model loaded successfully.")
except Exception as e:
    logging.error(f"Error loading models: {e}")
    raise RuntimeError("Failed to load models. Check the installation or model paths.")

# الصفحة الرئيسية لواجهة المستخدم
@app.route('/')
def index():
    return render_template('index.html')

# واجهة API لتوليد النصوص
@app.route('/generate-title', methods=['POST'])
def generate_title():
    try:
        data = request.get_json()
        prompt = data.get('prompt', '')

        if not prompt:
            logging.warning("No prompt provided for text generation.")
            return jsonify({'error': 'Prompt is required'}), 400

        # توليد النصوص باستخدام نموذج GPT-2
        generated = text_generator(prompt, max_length=50, num_return_sequences=1)
        title = generated[0]['generated_text']

        return jsonify({'title': title}), 200
    except Exception as e:
        logging.error(f"Error in text generation: {e}")
        return jsonify({'error': 'An error occurred during text generation.', 'details': str(e)}), 500

# واجهة API لتلخيص النصوص
@app.route('/summarize-text', methods=['POST'])
def summarize_text():
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text:
            logging.warning("No text provided for summarization.")
            return jsonify({'error': 'Text is required'}), 400

        # تحقق من طول النص
        if len(text.split()) < 10:
            logging.warning("Text too short for summarization.")
            return jsonify({'error': 'Text too short for summarization. Please provide a longer text.'}), 400

        # تلخيص النصوص باستخدام نموذج BART
        summary = summarizer(text, max_length=130, min_length=30, do_sample=False)

        return jsonify({'summary': summary[0]['summary_text']}), 200
    except Exception as e:
        logging.error(f"Error in text summarization: {e}")
        return jsonify({'error': 'An error occurred during text summarization.', 'details': str(e)}), 500

# نقطة نهاية لاختبار حالة الخادم
@app.route('/health_check', methods=['GET'])
def health_check():
    return jsonify({'status': 'Server is running.'}), 200

if __name__ == '__main__':
    # قراءة المنفذ من متغير البيئة أو استخدام الافتراضي 5000
    port = int(os.environ.get("PORT", 5000))

    # بدء تشغيل الخادم
    logging.info(f"Starting server on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=True)
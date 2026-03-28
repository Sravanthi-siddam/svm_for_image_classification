from flask import Flask, render_template, request, jsonify
from qsvm_engine import QSVMEngine
import logging
import threading

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the QSVM Engine
logger.info("Initializing QSVM Engine...")
engine = QSVMEngine(n_features=4, sample_size=100)
engine_ready = False

def train_engine_async():
    global engine_ready
    logger.info("Training the Quantum SVM in the background...")
    try:
        engine.train()
        engine_ready = True
        logger.info("Training completed successfully. Model ready for predictions.")
    except Exception as e:
        logger.error(f"Failed to train model on startup: {e}")

# Start training in a background thread so it doesn't block the server startup
threading.Thread(target=train_engine_async, daemon=True).start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not engine_ready:
        return jsonify({'error': 'The quantum model is still training in the background. Please wait a minute and try again.'}), 503
        
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided.'}), 400
            
        base64_image = data['image']
        
        # Run quantum prediction
        logger.info("Received prediction request. Computing quantum kernel...")
        prediction = engine.predict_image(base64_image)
        logger.info(f"Prediction complete: {prediction}")
        
        return jsonify({'prediction': prediction})
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Running threaded so it can handle concurrent requests/static files
    app.run(host='127.0.0.1', port=5000, threaded=True, debug=False)

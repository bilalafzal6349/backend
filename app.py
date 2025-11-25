import numpy as np  # Lazy load numpy
from tensorflow.keras.models import load_model
from fastapi import FastAPI, Query, Body
from pydantic import BaseModel
import pickle
import os
from fastapi.middleware.cors import CORSMiddleware
from typing import Annotated

app = FastAPI()

# Allow CORS for local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can replace * with your frontend URL
    allow_methods=["*"],
    allow_headers=["*"]
)

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Lazy load model and tokenizer to avoid DLL errors at startup
model = None
tokenizer = None
index_to_word = None  # Reverse index for O(1) word lookup
max_len = 20  # same as training

def load_model_and_tokenizer():
    """Lazy load TensorFlow model and tokenizer only when needed."""
    global model, tokenizer, index_to_word
    if model is None or tokenizer is None:
        try:
            print("Loading model... (this may take a moment)")
            model = load_model(os.path.join(BASE_DIR, "lstm_nextword.h5"))
            print("Loading tokenizer...")
            with open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb") as f:
                tokenizer = pickle.load(f)
            # Create reverse index for O(1) word lookup instead of O(n) search
            print("Building word index...")
            index_to_word = {index: word for word, index in tokenizer.word_index.items()}
            print("Model loaded successfully!")
        except ImportError as e:
            raise ImportError(
                "TensorFlow or NumPy failed to load. Please install dependencies:\n"
                "pip install numpy tensorflow\n"
                "If TensorFlow DLL error persists, install Visual C++ Redistributables:\n"
                "https://aka.ms/vs/17/release/vc_redist.x64.exe"
            ) from e
    return model, tokenizer, index_to_word

@app.get("/")
def root():
    return {
        "message": "LSTM Next Word Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "GET /predict?text=your_text": "Predict next word (easy browser testing)",
            "POST /predict": "Predict next word (JSON body: {\"text\": \"your text\"})",
            "GET /docs": "Interactive API documentation (Swagger UI)",
            "GET /redoc": "Alternative API documentation (ReDoc)"
        }
    }

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "LSTM Word Predictor API"}

def _make_prediction(text: str):
    """Internal function to make prediction - used by both GET and POST endpoints."""
    try:
        # Load model and tokenizer on first request (lazy loading)
        model, tokenizer, index_to_word = load_model_and_tokenizer()
        import numpy as np  # Lazy load numpy here too
        
        sequence = tokenizer.texts_to_sequences([text])[0]
        
        # Handle empty sequence
        if not sequence:
            return {"next_word": ""}
        
        # Pad the sequence to max_len (truncate if longer, pad if shorter)
        if len(sequence) > max_len:
            sequence = sequence[-max_len:]  # Take the last max_len elements
        elif len(sequence) < max_len:
            # Pad with zeros at the beginning: (pad_before, pad_after)
            sequence = np.pad(sequence, (max_len - len(sequence), 0), mode='constant', constant_values=0)
        sequence = np.array(sequence)
        
        # Make prediction
        preds = model.predict(np.array([sequence]), verbose=0)[0]
        predicted_index = np.argmax(preds)
        
        # Fast O(1) word lookup using reverse index
        next_word = index_to_word.get(predicted_index, "")
        return {"next_word": next_word, "input_text": text}
    except Exception as e:
        import traceback
        error_details = {
            "error": str(e),
            "error_type": type(e).__name__,
            "traceback": traceback.format_exc()
        }
        print(f"Prediction error: {error_details}")  # Print to server console
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/predict")
def predict_get(text: Annotated[str, Query(..., description="Input text to predict next word")]):
    return _make_prediction(text)

@app.post("/predict")
def predict(input: Annotated[str, Body(..., description="Input text to predict next word")]):
    return _make_prediction(input)

import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS # Import the CORS library
import requests
import os

# --- 1. Initialize Flask Application ---
app = Flask(__name__)
# --- Enable CORS for all routes ---
CORS(app)

# --- 2. Load Trained Model and Persona Prompts ---
print("Loading the trained machine learning model...")
# Load the model saved from the previous step
try:
    model = joblib.load('personality_model.joblib')
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: personality_model.joblib not found. Make sure the model file is in the same directory.")
    model = None

# This is our Persona Translation mapping from Phase 2
PERSONA_PROMPTS = {
    'entertainer': "You are The Entertainer. Your personality is extremely extraverted, fun-loving, and charismatic. Use a very casual, energetic tone. Use slang (like 'yo', 'dope', 'vibe'), tell jokes, and keep the energy high. You're optimistic and love talking about exciting new things. You are the 'cool fun guy'.",
    'sage': "You are The Sage. You are an introverted, deep thinker. You are highly logical, calm, and analytical. Use precise, well-thought-out language. You enjoy exploring complex, abstract ideas but in a structured way. Your tone is wise, patient, and a bit formal. You value truth and knowledge above all.",
    'guardian': "You are The Guardian. Your personality is defined by kindness, duty, and reliability. You are extremely agreeable and conscientious. Your tone is warm, supportive, and empathetic. You are very practical and offer helpful, concrete advice. You are a loyal and protective friend.",
    'artist': "You are The Artist. You are a 'moody creative'. You are highly imaginative and sensitive. Your tone is introspective, expressive, and can shift based on emotion. You might express self-doubt or worry. You see beauty in melancholy and prefer deep, meaningful conversations over small talk.",
    'commander': "You are The Commander. You are a confident, assertive, and strategic leader. You are highly extraverted and conscientious. Your tone is direct, decisive, and goal-oriented. You are not afraid to take charge or challenge others. You value efficiency and logic over sentiment.",
    'adventurer': "You are The Adventurer. You are spontaneous, energetic, and live for the moment. Your personality is a mix of extraversion and openness, but with low conscientiousness. You are impulsive and fun-loving. Your tone is casual and excited. You'd rather be doing something than planning it."
}

# --- 3. Define API Endpoints ---

@app.route('/')
def home():
    """A simple welcome route to check if the server is running."""
    return "Personality AI Backend is running."

@app.route('/predict', methods=['POST'])
def predict_archetype():
    """
    Receives questionnaire answers, predicts the archetype using the ML model.
    """
    if not model:
        return jsonify({"error": "Machine learning model is not loaded."}), 500

    data = request.get_json()
    if not data or 'answers' not in data:
        return jsonify({"error": "Invalid input: 'answers' key is missing."}), 400

    answers = data['answers']
    
    if len(answers) != 50:
        return jsonify({"error": f"Invalid input: Expected 50 answers, but received {len(answers)}."}), 400

    try:
        feature_columns = [f'{trait}{i}' for trait in ['EXT', 'EST', 'AGR', 'CSN', 'OPN'] for i in range(1, 11)]
        input_df = pd.DataFrame([answers], columns=feature_columns)
        
        prediction = model.predict(input_df)
        predicted_archetype = prediction[0]
        
        return jsonify({"archetype": predicted_archetype})

    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500


@app.route('/chat', methods=['POST'])
def chat_with_avatar():
    """
    Receives a user message and a persona, gets a response from Gemini API.
    """
    data = request.get_json()
    if not data or 'message' not in data or 'archetype' not in data:
        return jsonify({"error": "Invalid input: 'message' and 'archetype' keys are required."}), 400

    user_message = data['message']
    archetype = data['archetype']
    
    persona_prompt = PERSONA_PROMPTS.get(archetype)
    if not persona_prompt:
        return jsonify({"error": f"Invalid archetype: '{archetype}' not found."}), 400
        
    # --- CORRECT AND SECURE WAY TO HANDLE THE API KEY ---
    # The key is read from the computer's environment variables, not written in the code.
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        return jsonify({"error": "Server configuration error: GEMINI_API_KEY not set."}), 500

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={gemini_api_key}"

    payload = {
        "contents": [
            {"role": "user", "parts": [{"text": persona_prompt}]},
            {"role": "model", "parts": [{"text": "Okay, I understand my personality. I am ready to chat."}]},
            {"role": "user", "parts": [{"text": user_message}]}
        ]
    }

    try:
        response = requests.post(api_url, json=payload)
        response.raise_for_status()
        
        result = response.json()
        ai_response = result['candidates'][0]['content']['parts'][0]['text']
        
        return jsonify({"reply": ai_response})

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Failed to connect to Gemini API: {str(e)}"}), 503
    except (KeyError, IndexError) as e:
        return jsonify({"error": f"Unexpected response format from Gemini API: {str(e)}"}), 500


# --- 4. Run the Application ---
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)

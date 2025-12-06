# Athena - AI-Powered Reading Assistant

## Made By- Vaibhav Shivaji Bhawar 
## 24AG65R04
## IIT Kharagpur
Athena is a prototype reading assistant designed for dyslexic learners. It uses AI to listen to reading, track attention, and provide personalized feedback.

## Features
- **Listen**: Uses OpenAI Whisper to transcribe speech and check reading accuracy.
- **Observe**: Uses MediaPipe Face Mesh to track attention/gaze.
- **Adapt**: Automatically adjusts font size and background color based on performance.
- **Mentor**: Provides encouraging feedback using LLM (or fallback logic).

## Setup
1. Install requirements: `pip install -r requirements.txt`
2. Install FFmpeg (required for Whisper).
3. Run the app: `streamlit run app.py`

## Tech Stack
- **Frontend**: Streamlit
- **AI/ML**: OpenAI Whisper, MediaPipe, OpenCV, Scikit-Learn (Levenshtein)

import cv2
import mediapipe as mp
import numpy as np
import speech_recognition as sr
import whisper
import Levenshtein
import openai
import threading
import time
import os

# --- Module 1: Listen (Speech Analysis) ---
class ListenModule:
    def __init__(self, model_size="base"):
        """Initialize Whisper model and SpeechRecognition."""
        print(f"Loading Whisper model: {model_size}...")
        try:
            self.model = whisper.load_model(model_size)
            self.recognizer = sr.Recognizer()
            print("Whisper model loaded.")
        except Exception as e:
            print(f"Error loading Whisper: {e}")
            self.model = None

    def record_and_transcribe(self, duration=5):
        """
        Records audio for a fixed duration and transcribes it using Whisper.
        Returns the transcribed text.
        """
        if not self.model:
            return "Error: Whisper model not loaded."

        try:
            with sr.Microphone() as source:
                print("Adjusting for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                print(f"Listening for {duration} seconds...")
                audio_data = self.recognizer.listen(source, timeout=duration + 2, phrase_time_limit=duration)
                
                # Save to temporary file for Whisper
                with open("temp_audio.wav", "wb") as f:
                    f.write(audio_data.get_wav_data())
                
                # Transcribe
                result = self.model.transcribe("temp_audio.wav")
                text = result["text"].strip()
                return text
        except sr.WaitTimeoutError:
            return ""
        except Exception as e:
            return f"Error during recording: {e}"

    def calculate_accuracy(self, original, transcribed):
        """
        Calculates accuracy score (0-100) based on Levenshtein distance.
        Also identifies potentially mispronounced words (simple set difference).
        """
        if not transcribed:
            return 0, []

        distance = Levenshtein.distance(original.lower(), transcribed.lower())
        max_len = max(len(original), len(transcribed))
        if max_len == 0:
            return 100, []
        
        accuracy = (1 - (distance / max_len)) * 100
        
        # Simple word diff for highlighting
        original_words = set(original.lower().split())
        transcribed_words = set(transcribed.lower().split())
        missed_words = list(original_words - transcribed_words)
        
        return round(accuracy, 2), missed_words

# --- Module 2: Observe (Attention Tracking) ---
class ObserveModule:
    def __init__(self):
        """Initialize MediaPipe Face Mesh."""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def process_frame(self, frame):
        """
        Process a video frame to detect gaze/attention.
        Returns a Focus Score (0-100) and the annotated frame.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        h, w, _ = frame.shape
        focus_score = 0
        is_looking = False

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # MediaPipe Iris Landmarks:
                # Left Eye: 474, 475, 476, 477 (Iris center is roughly average of these or specific landmarks)
                # We'll use a simpler heuristic: Face orientation.
                # Nose tip: 1
                # Left ear tragus: 234
                # Right ear tragus: 454
                
                nose_tip = face_landmarks.landmark[1]
                left_ear = face_landmarks.landmark[234]
                right_ear = face_landmarks.landmark[454]
                
                # Check if nose is roughly centered between ears (looking forward)
                # We use x coordinates relative to image width
                nose_x = nose_tip.x
                left_ear_x = left_ear.x
                right_ear_x = right_ear.x
                
                # Simple logic: if nose is too close to either ear x-coordinate, user is turning head.
                # Center is 0.5 roughly.
                
                if left_ear_x < nose_x < right_ear_x:
                    # Further check: is nose centered?
                    ear_midpoint = (left_ear_x + right_ear_x) / 2
                    deviation = abs(nose_x - ear_midpoint)
                    
                    # Threshold for "looking at screen"
                    if deviation < 0.1: # Strict threshold
                        is_looking = True
                        focus_score = 100
                    elif deviation < 0.2:
                        is_looking = True
                        focus_score = 70
                    else:
                        focus_score = 30
                
                # Draw landmarks for visualization
                # cv2.circle(frame, (int(nose_x * w), int(nose_tip.y * h)), 5, (0, 255, 0), -1)
                
        else:
            focus_score = 0 # No face detected
            
        return focus_score, frame

# --- Module 3: Adapt (Difficulty Engine) ---
class AdaptModule:
    def __init__(self):
        self.levels = {
            1: {"font_size": 32, "bg_color": "#F0F8FF", "text_complexity": "Simple"}, # Easiest
            2: {"font_size": 24, "bg_color": "#FFFFFF", "text_complexity": "Normal"},
            3: {"font_size": 18, "bg_color": "#FFFFFF", "text_complexity": "Hard"}   # Hardest
        }
        self.current_level = 2

    def adjust_difficulty(self, accuracy_score, focus_score):
        """
        Adjusts difficulty level based on performance.
        Returns the new level settings.
        """
        # Heuristic:
        # High accuracy (> 80) and High focus (> 70) -> Increase difficulty (Level up)
        # Low accuracy (< 50) -> Decrease difficulty (Level down)
        
        if accuracy_score > 80 and focus_score > 70:
            self.current_level = min(3, self.current_level + 1)
        elif accuracy_score < 50:
            self.current_level = max(1, self.current_level - 1)
            
        return self.levels[self.current_level]

# --- Module 4: Mentor (Personalized Feedback) ---
class MentorModule:
    def __init__(self, api_key=None):
        self.api_key = api_key
        if api_key:
            openai.api_key = api_key

    def generate_feedback(self, accuracy, focus, missed_words):
        """
        Generates encouraging feedback using LLM or fallback templates.
        """
        if not self.api_key:
            # Fallback if no API key
            if accuracy > 80:
                return "Great job! You read that very clearly!"
            elif accuracy > 50:
                return "Good effort! Try to focus on the words: " + ", ".join(missed_words[:3])
            else:
                return "Don't give up! Let's try reading it one more time together."

        try:
            prompt = f"""
            You are a supportive reading tutor for a child with dyslexia.
            The student just read a sentence.
            Accuracy Score: {accuracy}%
            Focus Score: {focus}%
            Missed Words: {', '.join(missed_words)}
            
            Give a short, warm, and encouraging 1-sentence feedback. 
            Highlight improvement or effort. Do not be negative.
            """
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=60
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Keep going! You're doing great. (Error: {str(e)})"

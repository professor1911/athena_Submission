import streamlit as st
import cv2
import numpy as np
import time
from utils import ListenModule, ObserveModule, AdaptModule, MentorModule

# --- Page Config ---
st.set_page_config(
    page_title="Athena - AI Reading Assistant",
    page_icon="🦉",
    layout="centered"
)

# --- Session State Initialization ---
if 'listen_module' not in st.session_state:
    st.session_state.listen_module = ListenModule(model_size="base")
if 'observe_module' not in st.session_state:
    st.session_state.observe_module = ObserveModule()
if 'adapt_module' not in st.session_state:
    st.session_state.adapt_module = AdaptModule()
if 'mentor_module' not in st.session_state:
    st.session_state.mentor_module = MentorModule() # Key added later
if 'difficulty_settings' not in st.session_state:
    st.session_state.difficulty_settings = st.session_state.adapt_module.levels[2]
if 'target_sentence' not in st.session_state:
    st.session_state.target_sentence = "The quick brown fox jumps over the lazy dog."
if 'feedback' not in st.session_state:
    st.session_state.feedback = "Ready to start? Press the button below!"
if 'last_accuracy' not in st.session_state:
    st.session_state.last_accuracy = 0
if 'last_focus' not in st.session_state:
    st.session_state.last_focus = 0

# --- Custom CSS for Dyslexia Friendliness ---
def apply_styles(font_size, bg_color):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Comic+Neue:wght@400;700&display=swap');
        
        html, body, [class*="css"] {{
            font-family: 'Comic Neue', sans-serif;
            background-color: {bg_color};
        }}
        .target-text {{
            font-size: {font_size}px !important;
            font-weight: bold;
            color: #333;
            padding: 20px;
            border-radius: 10px;
            background-color: rgba(255, 255, 255, 0.5);
            border: 2px solid #ddd;
            line-height: 1.5;
            letter-spacing: 1px;
        }}
        .feedback-box {{
            padding: 15px;
            background-color: #e6f3ff;
            border-radius: 8px;
            border-left: 5px solid #2196F3;
            font-size: 18px;
        }}
        .stButton>button {{
            width: 100%;
            height: 60px;
            font-size: 20px;
            border-radius: 12px;
            background-color: #4CAF50;
            color: white;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# --- Sidebar ---
with st.sidebar:
    st.title(" Settings")
    api_key = st.text_input("OpenAI API Key (Optional)", type="password")
    if api_key:
        st.session_state.mentor_module = MentorModule(api_key)
    
    st.markdown("---")
    st.subheader("Debug Info")
    st.metric("Current Difficulty Level", st.session_state.adapt_module.current_level)
    st.metric("Last Accuracy", f"{st.session_state.last_accuracy}%")
    st.metric("Last Focus", f"{st.session_state.last_focus}%")

# --- Main UI ---
settings = st.session_state.difficulty_settings
apply_styles(settings["font_size"], settings["bg_color"])

st.title("Athena: Reading Companion")
st.markdown("Read the sentence below out loud. I'm listening and watching!")

# Target Sentence Display
st.markdown(f'<div class="target-text">{st.session_state.target_sentence}</div>', unsafe_allow_html=True)

st.write("") # Spacer

# Interaction Section
col1, col2 = st.columns([2, 1])

with col1:
    if st.button("Start Reading"):
        # 1. Observe Phase (Simulated "Real-time" check)
        st.info("Looking at you... (Checking Focus)")
        video_placeholder = st.empty()
        
        cap = cv2.VideoCapture(0)
        focus_scores = []
        
        # Capture for 3 seconds
        start_time = time.time()
        while time.time() - start_time < 3:
            ret, frame = cap.read()
            if ret:
                score, annotated_frame = st.session_state.observe_module.process_frame(frame)
                focus_scores.append(score)
                
                # Show video feed
                frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
            else:
                st.warning("Camera not detected.")
                break
        
        cap.release()
        video_placeholder.empty()
        
        avg_focus = np.mean(focus_scores) if focus_scores else 0
        st.session_state.last_focus = int(avg_focus)
        
        # 2. Listen Phase
        st.info("Listening... (Speak now!)")
        transcribed_text = st.session_state.listen_module.record_and_transcribe(duration=5)
        st.success("Done listening!")
        
        # 3. Process Results
        accuracy, missed = st.session_state.listen_module.calculate_accuracy(
            st.session_state.target_sentence, transcribed_text
        )
        st.session_state.last_accuracy = accuracy
        
        # 4. Adapt Difficulty
        new_settings = st.session_state.adapt_module.adjust_difficulty(accuracy, avg_focus)
        st.session_state.difficulty_settings = new_settings
        
        # 5. Generate Feedback
        feedback_msg = st.session_state.mentor_module.generate_feedback(accuracy, avg_focus, missed)
        st.session_state.feedback = feedback_msg
        
        # Rerun to update UI with new styles and feedback
        st.rerun()

with col2:
    # Visualization of metrics
    st.write("### Performance")
    st.progress(st.session_state.last_accuracy / 100, text=f"Accuracy: {st.session_state.last_accuracy}%")
    st.progress(st.session_state.last_focus / 100, text=f"Focus: {st.session_state.last_focus}%")

st.markdown("---")
st.markdown("### Mentor Feedback")
st.markdown(f'<div class="feedback-box">{st.session_state.feedback}</div>', unsafe_allow_html=True)

if st.session_state.last_accuracy > 80:
    st.balloons()

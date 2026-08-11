import streamlit as st
import time

# Ensure we import our safety and inference modules
# We lazy-load inference to avoid loading models just to view the UI
from src.safety.crisis_detector import CrisisDetector

# Page Configuration
st.set_page_config(
    page_title="Serenity - Mental Health Support",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS FOR BEAUTIFUL, PREMIUM UI ---
st.markdown("""
<style>
    /* Global App Background with gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Center container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 800px;
    }
    
    /* Custom header style */
    .header-container {
        text-align: center;
        margin-bottom: 2rem;
    }
    .header-title {
        color: #2c3e50;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .header-subtitle {
        color: #34495e;
        font-size: 1.1rem;
        font-weight: 400;
    }
    
    /* Medical Disclaimer styling */
    .disclaimer-box {
        background: rgba(255, 255, 255, 0.6);
        border-left: 4px solid #e74c3c;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .disclaimer-title {
        color: #c0392b;
        font-weight: 700;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }
    .disclaimer-text {
        color: #4a4a4a;
        font-size: 0.85rem;
        line-height: 1.4;
    }
    
    /* Chat inputs */
    .stChatInput {
        padding-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# --- UI HEADER & DISCLAIMER ---
st.markdown("""
<div class="header-container">
    <div class="header-title">🌿 Serenity</div>
    <div class="header-subtitle">Your empathetic space for stress and anxiety support.</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-box">
    <div class="disclaimer-title">⚠️ Medical Disclaimer</div>
    <div class="disclaimer-text">
        This chatbot is an AI tool designed for stress and anxiety management support. 
        It is <strong>NOT</strong> a substitute for professional medical advice, diagnosis, or treatment. 
        If you are experiencing a crisis, please call emergency services or a crisis hotline (e.g., 988 in the US) immediately.
    </div>
</div>
""", unsafe_allow_html=True)

# --- INITIALIZATION ---
@st.cache_resource
def get_inference_engine():
    from src.model.inference import InferenceEngine
    return InferenceEngine()

@st.cache_resource
def get_crisis_detector():
    return CrisisDetector()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello. I'm here to listen. How are you feeling today?"}
    ]

crisis_detector = get_crisis_detector()

# --- DISPLAY CHAT HISTORY ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT INPUT & GENERATION ---
if prompt := st.chat_input("Share what's on your mind..."):
    # Add user message to state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 1. Safety Check (Deterministic Guardrail)
    is_crisis, fallback_response = crisis_detector.analyze(prompt)
    
    if is_crisis:
        # Immediate fallback, skip LLM
        with st.chat_message("assistant"):
            st.markdown(fallback_response)
        st.session_state.messages.append({"role": "assistant", "content": fallback_response})
    else:
        # 2. LLM Inference
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            with st.spinner("Thinking..."):
                engine = get_inference_engine()
                
                # We need to pass the history to the generator
                # Get the stream iterator
                streamer = engine.generate_stream(st.session_state.messages)
                
                for new_text in streamer:
                    full_response += new_text
                    message_placeholder.markdown(full_response + "▌")
                    time.sleep(0.01) # slight delay for smooth visual streaming
                    
            message_placeholder.markdown(full_response)
            
        st.session_state.messages.append({"role": "assistant", "content": full_response})

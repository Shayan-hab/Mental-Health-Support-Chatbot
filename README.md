<div align="center">
  <h1>🌿 Serenity: Mental Health Support Chatbot</h1>
  <p>
    <em>A production-ready, lightweight conversational assistant designed for stress and anxiety management.</em>
  </p>
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/AI-PyTorch%20%7C%20Transformers-orange.svg" alt="PyTorch & Transformers">
</div>

---

> [!CAUTION]
> **Medical Disclaimer:** This chatbot is an AI tool designed for stress and anxiety management support. It is **NOT** a substitute for professional medical advice, diagnosis, or treatment. If you are experiencing a crisis, please call emergency services or a crisis hotline (e.g., 988 in the US) immediately.

## 📖 About the Project

**Serenity** is a resource-efficient, compassionate AI companion tailored to provide conversational support for users experiencing stress and anxiety. Built to run seamlessly on low-spec hardware (such as standard laptops with 8GB RAM), the system combines the reasoning capabilities of lightweight LLMs with a strict, deterministic safety guardrail engine. 

The chatbot actively intercepts high-risk language (such as self-harm or severe crisis indicators) to instantly redirect users to human professional help, ensuring user safety is never compromised by generative unpredictability.

## ✨ Key Features

- **🛡️ Deterministic Crisis Safety Engine**: A pre-generation regex/keyword scanner that intercepts high-risk inputs and instantly provides emergency resources (e.g., 988 Suicide & Crisis Lifeline) without querying the LLM.
- **⚡ Low-Memory Inference**: Optimized using 4-bit quantization (`bitsandbytes`) and LoRA (Low-Rank Adaptation) allowing state-of-the-art models like `Phi-3.5-mini-instruct` to run locally on CPU/low-VRAM devices.
- **🎨 Premium User Interface**: A beautifully crafted Streamlit web interface featuring glassmorphism design, calming gradients, and real-time streaming text generation.
- **🧠 QLoRA Fine-Tuning Pipeline**: Includes a built-in script to efficiently fine-tune adapter layers on the `empathetic_dialogues` dataset for highly emotionally intelligent responses.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([User Input]) --> App[Streamlit UI]
    
    App --> Detector{Crisis Guardrail<br/>Detector}
    
    Detector -- "High Risk Detected" --> Fallback[Instant Emergency<br/>Fallback Response]
    Detector -- "Normal/Stress" --> Engine[LLM Inference Engine]
    
    Engine --> |4-bit Quantization + LoRA| Model[(Phi-3.5-mini-instruct)]
    Model --> |Streaming Text Iterator| App
    Fallback --> App
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.9+
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/mental-health-chatbot.git
   cd mental-health-chatbot
   ```

2. **Set up a Python Virtual Environment:**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables:**
   ```bash
   cp .env.example .env
   ```
   *(Optional: Edit `.env` to add your Hugging Face token if using private/gated models).*

### Running the Application

Launch the Streamlit web interface by running:
```bash
python main.py
```
The app will automatically open in your default web browser at `http://localhost:8501`.

---

## 📂 Project Structure

```text
mental-health-chatbot/
│
├── configs/
│   ├── crisis_resources.json       # Hotline numbers & emergency templates
│   └── model_config.yaml           # Generation thresholds & LoRA params
│
├── src/
│   ├── app/
│   │   └── ui.py                   # Custom Streamlit frontend
│   ├── core/
│   │   └── config.py               # Pydantic settings manager
│   ├── model/
│   │   ├── inference.py            # 4-bit streaming inference engine
│   │   └── train_qlora.py          # PEFT/QLoRA training script
│   └── safety/
│       └── crisis_detector.py      # Deterministic regex safety guardrails
│
├── tests/                          # Pytest suite for safety and inference
├── .env.example                    # Sample environment configurations
├── main.py                         # Application entry point
├── requirements.txt                # Pinned dependencies
└── README.md                       # Project documentation
```

---

## 🔬 Optional: Fine-Tuning the Model

If you have a compatible GPU and wish to fine-tune the model's empathetic responses yourself, you can run the included QLoRA training script. It utilizes the `empathetic_dialogues` dataset:

```bash
python -m src.model.train_qlora
```
*This script is configured to use `<4GB VRAM` by leveraging 4-bit quantization (`bitsandbytes`) and adapter layers (`peft`).*

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an Issue if you have suggestions for improving the safety guardrails, expanding the dataset, or optimizing inference.

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).

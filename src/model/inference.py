import os
import torch
from threading import Thread
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer
)
from peft import PeftModel
from src.core.config import model_settings, settings

class InferenceEngine:
    def __init__(self):
        self.model_id = model_settings["model"]["base_model_id"]
        self.adapter_dir = "./mental_health_adapter"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.generation_kwargs = model_settings.get("generation", {
            "max_new_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.1
        })
        
        print(f"Loading base model {self.model_id} on {self.device}...")
        
        # BitsAndBytes Config for 4-bit inference
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        
        # Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=settings.hf_token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load Model
        # Only use device_map="auto" and quantization if we have a GPU
        # For pure CPU, load normally (quantization bitsandbytes is primarily GPU)
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=bnb_config,
                device_map="auto",
                token=settings.hf_token
            )
        else:
            print("No GPU detected, loading in full precision on CPU (this might be slow and use more memory).")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map="cpu",
                token=settings.hf_token,
                torch_dtype=torch.float32
            )
            
        # Load LoRA adapter if it exists
        if os.path.exists(self.adapter_dir):
            print(f"Loading LoRA adapter from {self.adapter_dir}...")
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
        else:
            print("No LoRA adapter found. Using base model.")

    def format_prompt(self, chat_history):
        """
        Takes a list of dicts: [{'role': 'user'/'assistant', 'content': '...'}]
        and formats it for the model.
        """
        # A simple formatting approach suitable for Phi-3 / Qwen
        prompt = ""
        for msg in chat_history:
            if msg["role"] == "user":
                prompt += f"User: {msg['content']}\n"
            else:
                prompt += f"Assistant: {msg['content']}\n"
        prompt += "Assistant:"
        return prompt

    def generate_stream(self, chat_history):
        prompt = self.format_prompt(chat_history)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=self.generation_kwargs.get("max_new_tokens", 256),
            temperature=self.generation_kwargs.get("temperature", 0.7),
            top_p=self.generation_kwargs.get("top_p", 0.9),
            repetition_penalty=self.generation_kwargs.get("repetition_penalty", 1.1),
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
        thread = Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()
        
        return streamer

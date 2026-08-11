import pytest
from unittest.mock import patch, MagicMock

# We mock the initialization so we don't actually load gigabytes of weights into memory during testing.
@patch("src.model.inference.AutoModelForCausalLM")
@patch("src.model.inference.AutoTokenizer")
def test_inference_engine_init(mock_tokenizer, mock_model):
    mock_model.from_pretrained.return_value = MagicMock()
    mock_tokenizer.from_pretrained.return_value = MagicMock()
    
    from src.model.inference import InferenceEngine
    engine = InferenceEngine()
    
    assert engine.model_id is not None
    assert engine.device in ["cuda", "cpu"]
    mock_model.from_pretrained.assert_called_once()
    
def test_format_prompt():
    # Only import and test format_prompt by mocking the heavy parts
    with patch("src.model.inference.AutoModelForCausalLM"), \
         patch("src.model.inference.AutoTokenizer"):
        from src.model.inference import InferenceEngine
        engine = InferenceEngine()
        
        chat_history = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "I feel sad."}
        ]
        prompt = engine.format_prompt(chat_history)
        
        assert "User: Hello!" in prompt
        assert "Assistant: Hi there!" in prompt
        assert "User: I feel sad." in prompt
        assert prompt.endswith("Assistant:")

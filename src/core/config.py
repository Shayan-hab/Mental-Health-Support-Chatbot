import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic_settings import BaseSettings
from pydantic import Field
import yaml
import json

# Get the root directory of the project
ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
CONFIG_DIR = ROOT_DIR / "configs"

class AppSettings(BaseSettings):
    log_level: str = Field("INFO", env="LOG_LEVEL")
    hf_token: Optional[str] = Field(None, env="HF_TOKEN")
    
    # Paths
    model_config_path: Path = CONFIG_DIR / "model_config.yaml"
    crisis_resources_path: Path = CONFIG_DIR / "crisis_resources.json"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_json_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

settings = AppSettings()
model_settings = load_yaml_config(settings.model_config_path)
crisis_settings = load_json_config(settings.crisis_resources_path)

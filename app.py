import torch
import tempfile
import gradio as gr
from TTS.api import TTS

# Seleciona CUDA se houver (acelera muito em GPU), senão CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Baixa e carrega o modelo (estável, sem termos restritivos)
# Outras opções: "tts_models/multilingual/multi-dataset/your_tts" (voz própria),
# "tts_models/en/ljspeech/tacotron_


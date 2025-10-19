import os
import sys
import torch
import tempfile
import traceback
import gradio as gr
from TTS.api import TTS

# Dispositivo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Modelos sugeridos (o primeiro é mais leve/robusto em CPU)
MODEL_CHOICES = [
    "tts_models/en/ljspeech/tacotron2-DDC",   # leve (padrão)
    "tts_models/en/ljspeech/glow-tts",        # leve/médio
    "tts_models/pt/cv/vits",                  # PT-BR (se disponível)
    "tts_models/en/jenny/jenny"               # pesado (~1.6 GB)
]

def load_model(name: str):
    """Carrega modelo e retorna (obj, msg). Em caso de erro, msg descreve o problema."""
    try:
        t = TTS(model_name=name).to(DEVICE)
        return t, f"Modelo carregado: {name} ({'GPU' if DEVICE=='cuda' else 'CPU'})"
    except Exception as e:
        tb = traceback.format_exc()
        return None, f"Falha ao carregar '{name}'.\n{e}\n\n{tb}"

# carrega modelo padrão com fallback simples
current_model_name = MODEL_CHOICES[0]
tts, status_msg = load_model(current_model_name)
if tts is None:
    # tenta glow-tts como segundo plano
    fallback = MODEL_CHOICES[1]
    tts, status_msg = load_model(fallback)
    current_model_name = fallback if tts else current_model_name

def set_model(name):
    global tts, current_model_name
    if name == current_model_name:
        return f"Modelo já em uso: {name}"
    new_tts, msg = load_model(name)
    if new_tts is None:
        return msg
    tts = new_tts
    current_model_name = name
    return msg

def gerar_voz(texto: str):
    """Gera WAV e retorna path; em caso de erro, devolve mensagem clara."""
    if not texto or not texto.strip():
        raise gr.Error("Digite um texto.")

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            saida = f.name
        # geração
        tts.tts_to_file(text=texto, file_path=saida)
        return saida
    except Exception as e:
        tb = traceback.format_exc()
        raise gr.Error(f"Erro ao sintetizar.\n{e}\n\n{tb}")

with gr.Blocks() as demo:
    gr.Markdown("# IA Voz 🎧")
    with gr.Row():
        txt = gr.Textbox(label="Digite o texto que a IA deve falar", lines=4)
    with gr.Row():
        btn = gr.Button("Gerar")
    audio = gr.Audio(label="Voz gerada", type="filepath")

    with gr.Accordion("Configurações de modelo", open=False):
        dd = gr.Dropdown(MODEL_CHOICES, value=current_model_name, label="Modelo TTS")
        out = gr.Markdown(status_msg or f"Modelo atual: {current_model_name}")
        load_btn = gr.Button("Carregar modelo")
        load_btn.click(set_model, inputs=dd, outputs=out)

    btn.click(gerar_voz, inputs=txt, outputs=audio)

if __name__ == "__main__":
    # fila evita corrida ao gravar o .wav
    demo.queue(concurrency_count=1).launch()


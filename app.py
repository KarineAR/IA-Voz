import os
import torch
import tempfile
import gradio as gr
from TTS.api import TTS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Modelos sugeridos (leve por padrão)
DEFAULT_MODEL = "tts_models/en/ljspeech/tacotron2-DDC"
ALT_MODELS = [
    "tts_models/en/ljspeech/tacotron2-DDC",   # leve (inglês), robusto
    "tts_models/pt/cv/vits",                  # PT-BR (quando disponível no seu ambiente)
    "tts_models/en/jenny/jenny"               # pesado (~1.6GB) – pode falhar em CPU básica
]

def carregar_modelo(model_name: str):
    """Tenta carregar o modelo; em caso de erro de memória, faz fallback."""
    try:
        t = TTS(model_name=model_name).to(DEVICE)
        return t, None
    except Exception as e:
        return None, str(e)

# Carregamento inicial com fallback
_tts, _err = carregar_modelo(DEFAULT_MODEL)
if _tts is None:
    # fallback adicional: tenta tacotron se o padrão falhar
    _tts, _err2 = carregar_modelo("tts_models/en/ljspeech/tacotron2-DDC")
    if _tts is None:
        # último recurso: tenta jenny (pode quebrar em CPU)
        _tts, _err3 = carregar_modelo("tts_models/en/jenny/jenny")
        if _tts is None:
            raise RuntimeError(
                "Falha ao carregar modelos TTS.\n"
                f"Erro1: {_err}\nErro2: {_err2}\nErro3: {_err3}"
            )

CURRENT_MODEL = DEFAULT_MODEL if _tts else "tts_models/en/ljspeech/tacotron2-DDC"
tts = _tts

def selecionar_modelo(model_name):
    global tts, CURRENT_MODEL
    if model_name == CURRENT_MODEL:
        return f"Modelo atual: {CURRENT_MODEL}"
    novo, err = carregar_modelo(model_name)
    if novo is None:
        return (f"Falha ao carregar '{model_name}'. Mantido '{CURRENT_MODEL}'.\n"
                f"Detalhes: {err}")
    tts = novo
    CURRENT_MODEL = model_name
    return f"Modelo carregado: {CURRENT_MODEL}"

def gerar_voz(texto: str):
    if not texto or not texto.strip():
        raise gr.Error("Digite um texto.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        saida = f.name
    # Parâmetros extras (alguns modelos aceitam speaker/lang; mantemos simples)
    tts.tts_to_file(text=texto, file_path=saida)
    return saida

with gr.Blocks() as demo:
    gr.Markdown("# IA Voz 🎧")
    with gr.Row():
        texto = gr.Textbox(label="Digite o texto que a IA deve falar", lines=4)
    with gr.Row():
        btn = gr.Button("Gerar")
    audio = gr.Audio(label="Voz gerada", type="filepath")

    with gr.Accordion("Configurações de modelo", open=False):
        modelo = gr.Dropdown(choices=ALT_MODELS, value=CURRENT_MODEL, label="Modelo TTS")
        status = gr.Markdown(f"Modelo atual: {CURRENT_MODEL}")
        trocar = gr.Button("Carregar modelo selecionado")
        trocar.click(fn=selecionar_modelo, inputs=modelo, outputs=status)

    btn.click(fn=gerar_voz, inputs=texto, outputs=audio)

if __name__ == "__main__":
    demo.queue(concurrency_count=1).launch()

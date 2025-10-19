import gradio as gr
from TTS.api import TTS

# Carrega o modelo de texto para fala
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

def gerar_voz(texto):
    # Gera o arquivo de voz
    tts.tts_to_file(text=texto, file_path="voz.wav")
    return "voz.wav"

interface = gr.Interface(
    fn=gerar_voz,
    inputs=gr.Textbox(label="Digite o que a IA deve falar:"),
    outputs=gr.Audio(label="Voz gerada", type="filepath"),
    title="Assistente de Voz Her 🎧",
    description="Digite um texto e ouça a IA falar com voz natural (modelo XTTS)."
)

interface.launch()

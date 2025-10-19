import gradio as gr
from TTS.api import TTS

# Usa o modelo estável (sem termos de licença)
tts = TTS(model_name="tts_models/en/jenny/jenny")

def gerar_voz(texto):
    saida = "voz_saida.wav"
    tts.tts_to_file(text=texto, file_path=saida)
    return saida

app = gr.Interface(
    fn=gerar_voz,
    inputs=gr.Textbox(label="Digite o texto que a IA deve falar"),
    outputs=gr.Audio(label="Voz Gerada", type="filepath"),
    title="IA Voz - Estilo HER 🎧",
    description="Escreva algo e ouça a voz natural gerada pela IA."
)

app.launch()


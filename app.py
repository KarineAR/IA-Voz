import torch
import tempfile
import gradio as gr
from TTS.api import TTS

# Seleciona GPU se existir; caso contrário, usa CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Modelo estável (inglês) – lê PT-BR com leve sotaque.
# Para PT-BR mais natural, troque pela sugestão nas notas abaixo.
tts = TTS(model_name="tts_models/en/jenny/jenny").to(DEVICE)

def gerar_voz(texto: str):
    """
    Gera um arquivo .wav com a fala do texto e retorna o caminho.
    Gradio (type='filepath') espera o caminho do arquivo local.
    """
    if not texto or not texto.strip():
        raise gr.Error("Digite um texto.")

    # Arquivo temporário único por requisição (evita conflito entre usuários)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        saida = f.name

    # Geração do áudio
    tts.tts_to_file(text=texto, file_path=saida)
    return saida

demo = gr.Interface(
    fn=gerar_voz,
    inputs=gr.Textbox(label="Digite o texto que a IA deve falar"),
    outputs=gr.Audio(label="Voz gerada", type="filepath"),
    title="IA Voz - Estilo HER 🎧",
    description="Escreva algo e ouça a voz natural gerada pela IA."
)

# queue evita que duas requisições gravem no mesmo arquivo ao mesmo tempo.
if __name__ == "__main__":
    demo.queue(concurrency_count=1).launch()



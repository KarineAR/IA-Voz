import gradio as gr

def greet(name):
    return f"Olá, {name}! Sua IA está rodando 🎧"

demo = gr.Interface(fn=greet, inputs="text", outputs="text", title="Assistente IA Her")
demo.launch()

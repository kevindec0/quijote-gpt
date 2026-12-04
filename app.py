"""Interfaz web de QuijoteGPT con Gradio. Se abre en http://127.0.0.1:7860"""
import gradio as gr

from generate import cargar_modelo, generar_texto

model = cargar_modelo()


def responder(inicio, temperatura, longitud):
    return generar_texto(model, inicio, temperatura, int(longitud))


demo = gr.Interface(
    fn=responder,
    inputs=[
        gr.Textbox(label="Inicio del texto", value="En un lugar de la Mancha", lines=2),
        gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperatura"),
        gr.Slider(50, 1000, value=400, step=50, label="Longitud (caracteres nuevos)"),
    ],
    outputs=gr.Textbox(label="Texto generado", lines=15),
    title="QuijoteGPT · UniPutumayo",
    description="Mini GPT de ~10,8 M de parámetros entrenado desde cero, carácter a carácter, "
                "con Don Quijote de la Mancha. Escribe un inicio y el modelo lo continúa.",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)

import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

model_name = "gpt2-medium"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    model = AutoModelForCausalLM.from_pretrained(model_name)
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    pad_token_id=tokenizer.eos_token_id
)

def generate_story(prompt, temperature, top_p, top_k, max_tokens):
    if prompt.strip() == "":
        return "Please enter a prompt."

    if not prompt.lower().startswith(("write", "generate", "create")):
        prompt = "Write a story about " + prompt

    input_text = f"""
Write a complete, creative story with a clear beginning, middle, and ending.

{prompt}

Story:
"""

    result = generator(
        input_text,
        max_new_tokens=int(max_tokens),
        min_new_tokens=int(max_tokens * 0.6),
        temperature=temperature,
        top_p=top_p,
        top_k=int(top_k),
        do_sample=True,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3
    )

    output = result[0]["generated_text"]
    story = output.replace(input_text, "").strip()

    return story


with gr.Blocks() as demo:
    gr.Markdown("# ✨ AI Story Generator")
    gr.Markdown("Generate creative stories using GPT-2 Medium")

    prompt = gr.Textbox(label="Enter your story idea")

    with gr.Row():
        temperature = gr.Slider(0.1, 1.5, value=0.9, label="Temperature")
        top_p = gr.Slider(0.1, 1.0, value=0.9, label="Top-p")
        top_k = gr.Slider(1, 100, value=50, step=1, label="Top-k")

    max_tokens = gr.Slider(50, 400, value=250, step=10, label="Story Length")

    output = gr.Textbox(label="Generated Story", lines=15)

    btn = gr.Button("Generate Story")

    btn.click(
        generate_story,
        inputs=[prompt, temperature, top_p, top_k, max_tokens],
        outputs=output
    )

demo.launch()
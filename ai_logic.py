
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from rag_utils import load_documents, retrieve_context

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.float16
)

# Load documents once
_docs_loaded = False

def ensure_docs_loaded():
    global _docs_loaded
    if not _docs_loaded:
        load_documents()
        _docs_loaded = True


def chat_with_ai(user_message, emotion, history=""):
    ensure_docs_loaded()
    context = retrieve_context(user_message)

    messages = [
        {
            "role": "system",
            "content": f"You are an AI with a {emotion} personality. "
                       f"Be warm, emotional, and human-like. "
                       f"Use the provided context when helpful."
        },
        {
            "role": "user",
            "content": f"""
Context:
{context}

Conversation so far:
{history}

User: {user_message}
"""
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# deletelater.py
from huggingface_hub import InferenceClient
import os

client = InferenceClient(
    model="google/gemma-2-9b-it",
    token=os.getenv("HUGGINGFACE_API_KEY")
)

resp = client.chat_completion(
    messages=[{"role": "user", "content": "Explain type 2 diabetes in one sentence."}],
    max_tokens=80,
)

print(resp.choices[0].message["content"])

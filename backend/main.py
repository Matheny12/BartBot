from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from model import SimpleLLM
from tokenizers import Tokenizer # <-- The new open-source brain!

# Initialize the API
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. The Tokenizer (Hugging Face BPE)
print("Loading custom BPE tokenizer for the API...")
try:
    tokenizer = Tokenizer.from_file("my_custom_bpe.json")
    vocab_size = tokenizer.get_vocab_size()
except Exception as e:
    print("Error: Could not find tokenizer. Did you run train_bpe.py?")
    vocab_size = 10000

# The library handles all the complex encode/decode math for us now!
encode = lambda s: tokenizer.encode(s).ids
decode = lambda l: tokenizer.decode(l)

# 2. Load the Model
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Hyperparameters MUST match train.py exactly
max_seq_len = 64
model = SimpleLLM(vocab_size, d_model=256, num_heads=8, num_layers=6, max_seq_len=max_seq_len)

# Load the trained brain
try:
    model.load_state_dict(torch.load('shakespeare_weights.pth', map_location=device, weights_only=True))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Warning: Could not find weights file. Using untrained model.")

model.to(device)
model.eval() 

# 3. Define the API
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100 # Back up to 100 for longer responses

@app.post("/api/generate")
async def generate_text(request: GenerateRequest):
    encoded_prompt = encode(request.prompt)
    if len(encoded_prompt) == 0:
        encoded_prompt = [0]
        
    context = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
    
    with torch.no_grad():
        for _ in range(request.max_tokens):
            context_cropped = context[:, -max_seq_len:]
            logits = model(context_cropped)
            logits = logits[:, -1, :] 
            
            # Temperature control
            temperature = 1.2 
            logits = logits / temperature
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
            
    generated_text = decode(context[0].tolist())
    
    return {"response": generated_text}
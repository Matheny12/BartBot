import torch
import torch.nn as nn
from torch.nn import functional as F
from model import SimpleLLM 
from tokenizers import Tokenizer # <-- The new open-source brain!

# ----------------- Hyperparameters -----------------
batch_size = 32       # We can bump this back up since BPE uses way less memory!
max_seq_len = 64      
max_iters = 3000      
learning_rate = 1e-3  
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# ---------------------------------------------------

# 1. Load the Data
with open('ultimate_brain.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Build the Tokenizer (Hugging Face BPE)
print("Loading custom BPE tokenizer...")
tokenizer = Tokenizer.from_file("my_custom_bpe.json")
vocab_size = tokenizer.get_vocab_size()

print(f"BPE Dictionary Size (Vocab Size): {vocab_size}")

# Encode: convert string to highly efficient token IDs
encode = lambda s: tokenizer.encode(s).ids
# Decode: convert token IDs back to a perfectly spaced string
decode = lambda l: tokenizer.decode(l)

# Convert all text to numbers
data = torch.tensor(encode(text), dtype=torch.long)

# Split into Train and Validation sets
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# 3. Data Loader function
def get_batch(split):
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - max_seq_len, (batch_size,))
    x = torch.stack([data_split[i:i+max_seq_len] for i in ix])
    y = torch.stack([data_split[i+1:i+max_seq_len+1] for i in ix])
    return x.to(device), y.to(device)

# 4. Initialize Model and Optimizer
model = SimpleLLM(vocab_size, d_model=256, num_heads=8, num_layers=6, max_seq_len=max_seq_len)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 5. The Training Loop
print("Starting training...")
for iter in range(max_iters):
    
    xb, yb = get_batch('train')
    
    logits = model(xb)
    
    B, T, C = logits.shape
    logits = logits.view(B*T, C)
    targets = yb.view(B*T)
    loss = F.cross_entropy(logits, targets)
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    
    if iter % 500 == 0:
        print(f"Step {iter} | Loss: {loss.item():.4f}")

# 6. Save the trained brain!
torch.save(model.state_dict(), 'shakespeare_weights.pth')
print("Training complete! Model saved as 'shakespeare_weights.pth'")
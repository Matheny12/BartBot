from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

print("Initializing an empty BPE brain...")
# 1. Create a blank BPE tokenizer with an unknown token fallback
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

# 2. Tell it to split by whitespace first, then analyze the chunks
tokenizer.pre_tokenizer = Whitespace()

# 3. Set the rules: We want exactly 10,000 highly efficient tokens
# (This is the sweet spot: small enough so PyTorch doesn't crash, big enough for perfect spelling)
trainer = BpeTrainer(
    vocab_size=10000, 
    special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
)

print("Training tokenizer on ultimate_brain.txt...")
print("This will mathematically compress your 157,000 words down to the 10,000 most efficient chunks.")
# 4. Train it on your exact dataset!
tokenizer.train(files=["ultimate_brain.txt"], trainer=trainer)

# 5. Save your custom tokenizer
tokenizer.save("my_custom_bpe.json")
print("Success! Tokenizer saved as 'my_custom_bpe.json'")

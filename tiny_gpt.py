import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Tiny GPT Configuration
class GPTConfig:
    def __init__(self):
        self.vocab_size = 100  # Small vocabulary
        self.n_embd = 64       # Embedding dimension (very small)
        self.n_head = 4        # Number of attention heads
        self.n_layer = 2       # Number of transformer layers (tiny!)
        self.block_size = 32   # Context length
        self.dropout = 0.1

# Single Attention Head
class Head(nn.Module):
    def __init__(self, config, head_size):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)
       
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B,T,head_size)
        q = self.query(x) # (B,T,head_size)
       
        # Attention scores
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
       
        # Weighted aggregation
        v = self.value(x)
        out = wei @ v
        return out

# Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList([Head(config, head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
       
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

# Feed Forward Network
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )
       
    def forward(self, x):
        return self.net(x)

# Transformer Block
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
       
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# The Tiny GPT Model
class TinyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
       
        # Token and position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
       
        # Transformer blocks
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
       
        # Final layer norm and output projection
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
       
        # Initialize weights
        self.apply(self._init_weights)
       
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
           
    def forward(self, idx, targets=None):
        B, T = idx.shape
       
        # Embeddings
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
       
        # Transformer blocks
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
       
        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
           
        return logits, loss
   
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Generate text from the model"""
        for _ in range(max_new_tokens):
            # Crop context to block size
            idx_cond = idx[:, -self.config.block_size:]
           
            # Get predictions
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
           
            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
           
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)
           
        return idx

# Training Script
def train_tiny_llm():
    # Create a tiny dataset (you can replace with your own text)
    text = """Tiny GPT is a small transformer model.
It learns from simple text data.
The model has few parameters.
Training takes less time.
It predicts the next word.
Tiny models are good for testing.
This is a demonstration.
Language models are useful.

."""
   
    # Create character-level tokenizer
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size}")
   
    # Create mappings
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
   
    # Prepare data
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
   
    # Update config with actual vocab size
    config = GPTConfig()
    config.vocab_size = vocab_size
   
    # Create model
    model = TinyGPT(config)
   
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,}")
   
    # Training settings
    batch_size = 4
    block_size = config.block_size
    learning_rate = 3e-4
    max_iters = 1000
    eval_interval = 100
   
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
   
    # Training loop
    print("\nStarting training...")
    for iter in range(max_iters):
        # Sample batch
        ix = torch.randint(len(train_data) - block_size, (batch_size,))
        x = torch.stack([train_data[i:i+block_size] for i in ix])
        y = torch.stack([train_data[i+1:i+block_size+1] for i in ix])
       
        # Forward pass
        logits, loss = model(x, y)
       
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
       
        # Print progress
        if iter % eval_interval == 0:
            print(f"Step {iter}: loss = {loss.item():.4f}")
   
    print("\nTraining complete!")
   
    # Generate some text
    print("\n--- Generating Text ---")
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=100, temperature=0.8)
    print(decode(generated[0].tolist()))
   
    return model, encode, decode

# Run if script is executed directly
if __name__ == "__main__":
    print("🤖 Training Tiny GPT Model...")
    print("-" * 40)
    model, encode, decode = train_tiny_llm()
   
    # Interactive generation
    print("\n--- Interactive Mode ---")
    print("Type 'quit' to exit")
    while True:
        prompt = input("\nEnter prompt: ")
        if prompt.lower() == 'quit':
            break
       
        # Encode prompt
        try:
            context = torch.tensor([encode(prompt)], dtype=torch.long)
            generated = model.generate(context, max_new_tokens=50, temperature=0.8)
            print("Generated:", decode(generated[0].tolist()))
        except KeyError:
            print("Error: Some characters in your prompt weren't in training data")

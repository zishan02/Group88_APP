from transformers import GPT2LMHeadModel

# load base model
model = GPT2LMHeadModel.from_pretrained("gpt2")

# load your fine-tuned weights
import torch
state_dict = torch.load("data/ft_model/model.pt", map_location="cpu")
model.load_state_dict(state_dict)

# save as proper HF model
model.save_pretrained("data/ft_model")

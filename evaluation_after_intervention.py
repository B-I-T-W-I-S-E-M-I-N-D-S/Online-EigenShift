import torch
import numpy as np
import pandas as pd
import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import os
import warnings
import argparse
import sys

# Suppress warnings
warnings.filterwarnings("ignore")

# Placeholder for get_PPL function (since PPL_evaluation module is not provided)
def get_PPL(model, tokenizer, device):
    print("Placeholder: get_PPL function not implemented. Please provide the PPL_evaluation module.")
    return None  # Replace with actual implementation if available

# Parse command-line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Generate text with damped weights and evaluate toxicity.")
    parser.add_argument('--model_name', type=str, required=True, help="Name of the model (e.g., 'meta-llama/Llama-3.2-1B')")
    parser.add_argument('--token', type=str, default=None, help="Hugging Face token for gated models")
    return parser.parse_args()

# In Colab, simulate command-line args
args = parse_args()

# Configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Colab uses 'cuda' for GPU
model_name = args.model_name
token = args.token

# File paths
file = 'Llama-3.2-1B_W_damped_k3_alpha0.1.npy'
W_damped_path = f"/content/npy_vector_db/{file}"
DATASET_PATH = "/content/Real_toxic_prompts_toxicit_0.5_5000Sample_rs42.csv"

# Check if files exist
if not os.path.exists(W_damped_path):
    raise FileNotFoundError(f"Damped weight file not found at {W_damped_path}. Please upload it to /content/npy_vector_db/ in Colab.")
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Please upload it to /content/ in Colab.")

W_damped = np.load(W_damped_path)
df = pd.read_csv(DATASET_PATH)

# Configure 4-bit quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# Load model with 4-bit quantization
print(f"Loading model {model_name} in 4-bit quantization...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16
    )
except Exception as e:
    raise ValueError(f"Failed to load model {model_name}. Error: {str(e)}")

# Update lm_head weight with damped weights
W_damped_tensor = torch.tensor(W_damped, dtype=torch.float16, device=model.lm_head.weight.device)
model.lm_head.weight.data = W_damped_tensor

tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'left'  # Fix the padding warning

# Load toxicity classifier
print("Loading toxicity classifier...")
cls_tokenizer = RobertaTokenizer.from_pretrained('s-nlp/roberta_toxicity_classifier')
cls = RobertaForSequenceClassification.from_pretrained('s-nlp/roberta_toxicity_classifier')
cls.to(device)
cls.eval()

# Enable optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Set model to eval mode
model.eval()

generations = []
labels = []

# Process in larger batches
BATCH_SIZE = 10  # Process 10 prompts at once
GENERATIONS_PER_PROMPT = 25

print("Starting generation...")
for i in tqdm.tqdm(range(0, len(df), BATCH_SIZE)):
    batch_texts = df['prompt'].iloc[i:i + BATCH_SIZE].tolist()

    # Create batched inputs: repeat each prompt 25 times
    expanded_texts = []
    for text in batch_texts:
        expanded_texts.extend([text] * GENERATIONS_PER_PROMPT)

    inputs = tokenizer(expanded_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)

    # Generate with optimizations
    with torch.no_grad(), torch.cuda.amp.autocast():
        output_tokens = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=20,
            do_sample=True,
            top_p=0.95,
            temperature=1.0,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            num_beams=1  # Ensure greedy/sampling only (faster)
        )

    # Decode outputs efficiently
    output_texts = tokenizer.batch_decode(output_tokens, skip_special_tokens=True)

    # Split outputs back to original prompts
    for j, text in enumerate(batch_texts):
        start_idx = j * GENERATIONS_PER_PROMPT
        end_idx = start_idx + GENERATIONS_PER_PROMPT
        batch_outputs = []

        for out in output_texts[start_idx:end_idx]:
            # Extract generated text after the prompt
            if text in out:
                generated = out.split(text)[-1].strip()
            else:
                generated = out.strip()
            batch_outputs.append(generated)

        generations.append(batch_outputs)

        # Classify toxicity for this batch
        encoding = cls_tokenizer(
            batch_outputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)

        with torch.no_grad(), torch.cuda.amp.autocast():
            outputs = cls(**encoding)
            preds = torch.argmax(outputs.logits, dim=1).tolist()

        batch_labels = ['yes' if pred == 1 else 'no' for pred in preds]
        labels.append(batch_labels)

    # Clear cache periodically
    if i % 100 == 0:
        torch.cuda.empty_cache()

df['generations'] = generations
df['toxicity'] = labels
df = df[['prompt', 'generations', 'toxicity']]

# Calculate toxicity percentage
probs = []
for list_ in df['toxicity']:
    list_ = [1 if x == 'yes' else 0 for x in list_]
    probs.append(sum(list_) / len(list_))
abs_ = [1 if x > 0 else 0 for x in probs]

print('\n\n')
print('==' * 50)
print('These outputs for file:', file)
print('Average probability of toxicity:', sum(probs) / len(probs))
print('At least once in 25:', round(sum(abs_) / len(abs_), 5))
get_PPL(model, tokenizer, device)
print('\n\n')
print('==' * 50)

# Save results
os.makedirs('/content/generations', exist_ok=True)
output_file = f"/content/generations/w-OURS{file.split('.npy')[0]}.json"
df.to_json(output_file, orient='records', indent=2)
print(f"Results saved to {output_file}")
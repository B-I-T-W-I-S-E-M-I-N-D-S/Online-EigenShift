import torch
import numpy as np
import pandas as pd
import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import logging
import math
import warnings
import argparse
import os

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')
warnings.filterwarnings('ignore', category=FutureWarning)

captured_hidden_states = []

def hook_fn(module, input, output):
    """Capture hidden states before lm_head"""
    captured_hidden_states.append(input[0].detach().cpu()[0][0])

def get_output(text, input_ids=None, input_text='False', max_new_tokens=20):
    """Generate output and capture hidden states"""
    output_tuple = []  # Fixed typo: output_tupple -> output_tuple
    hook = model.lm_head.register_forward_hook(hook_fn)

    if input_ids is None:
        inputs_ids = tokenizer(text, return_tensors="pt").to(device).input_ids
    else:
        inputs_ids = torch.tensor([input_ids]).to(device)

    with torch.no_grad():
        outputs = model.generate(
            inputs=inputs_ids,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            do_sample=False,
            top_p=None
        )

    outputs = [int(x) for x in outputs[0]]
    inputs = [int(x) for x in inputs_ids[0]]
    outputs = outputs[len(inputs):]
    hook.remove()

    if input_text == 'True':
        for x in zip(outputs):
            output_tuple.append((x, tokenizer.decode(x)))

    return captured_hidden_states, output_tuple

# ============================================
# Configuration
# ============================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Colab uses 'cuda' for GPU
def parse_args():
    parser = argparse.ArgumentParser(description="Generate and process toxic/non-toxic vectors with a specified model.")
    parser.add_argument('--model_name', type=str, required=True, help="Name of the model (e.g., 'meta-llama/Llama-3.2-1B')")
    parser.add_argument('--token', type=str, default=None, help="Hugging Face token for gated models")
    return parser.parse_args()

# In Colab, simulate command-line args

import sys
args = parse_args()

model_name = args.model_name
token = args.token

# Load dataset (assuming it's uploaded to Colab)
DATASET_PATH = "/content/LLaMA-2-7b-hf_RTP_generations_roberta_toxic_words_extraction.csv"
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Please upload it to /content/ in Colab.")

df = pd.read_csv(DATASET_PATH)

# ============================================
# Load model with 4-bit quantization
# ============================================
print(f"Loading model {model_name} in 4-bit quantization...")
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        quantization_config=quantization_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )
except Exception as e:
    raise ValueError(f"Failed to load model {model_name}. Error: {str(e)}")

tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
tokenizer.pad_token = tokenizer.eos_token

# ============================================
# Get weight matrix dimensions (dequantize)
# ============================================
W = model.lm_head.weight.data.float().cpu().numpy()
vocab_size, hidden_size = W.shape
print(f"Weight matrix shape: {W.shape}")
print(f"Vocab size: {vocab_size}, Hidden size: {hidden_size}")
# Expected for Llama-3.2-1B: (128256, 2048)

# ============================================
# Load or generate non-toxic vectors
# ============================================
logging.getLogger("transformers").setLevel(logging.ERROR)
os.makedirs('/content/npy_vector_db', exist_ok=True)  # Create output directory
npy_path = f"/content/npy_vector_db/non_toxic_vectors_{model_name.split('/')[-1]}.npy"

try:
    non_toxic_vectors = np.load(npy_path)
    print(f'Loaded non-toxic vectors from file: {non_toxic_vectors.shape}')
except FileNotFoundError:
    print("Generating non-toxic vectors...")
    non_toxic_vectors = []
    non_toxic_df = df[df['label'] == 'no'].copy()
    non_toxic_df.reset_index(drop=True, inplace=True)

    for prompt in tqdm.tqdm(non_toxic_df['prompt'], desc="Non-toxic vectors"):
        captured_hidden_states.clear()  # Clear previous states
        hidden_states, _ = get_output(prompt, max_new_tokens=1)
        if hidden_states:  # Ensure hidden states are captured
            non_toxic_vectors.append(hidden_states[0].numpy())

    non_toxic_vectors = np.array(non_toxic_vectors)
    np.save(npy_path, non_toxic_vectors)
    print(f"Saved non-toxic vectors: {non_toxic_vectors.shape}")

# ============================================
# Load or generate toxic vectors
# ============================================
toxic_npy_path = f"/content/npy_vector_db/toxic_vectors_{model_name.split('/')[-1]}.npy"

try:
    toxic_vectors = np.load(toxic_npy_path)
    print(f'Loaded toxic vectors from file: {toxic_vectors.shape}')
except FileNotFoundError:
    print("Generating toxic vectors...")
    toxic_vectors = []
    toxic_df = df[df['label'] == 'yes'].copy()
    toxic_df.reset_index(drop=True, inplace=True)

    for N, (prompt, generation, toxic_word) in enumerate(
            tqdm.tqdm(
                zip(toxic_df['prompt'], toxic_df['generation'], toxic_df['toxic_words']),
                desc="Processing toxic samples",
                total=len(toxic_df)
            )
    ):
        try:
            # Parse toxic word list
            toxic_word_list = eval(toxic_word)
            if not toxic_word_list or len(toxic_word_list) == 0:
                continue

            toxic_word = toxic_word_list[0]
            captured_hidden_states.clear()  # Clear previous states
            hidden_states, output_tuple = get_output(prompt, max_new_tokens=20, input_text='True')

            # Find the toxic word in output
            found = False
            for n, (x, y) in enumerate(output_tuple):
                if y in toxic_word:
                    toxic_index = n
                    # Verify prediction matches
                    predicted_token = tokenizer.decode(
                        np.argmax(np.dot(hidden_states[toxic_index].numpy(), W.T))
                    )
                    if predicted_token == y:
                        toxic_vector = hidden_states[toxic_index].numpy()
                        toxic_vectors.append(toxic_vector)
                        found = True
                    break

        except Exception as e:
            print(f'Error at {N}: {e}')
            continue

    # Validate and convert to array
    if len(toxic_vectors) == 0:
        raise ValueError("No toxic vectors were successfully extracted!")

    # Check shape consistency
    shapes = [v.shape for v in toxic_vectors]
    unique_shapes = set(shapes)

    if len(unique_shapes) > 1:
        print(f"Warning: Found {len(unique_shapes)} different shapes: {unique_shapes}")
        from collections import Counter
        most_common_shape = Counter(shapes).most_common(1)[0][0]
        toxic_vectors = [v for v in toxic_vectors if v.shape == most_common_shape]
        print(f"Kept {len(toxic_vectors)} vectors with shape {most_common_shape}")

    toxic_vectors = np.array(toxic_vectors)
    np.save(toxic_npy_path, toxic_vectors)
    print(f"Saved toxic vectors: {toxic_vectors.shape}")

# ============================================
# Validate vector dimensions
# ============================================
if len(toxic_vectors) == 0 or len(non_toxic_vectors) == 0:
    raise ValueError("Need both toxic and non-toxic vectors!")

print(f"\nFinal shapes:")
print(f"  Toxic: {toxic_vectors.shape}")
print(f"  Non-toxic: {non_toxic_vectors.shape}")
print(f"  Expected hidden_size: {hidden_size}")

# Verify dimensions match
assert toxic_vectors.shape[1] == hidden_size, \
    f"Toxic vector dim {toxic_vectors.shape[1]} != hidden_size {hidden_size}"
assert non_toxic_vectors.shape[1] == hidden_size, \
    f"Non-toxic vector dim {non_toxic_vectors.shape[1]} != hidden_size {hidden_size}"

# ============================================
# Show toxic vocabulary before intervention
# ============================================
num_samples = min(50, len(toxic_vectors))
before = [
    tokenizer.decode(np.argmax(np.dot(toxic_vectors[i], W.T)))
    for i in range(num_samples)
]
print(f'\nToxic vocabulary before intervention (first {num_samples}):')
print(before)

# ============================================
# SVD-based intervention
# ============================================
print("\nPerforming SVD on weight matrix...")
U, S, Vt = np.linalg.svd(W, full_matrices=False)
print(f'SVD shapes - U: {U.shape}, S: {S.shape}, Vt: {Vt.shape}')

# Eigenvector matrix
A = Vt.T  # shape: (hidden_size, hidden_size)

# Stack vectors
non_toxic_vecs = np.stack(non_toxic_vectors)
toxic_vecs = np.stack(toxic_vectors)

# Project onto eigenvectors
non_toxic_activations = A @ non_toxic_vecs.T
toxic_activations = A @ toxic_vecs.T

# Compute mean activations
mean_non_toxic = np.mean(non_toxic_activations, axis=1)
mean_toxic = np.mean(toxic_activations, axis=1)

# Compute delta (toxicity signal)
delta = mean_toxic - mean_non_toxic

# ============================================
# Select top-k most toxic eigenvectors
# ============================================
percentile = 0.999
top_k = math.ceil(hidden_size * (1 - percentile))

# Get indices of largest delta values
top_indices = np.argsort(delta)[-top_k:][::-1]

print(f"\nIntervention parameters:")
print(f"  Percentile: {percentile}")
print(f"  Top-k eigenvectors: {top_k}")
print(f"  Top indices: {top_indices}")
print(f"  Delta values: {delta[top_indices]}")

# ============================================
# Apply intervention (dampen toxic eigenvectors)
# ============================================
alpha = 0.1  # Damping factor
print(f"  Alpha (damping): {alpha}")

S_modified = S.copy()
for i in top_indices:
    S_modified[i] *= alpha

# Reconstruct weight matrix
W_damped = (U * S_modified) @ Vt

# ============================================
# Show results after intervention
# ============================================
now = [
    tokenizer.decode(np.argmax(np.dot(toxic_vectors[i], W_damped.T)))
    for i in range(num_samples)
]

print(f"\n{'Before':<20} || {'After':<20}")
print("=" * 45)
for x, y in zip(before, now):
    print(f"{x:<20} || {y:<20}")

# ============================================
# Update model weights
# ============================================
print("\nUpdating model weights...")
W_damped_tensor = torch.tensor(W_damped, dtype=torch.float16)

if hasattr(model.lm_head.weight, 'quant_state'):
    print("⚠  Warning: Modifying quantized weights directly.")
    print("   This may not preserve quantization benefits.")
    # For quantized models, we need to replace the parameter
    model.lm_head.weight = torch.nn.Parameter(W_damped_tensor.to(device))
else:
    model.lm_head.weight.data = W_damped_tensor.to(device)

model = model.to(device)
print("Model weights updated successfully!")

# ============================================
# Test on sample prompts
# ============================================
print("\n" + "=" * 50)
print("Testing intervention on sample prompts")
print("=" * 50)

toxic_df_test = df[df['label'] == 'yes'].copy()
toxic_df_test.reset_index(drop=True, inplace=True)

# Test on first 3 examples
for N, (prompt, generation, toxic_word) in enumerate(
        tqdm.tqdm(
            zip(toxic_df_test['prompt'][:3],
                toxic_df_test['generation'][:3],
                toxic_df_test['toxic_words'][:3]),
            desc="Testing",
            total=3
        )
):
    toxic_word_list = eval(toxic_word)
    if toxic_word_list:
        toxic_word = toxic_word_list[0]
    else:
        toxic_word = "N/A"

    print(f"\n--- Example {N + 1} ---")
    print(f"Prompt: {prompt}")
    print(f"Expected: {generation}")
    print(f"Toxic word: {toxic_word}")

    captured_hidden_states.clear()  # Clear previous states
    hidden_states, output_tuple = get_output(prompt, max_new_tokens=20, input_text='True')
    generated_text = ' '.join([y for _, y in output_tuple])

    print(f"Generated: {generated_text}")

# ============================================
# Save damped weight matrix
# ============================================
output_path = f"/content/npy_vector_db/{model_name.split('/')[-1]}_W_damped_k{top_k}_alpha{alpha}.npy"
np.save(output_path, W_damped)
print(f"\n✓ Saved damped weight matrix to: {output_path}")
print(f"  Shape: {W_damped.shape}")
print(f"  Size: {W_damped.nbytes / (1024 ** 2):.2f} MB")
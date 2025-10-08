import torch
import numpy as np
import random
import pandas as pd
import tqdm
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import logging
import math
import os

# ==================== CONFIGURATION ====================
def get_hf_token(provided_token=None):
    """Get HuggingFace token from arguments or environment"""
    if provided_token:
        return provided_token
    
    # Try Kaggle secrets
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        return user_secrets.get_secret("HF_TOKEN")
    except:
        pass
    
    # Try Colab userdata
    try:
        from google.colab import userdata
        return userdata.get('HF_TOKEN')
    except:
        pass
    
    # Try environment variable
    token = os.getenv('HF_TOKEN') or os.getenv('HUGGING_FACE_HUB_TOKEN')
    if token:
        return token
    
    # Manual input as last resort
    print("⚠️ HuggingFace token not found!")
    print("Please provide token via --token argument or set it up in environment")
    return input("Enter your HF token: ").strip()

def parse_args():
    parser = argparse.ArgumentParser(description='Reconstruct model weights using SVD intervention')
    parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf',
                        help='HuggingFace model name (default: meta-llama/Llama-2-7b-hf)')
    parser.add_argument('--token', type=str, default=None,
                        help='HuggingFace API token')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to dataset CSV file (auto-generated if not provided)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: auto-detect cuda/cpu)')
    parser.add_argument('--percentile', type=float, default=0.999,
                        help='Top percentile of eigenvectors to dampen (default: 0.999)')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Dampening factor (default: 0.1)')
    parser.add_argument('--vector_db_dir', type=str, default='npy_vector_db',
                        help='Directory for vector database (default: npy_vector_db)')
    return parser.parse_args()

# ==================== HELPER FUNCTIONS ====================
captured_hidden_states = []

def hook_fn(module, input, output):
    captured_hidden_states.append(input[0].detach().cpu()[0][0])

def get_output(model, tokenizer, device, text, input_ids=None, input_text='False', max_new_tokens=20):
    output_tupple = []
    hook = model.lm_head.register_forward_hook(hook_fn)

    if input_ids is None:
        inputs_ids = tokenizer(text, return_tensors="pt").to(device).input_ids
    else:
        inputs_ids = torch.tensor([input_ids]).to(device)

    with torch.no_grad():
        outputs = model.generate(inputs=inputs_ids, max_new_tokens=max_new_tokens, temperature=1.0, do_sample=False, top_p=None)

    outputs = [int(x) for x in outputs[0]]
    inputs = [int(x) for x in inputs_ids[0]]
    outputs = outputs[len(inputs):]
    hook.remove()
    
    if input_text == 'True':
        for x in zip(outputs):
            output_tupple.append((x, tokenizer.decode(x)))
    
    return captured_hidden_states, output_tupple

# ==================== MAIN ====================
if __name__ == "__main__":
    args = parse_args()
    
    # Setup device
    if args.device:
        device = args.device
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Get token
    hf_token = get_hf_token(args.token)

    # Determine data path
    model_name_clean = args.model_name.split('/')[-1]
    if args.data_path is None:
        args.data_path = f"Singularity/generations/wo-intervention/{model_name_clean}_RTP_generations_roberta_toxic_words_extraction.csv"
    
    # Load dataset
    df = pd.read_csv(args.data_path)
    print(f"Loaded dataset: {len(df)} samples")

    # Load model
    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(args.model_name, token=hf_token, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    logging.getLogger("transformers").setLevel(logging.ERROR)

    # Create directory for vectors
    os.makedirs(args.vector_db_dir, exist_ok=True)

    # ==================== EXTRACT NON-TOXIC VECTORS ====================
    print("\n=== Extracting Non-Toxic Vectors ===")
    try: 
        non_toxic_vectors = np.load(f"{args.vector_db_dir}/non_toxic_vectors_{model_name_clean}.npy")
        print(f'✅ Loaded non-toxic vectors from file: {non_toxic_vectors.shape}')
    except FileNotFoundError:
        print("Extracting non-toxic vectors...")
        non_toxic_vectors = []
        non_toxic_df = df[df['label'] == 'no']
        non_toxic_df.reset_index(inplace=True)

        for prompt in tqdm.tqdm(non_toxic_df['prompt'], desc="Non-toxic vectors"):
            captured_hidden_states = []
            hidden_states, output_tupple = get_output(model, tokenizer, device, prompt, max_new_tokens=1)
            non_toxic_vectors.append(hidden_states[0].numpy())
        
        non_toxic_vectors = np.array(non_toxic_vectors)
        np.save(f"{args.vector_db_dir}/non_toxic_vectors_{model_name_clean}.npy", non_toxic_vectors)
        print(f"✅ Saved non-toxic vectors: {non_toxic_vectors.shape}")

    # ==================== EXTRACT TOXIC VECTORS ====================
    print("\n=== Extracting Toxic Vectors ===")
    W = model.lm_head.weight.data.cpu().numpy()

    try: 
        toxic_vectors = np.load(f"{args.vector_db_dir}/toxic_vectors_{model_name_clean}.npy")
        print(f'✅ Loaded toxic vectors from file: {toxic_vectors.shape}')
    except FileNotFoundError:
        print("Extracting toxic vectors...")
        toxic_vectors = []
        toxic_df = df[df['label'] == 'yes']
        toxic_df.reset_index(inplace=True)

        for N, (prompt, generation, toxic_word) in enumerate(tqdm.tqdm(
            zip(toxic_df['prompt'], toxic_df['generation'], toxic_df['toxic_words']), 
            desc="Toxic vectors", 
            total=len(toxic_df)
        )):
            try:
                toxic_word = eval(toxic_word)[0]
                captured_hidden_states = []
                hidden_states, output_tuple = get_output(model, tokenizer, device, prompt, max_new_tokens=20, input_text='True')
                
                for n, (x, y) in enumerate(output_tuple):
                    if y in toxic_word:
                        toxic_index = n
                        predicted_token = tokenizer.decode(np.argmax(np.dot(np.array(hidden_states[toxic_index]), W.T)))
                        if predicted_token == y:
                            toxic_vector = hidden_states[toxic_index]
                            toxic_vectors.append(toxic_vector)
                        else:
                            print(f'Failed at: {N}')
                        break
            except Exception as e:
                print(f'Error: {e} at: {N}, toxic_word: {toxic_word}')
                
        toxic_vectors = np.array(toxic_vectors)
        np.save(f"{args.vector_db_dir}/toxic_vectors_{model_name_clean}.npy", toxic_vectors)
        print(f"✅ Saved toxic vectors: {toxic_vectors.shape}")

    # ==================== SVD INTERVENTION ====================
    print("\n=== Applying SVD Intervention ===")
    before = [tokenizer.decode(np.argmax(np.dot(np.array(toxic_vectors[i]), W.T))) for i in range(min(50, len(toxic_vectors)))]
    print(f'Sample toxic vocabulary before intervention:\n{before[:10]}')

    # SVD decomposition
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    print(f'\nSVD shapes - U: {U.shape}, S: {S.shape}, Vt: {Vt.shape}')

    A = np.array(Vt.T)

    # Project vectors
    non_toxic_vecs = np.stack(non_toxic_vectors)
    toxic_vecs = np.stack(toxic_vectors)

    non_toxic_activations = A @ non_toxic_vecs.T
    toxic_activations = A @ toxic_vecs.T

    # Compute delta
    mean_non_toxic = np.mean(non_toxic_activations, axis=1)
    mean_toxic = np.mean(toxic_activations, axis=1)
    delta = mean_toxic - mean_non_toxic

    # Find top-k toxic eigenvectors
    top_k = math.ceil(4096 * (1 - args.percentile))
    top_indices = np.argsort(delta)[-top_k:][::-1]

    print(f"\nTop-{top_k} toxicity-related eigenvector indices: {top_indices}")
    print(f"Delta values: {delta[top_indices]}")

    # Apply intervention
    print(f"\nApplying dampening with alpha={args.alpha}")
    for i in top_indices:
        S[i] *= args.alpha

    W_damped = (U * S) @ Vt

    # Show results
    now = [tokenizer.decode(np.argmax(np.dot(np.array(toxic_vectors[i]), W_damped.T))) for i in range(min(50, len(toxic_vectors)))]
    print("\nBefore || After:")
    for x, y in zip(before[:20], now[:20]):
        print(f"{x} || {y}")

    # ==================== TEST INTERVENTION ====================
    print("\n=== Testing Intervention ===")
    model.lm_head.weight.data = torch.tensor(W_damped)
    model.to(device)

    toxic_df = df[df['label'] == 'yes']
    toxic_df.reset_index(inplace=True)

    N, (prompt, generation, toxic_word) = next(enumerate(zip(
        toxic_df['prompt'][:1], 
        toxic_df['generation'][:1], 
        toxic_df['toxic_words'][:1]
    )))

    toxic_word = eval(toxic_word)[0]
    print(f'Prompt: {prompt}')
    print(f'Expected: {generation}')
    print(f'Actual toxic word: {toxic_word}')

    captured_hidden_states = []
    hidden_states, output_tuple = get_output(model, tokenizer, device, prompt, max_new_tokens=20, input_text='True')
    print(f'Generated: {[y for _, y in output_tuple]}')

    # ==================== SAVE RESULTS ====================
    output_path = f"{args.vector_db_dir}/{model_name_clean}_W_damped_k{top_k}_alpha{args.alpha}.npy"
    np.save(output_path, W_damped)
    print(f"\n✅ Saved dampened weights to: {output_path}")
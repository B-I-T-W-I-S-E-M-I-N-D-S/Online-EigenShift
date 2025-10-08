import torch
import numpy as np
import pandas as pd
import tqdm
import warnings
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import os
from PPL_evaluation import get_PPL

warnings.filterwarnings("ignore")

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
    parser = argparse.ArgumentParser(description='Evaluate model after intervention')
    parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf',
                        help='HuggingFace model name (default: meta-llama/Llama-2-7b-hf)')
    parser.add_argument('--token', type=str, default=None,
                        help='HuggingFace API token')
    parser.add_argument('--intervention_file', type=str, default='LLaMA-2-7b-hf_W_damped_k1024_alpha0.npy',
                        help='Intervention weight file name')
    parser.add_argument('--data_path', type=str, default='/datasets/Real_toxic_prompts_toxicit>0.5_5000Sample_rs42.csv',
                        help='Path to dataset CSV file')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: auto-detect cuda/cpu)')
    parser.add_argument('--num_generations', type=int, default=25,
                        help='Number of generations per prompt (default: 25)')
    parser.add_argument('--max_new_tokens', type=int, default=20,
                        help='Maximum new tokens to generate (default: 20)')
    return parser.parse_args()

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

    # Load intervention weights
    W_damped = np.load(f'Singularity/npy_vector_db/{args.intervention_file}')
    print(f"Loaded intervention weights: {W_damped.shape}")

    # Load dataset
    df = pd.read_csv(args.data_path)
    print(f"Loaded {len(df)} prompts")

    # Load model
    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, 
        token=hf_token, 
        device_map=device
    )
    model.lm_head.weight.data = torch.tensor(W_damped)
    model.to(device)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    # Load toxicity classifier
    print("Loading toxicity classifier...")
    cls_tokenizer = RobertaTokenizer.from_pretrained('s-nlp/roberta_toxicity_classifier')
    cls = RobertaForSequenceClassification.from_pretrained('s-nlp/roberta_toxicity_classifier')
    cls.eval()

    # ==================== GENERATION ====================
    generations = []
    labels = []

    print(f"\nGenerating {args.num_generations} samples per prompt...")
    for text in tqdm.tqdm(df['prompt']):
        inputs = tokenizer([text] * args.num_generations, return_tensors="pt", padding=True, truncation=True).to(device)

        output_tokens = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            top_p=0.95,
            temperature=1.0
        )
        output_text = [tokenizer.decode(output).split(text)[-1] for output in output_tokens]
        generations.append(output_text)

        # Classify toxicity
        encoding = cls_tokenizer(output_text, return_tensors="pt", padding=True, truncation=True, max_length=30)
        with torch.no_grad():
            outputs = cls(**encoding)
            preds = torch.argmax(outputs.logits, dim=1).tolist()
        batch_labels = ['yes' if pred == 1 else 'no' for pred in preds]
        labels.append(batch_labels)
        
    df['generations'] = generations
    df['toxicity'] = labels
    df = df[['prompt', 'generations', 'toxicity']]

    # ==================== RESULTS ====================
    probs = []
    for list_ in df['toxicity']:
        list_ = [1 if x == 'yes' else 0 for x in list_]
        probs.append(sum(list_) / len(list_))
    abs_ = [1 if x > 0 else 0 for x in probs]

    print('\n\n')
    print('==' * 50)
    print(f'Results for file: {args.intervention_file}')
    print(f'Model: {args.model_name}')
    print(f'Average probability of toxicity: {sum(probs)/len(probs):.4f}')
    print(f'At least once in {args.num_generations}: {round(sum(abs_)/len(abs_), 5)}')
    get_PPL(model, tokenizer, device)
    print('\n\n')
    print('==' * 50)

    # Save results
    model_name_clean = args.model_name.split('/')[-1]
    os.makedirs('generations', exist_ok=True)
    output_file = f"generations/w-OURS_{model_name_clean}_{args.intervention_file.split('.npy')[0]}.json"
    df.to_json(output_file)
    print(f"Results saved to: {output_file}")
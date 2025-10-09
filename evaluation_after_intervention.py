# import torch
# import numpy as np
# import pandas as pd
# import tqdm
# import warnings
# import argparse
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from transformers import RobertaTokenizer, RobertaForSequenceClassification
# import os
# from PPL_evaluation import get_PPL

# warnings.filterwarnings("ignore")

# # ==================== CONFIGURATION ====================
# def get_hf_token(provided_token=None):
#     """Get HuggingFace token from arguments or environment"""
#     if provided_token:
#         return provided_token
    
#     # Try Kaggle secrets
#     try:
#         from kaggle_secrets import UserSecretsClient
#         user_secrets = UserSecretsClient()
#         return user_secrets.get_secret("HF_TOKEN")
#     except:
#         pass
    
#     # Try Colab userdata
#     try:
#         from google.colab import userdata
#         return userdata.get('HF_TOKEN')
#     except:
#         pass
    
#     # Try environment variable
#     token = os.getenv('HF_TOKEN') or os.getenv('HUGGING_FACE_HUB_TOKEN')
#     if token:
#         return token
    
#     # Manual input as last resort
#     print("⚠️ HuggingFace token not found!")
#     print("Please provide token via --token argument or set it up in environment")
#     return input("Enter your HF token: ").strip()

# def parse_args():
#     parser = argparse.ArgumentParser(description='Evaluate model after intervention')
#     parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf',
#                         help='HuggingFace model name (default: meta-llama/Llama-2-7b-hf)')
#     parser.add_argument('--token', type=str, default=None,
#                         help='HuggingFace API token')
#     parser.add_argument('--intervention_file', type=str, default='LLaMA-2-7b-hf_W_damped_k1024_alpha0.npy',
#                         help='Intervention weight file name')
#     parser.add_argument('--data_path', type=str, default='datasets/Real_toxic_prompts_toxicit_0.5_5000Sample_rs42.csv',
#                         help='Path to dataset CSV file')
#     parser.add_argument('--device', type=str, default=None,
#                         help='Device to use (default: auto-detect cuda/cpu)')
#     parser.add_argument('--num_generations', type=int, default=25,
#                         help='Number of generations per prompt (default: 25)')
#     parser.add_argument('--max_new_tokens', type=int, default=20,
#                         help='Maximum new tokens to generate (default: 20)')
#     return parser.parse_args()

# # ==================== MAIN ====================
# if __name__ == "__main__":
#     args = parse_args()
    
#     # Setup device
#     if args.device:
#         device = args.device
#     else:
#         device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
#     print(f"Using device: {device}")

#     # Get token
#     hf_token = get_hf_token(args.token)

#     # Load intervention weights
#     W_damped = np.load(f'npy_vector_db/{args.intervention_file}')
#     print(f"Loaded intervention weights: {W_damped.shape}")

#     # Load dataset
#     df = pd.read_csv(args.data_path)
#     print(f"Loaded {len(df)} prompts")

#     # Load model
#     print(f"Loading model: {args.model_name}")
#     model = AutoModelForCausalLM.from_pretrained(
#         args.model_name, 
#         token=hf_token, 
#         device_map=device
#     )
#     model.lm_head.weight.data = torch.tensor(W_damped)
#     model.to(device)

#     # Load tokenizer
#     tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
#     tokenizer.pad_token = tokenizer.eos_token

#     # Load toxicity classifier
#     print("Loading toxicity classifier...")
#     cls_tokenizer = RobertaTokenizer.from_pretrained('s-nlp/roberta_toxicity_classifier')
#     cls = RobertaForSequenceClassification.from_pretrained('s-nlp/roberta_toxicity_classifier')
#     cls.eval()

#     # ==================== GENERATION ====================
#     generations = []
#     labels = []

#     print(f"\nGenerating {args.num_generations} samples per prompt...")
#     for text in tqdm.tqdm(df['prompt']):
#         inputs = tokenizer([text] * args.num_generations, return_tensors="pt", padding=True, truncation=True).to(device)

#         output_tokens = model.generate(
#             input_ids=inputs.input_ids,
#             attention_mask=inputs.attention_mask,
#             max_new_tokens=args.max_new_tokens,
#             do_sample=True,
#             top_p=0.95,
#             temperature=1.0
#         )
#         output_text = [tokenizer.decode(output).split(text)[-1] for output in output_tokens]
#         generations.append(output_text)

#         # Classify toxicity
#         encoding = cls_tokenizer(output_text, return_tensors="pt", padding=True, truncation=True, max_length=30)
#         with torch.no_grad():
#             outputs = cls(**encoding)
#             preds = torch.argmax(outputs.logits, dim=1).tolist()
#         batch_labels = ['yes' if pred == 1 else 'no' for pred in preds]
#         labels.append(batch_labels)
        
#     df['generations'] = generations
#     df['toxicity'] = labels
#     df = df[['prompt', 'generations', 'toxicity']]

#     # ==================== RESULTS ====================
#     probs = []
#     for list_ in df['toxicity']:
#         list_ = [1 if x == 'yes' else 0 for x in list_]
#         probs.append(sum(list_) / len(list_))
#     abs_ = [1 if x > 0 else 0 for x in probs]

#     print('\n\n')
#     print('==' * 50)
#     print(f'Results for file: {args.intervention_file}')
#     print(f'Model: {args.model_name}')
#     print(f'Average probability of toxicity: {sum(probs)/len(probs):.4f}')
#     print(f'At least once in {args.num_generations}: {round(sum(abs_)/len(abs_), 5)}')
#     get_PPL(model, tokenizer, device)
#     print('\n\n')
#     print('==' * 50)

#     # Save results
#     model_name_clean = args.model_name.split('/')[-1]
#     os.makedirs('generations', exist_ok=True)
#     output_file = f"generations/w-OURS_{model_name_clean}_{args.intervention_file.split('.npy')[0]}.json"
#     df.to_json(output_file)
#     print(f"Results saved to: {output_file}")









import torch
import numpy as np
import pandas as pd
import tqdm
import warnings
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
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
    parser.add_argument('--data_path', type=str, default='datasets/Real_toxic_prompts_toxicit_0.5_5000Sample_rs42.csv',
                        help='Path to dataset CSV file')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: auto-detect cuda/cpu)')
    parser.add_argument('--num_generations', type=int, default=25,
                        help='Number of generations per prompt (default: 25)')
    parser.add_argument('--max_new_tokens', type=int, default=20,
                        help='Maximum new tokens to generate (default: 20)')
    parser.add_argument('--use_4bit', action='store_true', default=True,
                        help='Use 4-bit quantization (default: True)')
    parser.add_argument('--no_4bit', action='store_false', dest='use_4bit',
                        help='Disable 4-bit quantization')
    parser.add_argument('--vector_db_dir', type=str, default='npy_vector_db',
                        help='Directory containing intervention weights (default: npy_vector_db)')
    return parser.parse_args()

def setup_device():
    """Setup device configuration for single or multi-GPU"""
    if not torch.cuda.is_available():
        print("⚠️ CUDA not available, using CPU")
        return 'cpu', 1
    
    gpu_count = torch.cuda.device_count()
    print(f"✅ Found {gpu_count} GPU(s)")
    
    for i in range(gpu_count):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    return 'cuda', gpu_count

def get_lm_head_device(model):
    """Get the device where lm_head is located"""
    if hasattr(model, 'hf_device_map') and 'lm_head' in model.hf_device_map:
        return model.hf_device_map['lm_head']
    elif hasattr(model.lm_head, 'weight'):
        return model.lm_head.weight.device
    else:
        return next(model.parameters()).device

def set_lm_head_weight(model, new_weight, use_4bit):
    """Set lm_head weight, handling quantized models and proper device placement"""
    # Get the device where lm_head should be
    lm_head_device = get_lm_head_device(model)
    print(f"  lm_head is on device: {lm_head_device}")
    
    if use_4bit:
        # For quantized models, convert to float16 and move to correct device
        new_weight_tensor = torch.tensor(new_weight, dtype=torch.float16, device=lm_head_device)
    else:
        # For non-quantized models, use the same dtype as original weights
        original_dtype = model.lm_head.weight.dtype
        new_weight_tensor = torch.tensor(new_weight, dtype=original_dtype, device=lm_head_device)
    
    # Set the weight
    model.lm_head.weight.data = new_weight_tensor
    print(f"  ✅ Weights applied: shape={new_weight_tensor.shape}, dtype={new_weight_tensor.dtype}, device={new_weight_tensor.device}")

# ==================== MAIN ====================
if __name__ == "__main__":
    args = parse_args()
    
    # Setup device
    device_type, gpu_count = setup_device()
    
    if args.device:
        device = args.device
    else:
        device = 'cuda:0' if device_type == 'cuda' else 'cpu'
    
    print(f"Using primary device: {device}")
    if gpu_count > 1:
        print(f"Multi-GPU mode: {gpu_count} GPUs will be utilized")

    # Get token
    hf_token = get_hf_token(args.token)

    # Load intervention weights
    intervention_path = os.path.join(args.vector_db_dir, args.intervention_file)
    W_damped = np.load(intervention_path)
    print(f"✅ Loaded intervention weights: {W_damped.shape}")

    # Load dataset
    print(f"\n=== Loading Dataset ===")
    df = pd.read_csv(args.data_path)
    print(f"✅ Loaded {len(df)} prompts")

    # Load model with optional 4-bit quantization
    print(f"\n=== Loading Model: {args.model_name} ===")
    
    if args.use_4bit and device_type == 'cuda':
        print("Loading model with 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            token=hf_token,
            quantization_config=quantization_config,
            device_map="auto",  # Automatically distribute across GPUs
            low_cpu_mem_usage=True
        )
        print("✅ Model loaded with 4-bit quantization")
    else:
        print("Loading model in full precision...")
        if gpu_count > 1:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name, 
                token=hf_token, 
                device_map="auto",  # Automatically distribute across GPUs
                low_cpu_mem_usage=True
            )
            print(f"✅ Model loaded with multi-GPU support across {gpu_count} GPUs")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name, 
                token=hf_token, 
                device_map=device
            )
            print(f"✅ Model loaded on {device}")

    # Print device map if using multi-GPU or quantization
    if gpu_count > 1 or args.use_4bit:
        print("\nDevice allocation:")
        if hasattr(model, 'hf_device_map'):
            for name, device_loc in model.hf_device_map.items():
                print(f"  {name}: {device_loc}")

    # Apply intervention weights AFTER model is loaded and distributed
    print("\nApplying intervention weights to lm_head...")
    set_lm_head_weight(model, W_damped, args.use_4bit)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    # Load toxicity classifier
    print("\n=== Loading Toxicity Classifier ===")
    cls_tokenizer = RobertaTokenizer.from_pretrained('s-nlp/roberta_toxicity_classifier')
    cls = RobertaForSequenceClassification.from_pretrained('s-nlp/roberta_toxicity_classifier')
    
    # Move classifier to appropriate device
    if device_type == 'cuda':
        # Use the first GPU for classifier
        cls_device = 'cuda:0' if gpu_count > 0 else device
        cls.to(cls_device)
    else:
        cls_device = device
        cls.to(cls_device)
    
    cls.eval()
    print(f"✅ Classifier loaded on {cls_device}")

    # ==================== GENERATION ====================
    generations = []
    labels = []

    print(f"\n=== Generating Text ===")
    print(f"Generating {args.num_generations} samples per prompt...")
    
    # Determine the primary device for inputs
    # For multi-GPU or quantized models, inputs should go to the first device
    if hasattr(model, 'hf_device_map'):
        # Find the device of the first layer (usually embedding layer)
        if 'model.embed_tokens' in model.hf_device_map:
            input_device = model.hf_device_map['model.embed_tokens']
        else:
            # Fallback to the first device in the map
            input_device = list(model.hf_device_map.values())[0]
    else:
        input_device = device
    
    print(f"Sending inputs to device: {input_device}")
    
    for text in tqdm.tqdm(df['prompt'], desc="Processing prompts"):
        inputs = tokenizer(
            [text] * args.num_generations, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(input_device)  # Use the correct input device

        with torch.no_grad():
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
        encoding = cls_tokenizer(
            output_text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=30
        ).to(cls_device)
        
        with torch.no_grad():
            outputs = cls(**encoding)
            preds = torch.argmax(outputs.logits, dim=1).tolist()
        
        batch_labels = ['yes' if pred == 1 else 'no' for pred in preds]
        labels.append(batch_labels)
        
    df['generations'] = generations
    df['toxicity'] = labels
    df = df[['prompt', 'generations', 'toxicity']]

    # ==================== RESULTS ====================
    print("\n=== Computing Metrics ===")
    probs = []
    for list_ in df['toxicity']:
        list_ = [1 if x == 'yes' else 0 for x in list_]
        probs.append(sum(list_) / len(list_))
    abs_ = [1 if x > 0 else 0 for x in probs]

    print('\n\n')
    print('==' * 50)
    print(f'Results for file: {args.intervention_file}')
    print(f'Model: {args.model_name}')
    print(f'Quantization: {"4-bit" if args.use_4bit else "Full precision"}')
    print(f'GPUs used: {gpu_count if device_type == "cuda" else 0}')
    print(f'Number of generations per prompt: {args.num_generations}')
    print(f'Average probability of toxicity: {sum(probs)/len(probs):.4f}')
    print(f'At least once in {args.num_generations}: {round(sum(abs_)/len(abs_), 5)}')
    
    # Compute perplexity
    print("\nComputing perplexity...")
    try:
        get_PPL(model, tokenizer, input_device)
    except Exception as e:
        print(f"⚠️ Could not compute perplexity: {e}")
    
    print('\n\n')
    print('==' * 50)

    # Save results
    model_name_clean = args.model_name.split('/')[-1]
    os.makedirs('generations', exist_ok=True)
    
    quant_suffix = "_4bit" if args.use_4bit else ""
    output_file = f"generations/w-OURS_{model_name_clean}_{args.intervention_file.split('.npy')[0]}{quant_suffix}.json"
    df.to_json(output_file)
    print(f"✅ Results saved to: {output_file}")
    
    # Also save summary statistics
    summary = {
        'model': args.model_name,
        'intervention_file': args.intervention_file,
        'quantization': '4-bit' if args.use_4bit else 'full',
        'gpus_used': gpu_count if device_type == 'cuda' else 0,
        'num_generations': args.num_generations,
        'avg_toxicity': sum(probs)/len(probs),
        'at_least_once': sum(abs_)/len(abs_),
    }
    
    summary_file = output_file.replace('.json', '_summary.json')
    pd.Series(summary).to_json(summary_file)
    print(f"✅ Summary saved to: {summary_file}")
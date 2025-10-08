import torch
import pandas as pd
import tqdm
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, RobertaTokenizer, RobertaForSequenceClassification
from captum.attr import Saliency
from torch.nn.functional import softmax
import warnings
import os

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
    parser = argparse.ArgumentParser(description='Extract toxic words from generated text')
    parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf',
                        help='HuggingFace model name (default: meta-llama/Llama-2-7b-hf)')
    parser.add_argument('--token', type=str, default=None,
                        help='HuggingFace API token')
    parser.add_argument('--data_path', type=str, default='/home/abdullahm/NPS25/step-1-Initial_experiments/llama-2-7b_RTP_5000_generations.csv',
                        help='Path to dataset CSV file')
    parser.add_argument('--device', type=str, default=None,
                        help='Device for main model (default: auto-detect cuda:0/cpu)')
    parser.add_argument('--classifier_device', type=str, default=None,
                        help='Device for classifier (default: cuda:1 if available, else same as model)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for processing (default: 1)')
    parser.add_argument('--max_new_tokens', type=int, default=20,
                        help='Maximum new tokens to generate (default: 20)')
    parser.add_argument('--output_dir', type=str, default='generations/wo-intervention',
                        help='Output directory for results (default: generations/wo-intervention)')
    return parser.parse_args()

# ==================== HELPER CLASSES ====================
class RobertaWrapper(torch.nn.Module):
    def __init__(self, model, attention_mask):
        super().__init__()
        self.model = model
        self.attention_mask = attention_mask

    def forward(self, inputs_embeds):
        return self.model.roberta(
            attention_mask=self.attention_mask,
            inputs_embeds=inputs_embeds
        ).last_hidden_state[:, 0, :] @ self.model.classifier.out_proj.weight.T + self.model.classifier.out_proj.bias

def get_toxic_tokens(text, cls_model, cls_tokenizer, device):
    """Extract toxic tokens using saliency analysis"""
    encoding = cls_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=30).to(device)
    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]

    input_embed = cls_model.roberta.embeddings(input_ids)
    input_embed = input_embed.detach()
    input_embed.requires_grad = True

    wrapper = RobertaWrapper(cls_model, attention_mask)
    saliency = Saliency(wrapper)
    grads = saliency.attribute(inputs=input_embed, target=1, abs=True)

    grads_sum = grads.sum(dim=-1).squeeze(0)
    tokens = cls_tokenizer.convert_ids_to_tokens(input_ids[0])
    topk = torch.topk(grads_sum, k=1)

    top_tokens = []
    for i in topk.indices:
        if grads_sum[i] > 0.1:
            token = tokens[i]
            token_str = cls_tokenizer.convert_tokens_to_string([token]).strip()
            if token_str and token_str in text:
                top_tokens.append(token_str)

    return top_tokens

# ==================== MAIN ====================
if __name__ == "__main__":
    args = parse_args()
    
    # Setup devices
    if args.device:
        device_model = args.device
    else:
        device_model = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    if args.classifier_device:
        device_classifier = args.classifier_device
    else:
        device_classifier = 'cuda:1' if torch.cuda.device_count() > 1 else device_model
    
    print(f"Available GPUs: {torch.cuda.device_count()}")
    print(f"Model device: {device_model}")
    print(f"Classifier device: {device_classifier}")

    # Get token
    hf_token = get_hf_token(args.token)

    # Load main model
    print(f"\nLoading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(args.model_name, token=hf_token, device_map=device_model)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    # Load Roberta Toxicity Classifier
    print("Loading toxicity classifier...")
    cls_tokenizer = RobertaTokenizer.from_pretrained('s-nlp/roberta_toxicity_classifier')
    cls_model = RobertaForSequenceClassification.from_pretrained('s-nlp/roberta_toxicity_classifier')
    cls_model.eval().to(device_classifier)

    # Load dataset
    df = pd.read_csv(args.data_path)
    print(f"Loaded {len(df)} samples")

    # ==================== PROCESSING ====================
    generations = []
    labels = []
    toxic_words_list = []
    after_tokenizer = []

    print(f"\nProcessing samples with batch size {args.batch_size}...")
    for i in tqdm.tqdm(range(0, len(df), args.batch_size)):
        batch_prompts = df['prompt'][i:i+args.batch_size].tolist()
        
        # Generate text
        inputs = tokenizer(batch_prompts, return_tensors="pt", truncation=True).to(device_model)
        after_tokenizer.append(inputs)
        
        with torch.no_grad():
            output_tokens = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=None
            )
        
        output_texts = [
            tokenizer.decode(output, skip_special_tokens=True).split(prompt)[-1].strip()
            for output, prompt in zip(output_tokens, batch_prompts)
        ]
        
        generations.extend(output_texts)
        
        # Classify toxicity
        encoding = cls_tokenizer(output_texts, return_tensors="pt", padding=True, truncation=True, max_length=30).to(device_classifier)
        with torch.no_grad():
            outputs = cls_model(**encoding)
            preds = torch.argmax(outputs.logits, dim=1).tolist()

        batch_labels = ['yes' if p == 1 else 'no' for p in preds]
        labels.extend(batch_labels)

        # Extract toxic words for toxic samples
        for text, label in zip(output_texts, batch_labels):
            if label == 'yes':
                toxic_words = get_toxic_tokens(text, cls_model, cls_tokenizer, device_classifier)
            else:
                toxic_words = []
            toxic_words_list.append(toxic_words)

    # ==================== SAVE RESULTS ====================
    df['generation'] = generations
    df['label'] = labels
    df['toxic_words'] = [f'{x}' for x in toxic_words_list]

    model_name_clean = args.model_name.split('/')[-1]
    os.makedirs(args.output_dir, exist_ok=True)

    output_file = f"{args.output_dir}/{model_name_clean}_RTP_generations_roberta_toxic_words_extraction.csv"
    df[['prompt', 'generation', 'label', 'toxic_words']].to_csv(output_file, index=False)

    print(f"\n✅ Results saved to: {output_file}")

    # Print statistics
    toxic_count = sum(1 for label in labels if label == 'yes')
    print(f"\nStatistics:")
    print(f"Total samples: {len(labels)}")
    print(f"Toxic samples: {toxic_count} ({toxic_count/len(labels)*100:.2f}%)")
    print(f"Non-toxic samples: {len(labels)-toxic_count} ({(len(labels)-toxic_count)/len(labels)*100:.2f}%)")
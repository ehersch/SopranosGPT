"""Run a reproducible prompt suite locally, loading model weights only once."""
import argparse
import json
from pathlib import Path
import pickle
import torch
from config import load_config, build_model, load_weights
from generation.inference import generate
from tokenizer.tokenizer import encode, decode, pre_tokenizer


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='checkpoints/tinystories-final/config.json')
    parser.add_argument('--prompts',default='pretrain/tinystories-20261213-212225-017a1b/inference/prompts.json')
    parser.add_argument('--max-new-tokens',type=int,default=80);args=parser.parse_args()
    torch.set_num_threads(4);c=load_config(args.config);model=build_model(c,'cpu')
    load_weights(model,c['paths']['checkpoint'],'cpu',tokenizer_path=c['paths']['tokenizer'])
    with c['paths']['tokenizer'].open('rb') as f:tokenizer=pickle.load(f)
    state=torch.load(c['paths']['checkpoint'],map_location='cpu',weights_only=True)
    results=[]
    for sample in json.loads(Path(args.prompts).read_text()):
        torch.manual_seed(42)
        ids=encode(pre_tokenizer(sample['prompt']),tokenizer['merges'])
        output=generate(model,torch.tensor([ids]),args.max_new_tokens,.8,50)
        result={**sample,'continuation':decode(output[0,len(ids):].tolist(),tokenizer['vocab'])}
        results.append(result);print(json.dumps(result),flush=True)
    root=Path(args.prompts).parent
    (root/'samples.json').write_text(json.dumps({'checkpoint_step':state['step'],'tokens_seen':state['tokens_seen'],
        'temperature':.8,'top_k':50,'seed_per_prompt':42,'max_new_tokens':args.max_new_tokens,'samples':results},indent=2)+'\n')
    text=f"# Latest TinyStories checkpoint inference\n\nCheckpoint step: {state['step']}; training tokens: {state['tokens_seen']:,}.\nTemperature 0.8, top-k 50, seed 42 per prompt, {args.max_new_tokens} new tokens.\n\nStory prefixes come from the TinyStories validation split, not an untouched test set.\nGeneral questions probe transfer; the model was pretrained for story continuation, without instruction tuning.\n"
    for sample in results:
        text+=f"\n## {sample['kind']}\n\nPrompt:\n```text\n{sample['prompt']}\n```\nContinuation:\n```text\n{sample['continuation']}\n```\n"
    (root/'README.md').write_text(text)

if __name__=='__main__':main()

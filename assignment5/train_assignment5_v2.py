"""Yuqian Zhou | Assignment 5: GPT-2 SFT + rule-based policy gradient."""
import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import argparse, json, random, re
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL='openai-community/gpt2'
PREFIX='The'
SUFFIX='.'
OUT=Path(__file__).resolve().parent/'results_v2'

def reward(text):
    text = text.strip()
    start = bool(re.match(r"^The\b", text))
    end = text.endswith(SUFFIX)
    words = re.findall(r"\b\w+\b", text.lower())
    valid_body = len(set(words)) >= 4
    # Separate rewards give useful feedback even when only one rule is met.
    score = 3.0 * start + 3.0 * end + 2.0 * (start and end and valid_body)
    score -= 2.0 * (not valid_body)
    return score, bool(start and end and valid_body)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sft-samples',type=int,default=128)
    p.add_argument('--rl-steps',type=int,default=240)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--checkpoint',type=str,default=None)
    a=p.parse_args()
    random.seed(42); torch.manual_seed(42)
    device=torch.device(('mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    print('Device:',device,flush=True)
    OUT.mkdir(exist_ok=True)
    checkpoint=a.checkpoint or str(Path(__file__).resolve().parent/'results'/'sft_model')
    existing=Path(checkpoint).joinpath('config.json').exists()
    if a.checkpoint and not existing: raise FileNotFoundError(checkpoint)
    tok=AutoTokenizer.from_pretrained(checkpoint if existing else MODEL)
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(checkpoint if existing else MODEL, attn_implementation='eager').to(device)
    model.config.use_cache=False
    # Freeze most layers for a memory-conscious classroom experiment.
    for param in model.parameters(): param.requires_grad_(False)
    for module in [model.transformer.h[-1],model.transformer.ln_f]:
        for param in module.parameters(): param.requires_grad_(True)
    params=[x for x in model.parameters() if x.requires_grad]
    def prompt_ids(s):
        return tok(s,add_special_tokens=False,return_tensors='pt').input_ids[:,-96:].to(device)
    if not existing:
        print('Stage 1: Nectar supervised fine-tuning',flush=True)
        ds=load_dataset('berkeley-nest/Nectar',split='train',streaming=True)
        opt=torch.optim.AdamW(params,lr=5e-5)
        model.train(); count=0
        for row in ds:
            if not row.get('good_natured') or row.get('turns')!=1 or not row.get('answers'): continue
            best=min(row['answers'],key=lambda x:x['rank'])['answer']
            x=prompt_ids(row['prompt']); y=tok(' '+best.strip(),add_special_tokens=False,return_tensors='pt').input_ids[:,:95].to(device)
            if y.numel()==0: continue
            if y.shape[1]<95: y=torch.cat([y,torch.tensor([[tok.eos_token_id]],device=device)],1)
            ids=torch.cat([x,y],1); labels=ids.clone(); labels[:,:x.shape[1]]=-100
            opt.zero_grad(); loss=model(ids,labels=labels).loss; loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
            count+=1
            if count%16==0: print(f'SFT {count}/{a.sft_samples}: loss={loss.item():.3f}',flush=True)
            if count>=a.sft_samples: break
        if count<a.sft_samples: raise RuntimeError('Not enough eligible Nectar samples')
        Path(checkpoint).mkdir(parents=True, exist_ok=True); model.save_pretrained(checkpoint); tok.save_pretrained(checkpoint)
        del opt
    else: print('Using existing SFT checkpoint:',checkpoint,flush=True)
    train_questions=['What is machine learning?','Why do people read books?','What is a computer?','How do plants grow?','What is data analysis?','Why is exercise useful?','What is a database?','What is a good study habit?']
    test_questions=['What is a neural network?','Why is sleep important?','What is a programming language?','How does rain form?','What is a library?','Why do we recycle?']
    def sample(question,n):
        x=prompt_ids('\n\nHuman: '+question+'\n\nAssistant: ').repeat(n,1)
        with torch.no_grad():
            ids=model.generate(x,attention_mask=torch.ones_like(x),do_sample=True,temperature=1.0,top_k=0,top_p=1.0,max_new_tokens=24,pad_token_id=tok.eos_token_id,use_cache=True)
        return x,ids[:,x.shape[1]:]
    def evaluate():
        model.eval(); records=[]
        # Same random seed and prompts for before/after comparison.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            for q in test_questions:
                _,ys=sample(q,8)
                for y in ys:
                    text=tok.decode(y,skip_special_tokens=True); r,ok=reward(text)
                    records.append(dict(question=q,response=text,reward=r,format_ok=ok))
        return dict(mean_reward=sum(x['reward'] for x in records)/len(records),format_rate=sum(x['format_ok'] for x in records)/len(records),examples=records)
    before=evaluate(); print('Before RL:',before['mean_reward'],before['format_rate'],flush=True)
    opt=torch.optim.AdamW(params,lr=1e-4); history=[]
    # Evaluation mode disables dropout but still allows gradients in forward passes.
    model.eval()
    for step in range(a.rl_steps):
        q=random.choice(train_questions); x,y=sample(q,a.batch_size)
        texts=tok.batch_decode(y,skip_special_tokens=True)
        scores=torch.tensor([reward(t)[0] for t in texts],device=device)
        # Leave-one-out baseline is independent of each sampled action sequence.
        advantage=scores-(scores.sum()-scores)/(len(scores)-1) if len(scores)>1 else scores
        ids=torch.cat([x,y],1); logits=model(ids).logits[:,x.shape[1]-1:-1,:]
        logp=F.log_softmax(logits,dim=-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        # Include first EOS, exclude padding after EOS.
        eos=(y==tok.eos_token_id).long(); mask=(eos.cumsum(1)-eos)==0
        seq_logp=(logp*mask).sum(1)
        loss=-(advantage.detach()*seq_logp).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
        history.append(scores.mean().item())
        if (step+1)%10==0: print(f'RL {step+1}/{a.rl_steps}: mean reward={sum(history[-10:])/len(history[-10:]):.3f}',flush=True)
    after=evaluate(); print('After RL:',after['mean_reward'],after['format_rate'],flush=True)
    model.save_pretrained(OUT/'rl_model'); tok.save_pretrained(OUT/'rl_model')
    (OUT/'metrics.json').write_text(json.dumps(dict(before=before,after=after,reward_history=history,settings=dict(vars(a), prefix=PREFIX, suffix=SUFFIX, minimum_unique_words=4)),indent=2))
    plt.plot(range(1,len(history)+1),history,alpha=.4,label='Batch mean reward')
    if len(history)>=10: plt.plot(range(10,len(history)+1),[sum(history[i-9:i+1])/10 for i in range(9,len(history))],label='10-step moving average')
    plt.xlabel('RL update'); plt.ylabel('Reward'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'reward_curve.png'); plt.close()
    print('Saved results to',OUT,flush=True)

if __name__=='__main__': main()

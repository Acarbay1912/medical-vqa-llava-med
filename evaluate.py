"""Reconstructed evaluation: constrained questions and exploratory open-ended metrics."""
import argparse, csv, json, re
from collections import Counter, defaultdict
import torch
from peft import PeftModel
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX
from train import MODEL, load_model, load_data, prompt_parts, answer_text

def normalize(s):
    return ' '.join(re.findall(r'\w+', s.lower()))

def token_f1(a,b):
    a,b = normalize(a).split(),normalize(b).split()
    common = sum((Counter(a)&Counter(b)).values())
    return 2*common/(len(a)+len(b)) if a and b else float(a==b)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True); p.add_argument('--template',required=True)
    p.add_argument('--model',default=MODEL); p.add_argument('--adapter'); p.add_argument('--split',default='test'); p.add_argument('--output',default='predictions.csv')
    args=p.parse_args()
    tok,model,processor,_=load_model(args.model)
    if args.adapter: model=PeftModel.from_pretrained(model,args.adapter)
    model.eval(); rows=[]; groups=defaultdict(list)
    for row in load_data(args.data,args.split):
        kind=row['question_type']; ref=answer_text(row)
        ids=tokenizer_image_token(prompt_parts(row,args.template),tok,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(model.device)
        img=process_images([row['image'].convert('RGB')],processor,model.config).to(model.device,dtype=torch.float16)
        with torch.inference_mode():
            out=model.generate(ids,images=img,do_sample=False,max_new_tokens=64 if kind=='open' else 8)
        # Native model versions may return generated tokens alone or input + generated tokens.
        seq=out[0]
        if len(seq)>=ids.shape[1] and torch.equal(seq[:ids.shape[1]],ids[0]): seq=seq[ids.shape[1]:]
        pred=tok.decode(seq,skip_special_tokens=True).strip()
        if kind=='closed':
            match=re.match(r'^\s*(yes|no)\b',pred,re.I); parsed=match.group(1).lower() if match else ''
        elif kind=='multiple_choice':
            match=re.match(r'^\s*\(?([A-D])\b',pred,re.I); parsed=match.group(1).upper() if match else ''
        else: parsed=pred
        exact=int(normalize(parsed)==normalize(ref)); f1=token_f1(parsed,ref)
        record=dict(question_type=kind,modality=row.get('modality','unknown'),question=row['question'],reference=ref,prediction=pred,parsed=parsed,exact=exact,token_f1=f1)
        rows.append(record); groups[kind].append(record); groups[kind+'/'+record['modality']].append(record)
        if kind in ('closed','multiple_choice'): groups['closed_and_mc'].append(record)
        groups['all'].append(record)
    if not rows: raise ValueError('Empty evaluation split')
    with open(args.output,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary={k:dict(n=len(v),exact_match=sum(r['exact'] for r in v)/len(v),token_f1=sum(r['token_f1'] for r in v)/len(v)) for k,v in groups.items()}
    with open(args.output+'.json','w') as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()

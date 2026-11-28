"""Reconstructed native LLaVA-Med QLoRA training pipeline (not original submission)."""
import argparse
import torch
from datasets import load_from_disk, DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

MODEL = 'microsoft/llava-med-v1.5-mistral-7b'

def load_data(path, split):
    ds = load_from_disk(path)
    return ds[split] if isinstance(ds, DatasetDict) else ds

def prompt_parts(row, template):
    question = row['question']
    kind = row['question_type']
    if kind == 'multiple_choice':
        choices = row['choices']
        if isinstance(choices, dict):
            options = list(choices.items())
        else:
            options = list(zip('ABCD', choices))
        question += '\n' + '\n'.join(f'{k}. {v}' for k,v in options)
        question += '\nAnswer with the option letter only.'
    elif kind == 'closed':
        question += '\nAnswer yes or no only.'
    conv = conv_templates[template].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()

def answer_text(row):
    ans = str(row['answer']).strip()
    if row['question_type'] == 'closed':
        if ans.lower() not in ('yes', 'no'):
            raise ValueError(f'Unexpected closed answer: {ans}')
        return ans.lower()
    if row['question_type'] == 'multiple_choice':
        if ans.upper() in ('A','B','C','D'):
            return ans.upper()
        choices = row['choices']
        pairs = choices.items() if isinstance(choices, dict) else zip('ABCD', choices)
        matches = [k for k,v in pairs if str(v).strip().lower() == ans.lower()]
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely map answer to option: {ans}')
        return matches[0]
    return ans

def load_model(model_path):
    # Native repository builder supplies the correct multimodal model and vision processor.
    return load_pretrained_model(model_path, None, 'llava-med-v1.5-mistral-7b', load_4bit=True, device_map='auto')

class Collator:
    def __init__(self, tokenizer, processor, config, template):
        self.tokenizer, self.processor, self.config, self.template = tokenizer, processor, config, template
    def __call__(self, rows):
        ids, labels, images = [], [], []
        for row in rows:
            prefix = tokenizer_image_token(prompt_parts(row, self.template), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
            suffix = self.tokenizer(answer_text(row), add_special_tokens=False, return_tensors='pt').input_ids[0]
            suffix = torch.cat([suffix, torch.tensor([self.tokenizer.eos_token_id])])
            ids.append(torch.cat([prefix, suffix]))
            labels.append(torch.cat([torch.full_like(prefix, IGNORE_INDEX), suffix]))
            images.append(row['image'].convert('RGB'))
        pad = self.tokenizer.pad_token_id
        input_ids = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad)
        lengths = torch.tensor([len(x) for x in ids])
        return dict(input_ids=input_ids, labels=torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX), attention_mask=torch.arange(input_ids.shape[1])[None,:] < lengths[:,None], images=process_images(images,self.processor,self.config).half())

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='Hugging Face DatasetDict saved with save_to_disk; train and validation splits')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--template', required=True, help='Conversation template key in installed native LLaVA-Med repository')
    p.add_argument('--output', default='outputs/adapter')
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--resume', default=None)
    args = p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    tok, model, processor, _ = load_model(args.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    targets = [n for n,m in model.named_modules() if n.endswith(('q_proj','k_proj','v_proj','o_proj')) and 'vision_tower' not in n and 'mm_projector' not in n]
    if not targets: raise RuntimeError('No language attention projections found')
    model = get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=args.alpha,lora_dropout=0.05,target_modules=targets,bias='none',task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    eligible = lambda r: r['question_type'] in ('closed','multiple_choice')
    train = load_data(args.data,'train').filter(eligible)
    val = load_data(args.data,'validation').filter(eligible)
    config = TrainingArguments(output_dir=args.output, per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=args.accumulation, learning_rate=args.lr, num_train_epochs=args.epochs, fp16=True, gradient_checkpointing=True, remove_unused_columns=False, logging_steps=10, eval_strategy='epoch', save_strategy='epoch', report_to='none', seed=42, label_names=['labels'])
    trainer = Trainer(model=model,args=config,train_dataset=train,eval_dataset=val,data_collator=Collator(tok,processor,model.config,args.template))
    trainer.train(resume_from_checkpoint=args.resume)
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)

if __name__ == '__main__': main()

import os
import json
import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from datasets import load_dataset, DatasetDict, Audio
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    HubertForCTC,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_utils import get_last_checkpoint
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.normalizers import Lowercase, NFD, StripAccents
from tokenizers import normalizers
import evaluate
import wandb
from huggingface_hub import login
import argparse
import toml

MODEL_NAME = "ajesujoba/AfriHuBERT"  
OUTPUT_DIR = "./hubert-bpe-finetuned"
CACHE_DIR = "./cache"

DATASET_NAME = "fortunedavis/ffstc_asr_base"

MAX_DURATION_SECONDS = 20.0
MIN_DURATION_SECONDS = 0.5
SAMPLING_RATE = 16000

VOCAB_SIZE = 1000
MIN_FREQUENCY = 2 
SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>", "|"]  

BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2
NUM_EPOCHS = 5
LEARNING_RATE = 3e-4
WARMUP_STEPS = 500
SAVE_STEPS = 500
EVAL_STEPS = 500
LOGGING_STEPS = 100
FP16 = torch.cuda.is_available()


def prepare_dataset(batch):
    audio = batch["audio"]
    
    batch["input_values"] = processor(
        audio["array"], 
        sampling_rate=audio["sampling_rate"]
    ).input_values[0]
    batch["input_length"] = len(batch["input_values"])
    
    with processor.as_target_processor():
        batch["labels"] = processor(batch["fongbe"]).input_ids
    
    return batch


def filter_by_duration(batch):
    duration = len(batch["audio"]["array"]) / batch["audio"]["sampling_rate"]
    return MIN_DURATION_SECONDS < duration < MAX_DURATION_SECONDS


@dataclass
class DataCollatorCTCWithPadding:
  
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:

        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        
        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )
        
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(
                label_features,
                padding=self.padding,
                return_tensors="pt",
            )
        
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        
        batch["labels"] = labels
        
        return batch

def compute_metrics(pred):
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")
    
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)
    
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id
    
    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
    
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    
    return {"wer": wer, "cer": cer}

def setup_wandb(config, model):
    if config["logging"]["enable_save_to_db"]:
        if "run_id" in config["wandb"]:
            print(config["wandb"]["run_id"])
            wandb.init(id=config["wandb"]["run_id"], resume="must", project=config["wandb"]["wandb_project"])
        else:
            wandb.init(project=config["wandb"]["wandb_project"])
            wandb.watch(model, log=config["wandb"]["wandb_watch"], log_freq=config["wandb"]["log_freq"])


def main(config):
    print("=" * 80)
    print("HuBERT Fine-tuning with BPE Tokenization")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    print("\n[1/6] Loading dataset...")
    dataset = load_dataset(
        DATASET_NAME,
        cache_dir=CACHE_DIR,
        trust_remote_code=True
    )
    
    login(config["credentials"]["huggingface_token"])

    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    
    print(f"Dataset loaded: {dataset}")
    
    print("\n[2/6] Filtering by duration...")
    dataset = dataset.filter(filter_by_duration, num_proc=4)
    print(f"Filtered dataset: {dataset}")
    
    
    wandb.login(key=config["credentials"]["wandb_key"])
        
    print("\n[3/6] Training BPE tokenizer...")
    
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    
    tokenizer.normalizer = normalizers.Sequence([
        NFD(),
        Lowercase(),
        StripAccents()
    ])
    
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    
    def get_training_corpus():
        """Generator to yield training texts in batches"""
        batch_size = 1000
        for i in range(0, len(dataset["train"]), batch_size):
            batch = dataset["train"][i : i + batch_size]
            yield batch["fongbe"]
    
    print("Training BPE on training corpus...")
    tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)
    
    tokenizer_file = os.path.join(OUTPUT_DIR, "tokenizer.json")
    tokenizer.save(tokenizer_file)
    print(f"BPE tokenizer trained with {tokenizer.get_vocab_size()} tokens")
    
    vocab_dict = tokenizer.get_vocab()
   
    vocab_file = os.path.join(OUTPUT_DIR, "vocab.json")
    with open(vocab_file, "w") as f:
        json.dump(vocab_dict, f, ensure_ascii=False, indent=2)
    
    print(f"Vocabulary size: {len(vocab_dict)}")
    print(f"Sample tokens: {list(vocab_dict.keys())[:20]}")
    
  
    print("\n[4/6] Creating processor with BPE tokenizer...")
    
    global processor
    
    ctc_tokenizer = Wav2Vec2CTCTokenizer(
        vocab_file,
        unk_token="<unk>",
        pad_token="<pad>",
        word_delimiter_token="|",
        bos_token="<s>",
        eos_token="</s>",
    )
    
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=SAMPLING_RATE,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True
    )
    
    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=ctc_tokenizer
    )
    
    processor.save_pretrained(OUTPUT_DIR)
    
    print(f"Processor created with BPE tokenizer")
    print(f"Vocabulary size: {len(processor.tokenizer)}")
    
    print("\n[5/6] Preparing dataset...")
    
    dataset = dataset.map(
        prepare_dataset,
        remove_columns=dataset["train"].column_names,
        num_proc=4
    )
    
    print("\n[6/6] Loading model...")
    
    model = HubertForCTC.from_pretrained(
        MODEL_NAME,
        attention_dropout=0.1,
        hidden_dropout=0.1,
        feat_proj_dropout=0.0,
        mask_time_prob=0.05,
        layerdrop=0.1,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        cache_dir=CACHE_DIR
    )
    
    model.freeze_feature_encoder()
    
    print(f"Model loaded with {model.num_parameters():,} parameters")
    
    setup_wandb(config, model)
    
  
    print("\n" + "=" * 80)
    print("Training Configuration")
    print("=" * 80)
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        group_by_length=True,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        evaluation_strategy="steps",
        num_train_epochs=NUM_EPOCHS,
        fp16=FP16,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        logging_steps=LOGGING_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        save_total_limit=2,
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        report_to="wandb" if config["logging"]["enable_save_to_db"] else "tensorboard",
        greater_is_better=False,
    )
    
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation steps: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Number of epochs: {NUM_EPOCHS}")
    print(f"FP16: {FP16}")
    
 
    print("\n" + "=" * 80)
    print("Initializing Trainer")
    print("=" * 80)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=processor.feature_extractor,
        data_collator=DataCollatorCTCWithPadding(processor=processor),
        compute_metrics=compute_metrics,
    )
    
    
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)
    
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
    
    if last_checkpoint is not None:
        print(f"Resuming from checkpoint: {last_checkpoint}")
    
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\n" + "=" * 80)
    print("Saving Model")
    print("=" * 80)
    
    trainer.save_model()
    trainer.save_state()
    
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    
  
    print("\n" + "=" * 80)
    print("Final Evaluation")
    print("=" * 80)
    
    metrics = trainer.evaluate()
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"Final WER: {metrics['eval_wer']:.4f}")
    print(f"Final CER: {metrics['eval_cer']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hubert fine-tuning")
    parser.add_argument('-c', '--config', required=True, type=str, help="Path to config file")
    args = parser.parse_args()
    config = toml.load(args.config)
    main(config)
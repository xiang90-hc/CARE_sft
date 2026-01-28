"""
Fine-tuning example for Qwen-2.5-1.5B using LoRA (Low-Rank Adaptation) with Hugging Face Accelerator.
"""

import os
import json
import math
import logging
import torch
import argparse
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = get_logger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen-2.5-1.5B with LoRA and Accelerator")
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="/scratch/gilbreth/xiang90/models/Qwen2.5B-1.5B-Instruct",
        help="Path to pretrained model or model identifier from huggingface.co/models"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="/scratch/gilbreth/xiang90/models/Qwen2.5B-1.5B-Finetuned", 
        help="The output directory where the model predictions and checkpoints will be written."
    )
    parser.add_argument(
        "--data_path", 
        type=str, 
        default="/scratch/gilbreth/xiang90/CARE_SFT/care_sft_dataset",
        help="Path to the training data."
    )
    parser.add_argument(
        "--num_train_epochs", 
        type=int, 
        default=30, 
        help="Total number of training epochs to perform."
    )
    parser.add_argument(
        "--per_device_train_batch_size", 
        type=int, 
        default=2,
        help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--per_device_eval_batch_size", 
        type=int, 
        default=1, 
        help="Batch size (per device) for the evaluation dataloader."
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=2e-4, 
        help="Initial learning rate (after the potential warmup period) to use."
    )
    parser.add_argument(
        "--save_steps", 
        type=int, 
        default=200, 
        help="Save checkpoint every X updates steps."
    )
    parser.add_argument(
        "--gradient_accumulation_steps", 
        type=int, 
        default=4,
        help="Number of updates steps to accumulate before performing a backward/update pass."
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42, 
        help="A seed for reproducible training."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Whether to use mixed precision. Choose from 'no', 'fp16', 'bf16'."
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=15000,
        help="Maximum sequence length."
    )
    return parser.parse_args()


def get_last_checkpoint(folder):
    if not os.path.isdir(folder):
        return None
    subdirs = [
        os.path.join(folder, d)
        for d in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, d)) and (d.startswith("checkpoint-step-") or d.startswith("checkpoint-epoch-"))
    ]
    if not subdirs:
        return None
    
    def extract_step(path):
        try:
            name = path.split(os.path.sep)[-1]
            if "step-" in name:
                return int(name.split("step-")[-1])
            # Fallback for epoch based (assuming some conversion or just ignoring)
            # Prioritize step-based
            return -1 
        except ValueError:
            return -1

    try:
        subdirs.sort(key=extract_step)
        if extract_step(subdirs[-1]) == -1:
             return None
        return subdirs[-1]
    except ValueError:
        return None

def train(args):
    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard",
        project_dir=args.output_dir
    )
    
    # Log accelerator state
    logger.info(accelerator.state, main_process_only=False)

    # Initialize trackers
    if accelerator.is_main_process:
        accelerator.init_trackers("Qwen_Finetuning", config=vars(args))

    # Set seed
    set_seed(args.seed)

    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    accelerator.wait_for_everyone()

    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    logger.info(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    # Configure LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    if accelerator.is_main_process:
        model.print_trainable_parameters()

    # Prepare Data
    logger.info("Preparing data...")
    training_data = []
    if os.path.exists(args.data_path):
        with open(args.data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    training_data.append(json.loads(line))
    else:
        logger.warning(f"Data file not found at {args.data_path}. Creating dummy data for testing.")
        training_data = [
             {"messages": [{"role": "user", "content": "Test"}, {"role": "assistant", "content": "Response"}]} 
        ] * 10
    
    raw_dataset = Dataset.from_list(training_data)

    def preprocess_function(examples):
        model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}
        
        for messages in examples["messages"]:
            """# Apply chat template
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            tokenized_inputs = tokenizer(
                text,
                truncation=True,
                max_length=2048, # Increased max length for safety
                padding=False,
                add_special_tokens=False
            )
            
            input_ids = tokenized_inputs["input_ids"]
            attention_mask = tokenized_inputs["attention_mask"]
            labels = input_ids.copy()

            # Mask non-assistant tokens
            # Strategy: find "identifier" of assistant start and end. 
            # Qwen 2.5 uses ChatML:
            # <|im_start|>system...<|im_end|>\n<|im_start|>user...<|im_end|>\n<|im_start|>assistant...<|im_end|>\n
            
            # We want to train on "...<|im_end|>" part of assistant.
            # But simpler: just use the offset mapping or re-construct?
            # Re-construction is safer.
            
            # Helper to tokenize parts"""
            def tokenize(t): 
                return tokenizer(t, add_special_tokens=False)["input_ids"]
            
            """
            # Reset labels to -100 (ignore)
            labels = [-100] * len(input_ids)
            
            # Re-build to find locations
            current_idx = 0
            
            # Note: This simple reconstruction assumes exact tokenization match. 
            # Using ChatML specific tokens:
            # <|im_start|> = 151644
            # <|im_end|> = 151645
            # assistant = "assistant"
            
            # Ideally we iterate over messages and build up.
            
            # Faster approach: just iterate messages
            """
            built_input_ids = []
            built_labels = []
            
            for message in messages:
                role = message["role"]
                content = message["content"]
                
                # Header: <|im_start|>role\n
                header_text = f"<|im_start|>{role}\n"
                header_ids = tokenize(header_text)
                
                # Content: content<|im_end|>\n
                content_text = f"{content}<|im_end|>\n"
                content_ids = tokenize(content_text)
                
                built_input_ids.extend(header_ids)
                built_input_ids.extend(content_ids)
                
                # Labels
                built_labels.extend([-100] * len(header_ids))
                if role == "assistant":
                    # We train on content + <|im_end|>\n
                    # But usually <|im_end|> is enough. 
                    # Let's train on everything in content block.
                    built_labels.extend(content_ids)
                else:
                    built_labels.extend([-100] * len(content_ids))
            
            # Final truncation
            if len(built_input_ids) > 15000:
                built_input_ids = built_input_ids[:15000]
                built_labels = built_labels[:15000]
                
            model_inputs["input_ids"].append(built_input_ids)
            model_inputs["attention_mask"].append([1] * len(built_input_ids))
            model_inputs["labels"].append(built_labels)
            
        return model_inputs

    tokenized_dataset = raw_dataset.map(
        preprocess_function, 
        batched=True, 
        remove_columns=raw_dataset.column_names,
        desc="Running tokenizer on dataset"
    )
    
    # Debug: print first example to verify masking
    if accelerator.is_main_process:
        print("DEBUG: Checking first example labels...")
        ex = tokenized_dataset[0]
        ids = ex["input_ids"]
        lbls = ex["labels"]
        print("Decoded Input:", tokenizer.decode(ids))
        
        # Decode only trained tokens
        trained_ids = [l if l != -100 else tokenizer.pad_token_id for l in lbls]
        # Filter out pads for clean print
        visible_ids = [l for l in lbls if l != -100]
        print("Decoded Labels (Training on):", tokenizer.decode(visible_ids))
    
    #return

    # Split dataset
    split_dataset = tokenized_dataset.train_test_split(test_size=0.2)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    # DataLoaders
    # Use DataCollatorForSeq2Seq for dynamic padding of inputs and labels
    from transformers import DataCollatorForSeq2Seq
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, 
        padding=True,
        pad_to_multiple_of=8
    )
    train_dataloader = DataLoader(
        train_dataset, 
        shuffle=True, 
        collate_fn=data_collator, 
        batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(
        eval_dataset, 
        collate_fn=data_collator, 
        batch_size=args.per_device_eval_batch_size
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Scheduler
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=10,
        num_training_steps=max_train_steps,
    )

    # Prepare everything with Accelerator
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # Check for resume
    start_epoch = 0
    resume_step = 0
    resume_checkpoint = get_last_checkpoint(args.output_dir)
    if resume_checkpoint:
        logger.info(f"Resuming from checkpoint: {resume_checkpoint}")
        accelerator.load_state(resume_checkpoint)
        # Parse step from checkpoint name
        try:
            resume_step = int(resume_checkpoint.split("checkpoint-step-")[-1])
            start_epoch = resume_step // num_update_steps_per_epoch
            logger.info(f"Resuming at Global Step {resume_step}, Epoch {start_epoch}")
        except ValueError:
             logger.warning(f"Could not parse step from checkpoint name {resume_checkpoint}, starting from beginning (but with restored weights).")

    # Training Loop
    logger.info("Starting training...")
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    if accelerator.is_main_process:
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {args.num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_train_steps}")
        logger.info(f"  Resuming from step {resume_step}")

    # progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process, initial=resume_step)
    completed_steps = resume_step
    
    for epoch in range(start_epoch, args.num_train_epochs):
        model.train()
        
        # Determine how many steps to skip in this epoch if resuming
        steps_in_epoch_already = completed_steps % num_update_steps_per_epoch
        
        # Initialize epoch progress bar
        epoch_pbar = tqdm(
            total=num_update_steps_per_epoch, 
            initial=steps_in_epoch_already if epoch == start_epoch else 0,
            desc=f"Epoch {epoch+1}/{args.num_train_epochs}", 
            disable=not accelerator.is_local_main_process
        )
        
        # If we are starting a fresh epoch, steps_in_epoch_already should be 0 (from the perspective of this loop)
        # BUT if we resumed from step X, 'completed_steps' is X. 
        # epoch is calculated as X // steps_per_epoch.
        # So X % steps_per_epoch is indeed how many steps into this epoch we are.
        
        # However, we only need to skip for the FIRST epoch of the loop.
        # Subsequent epochs start from step 0.
        active_dataloader = train_dataloader
        if epoch == start_epoch and steps_in_epoch_already > 0:
             # We need to skip batches.
             # Note: One 'step' here corresponds to 'gradient_accumulation_steps' batches.
             # train_dataloader yields batches.
             # So we need to skip steps_in_epoch_already * args.gradient_accumulation_steps batches.
             batches_to_skip = steps_in_epoch_already * args.gradient_accumulation_steps
             logger.info(f"Skipping {batches_to_skip} batches for resume...")
             active_dataloader = accelerator.skip_first_batches(train_dataloader, batches_to_skip)
        
        for step, batch in enumerate(active_dataloader):
            with accelerator.accumulate(model):
                outputs = model(**batch)
                loss = outputs.loss
                accelerator.backward(loss)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            if accelerator.sync_gradients:
                epoch_pbar.update(1)
                completed_steps += 1
                
                # Update progress bar with loss
                epoch_pbar.set_postfix(loss=loss.item())

                # Log to TensorBoard
                accelerator.log({"loss": loss.item()}, step=completed_steps)

                # if completed_steps % 5 == 0:
                #      logger.info(f"Step {completed_steps}: Loss {loss.item()}")
                
                # Step-based saving
                if completed_steps > 0 and completed_steps % args.save_steps == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-step-{completed_steps}")
                        os.makedirs(checkpoint_dir, exist_ok=True)
                        
                        accelerator.save_state(checkpoint_dir)
                        
                        unwrapped_model = accelerator.unwrap_model(model)
                        unwrapped_model.save_pretrained(
                            checkpoint_dir, 
                            is_main_process=accelerator.is_main_process, 
                            save_function=accelerator.save,
                        )
                        tokenizer.save_pretrained(checkpoint_dir)
                        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        
        epoch_pbar.close()

        # Evaluation at end of epoch
        model.eval()
        losses = []
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
            
            loss = outputs.loss
            losses.append(accelerator.gather_for_metrics(loss.repeat(args.per_device_eval_batch_size)))

        losses = torch.cat(losses)
        try:
            eval_loss = torch.mean(losses)
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")

        # Log eval metrics
        accelerator.log(
            {
                "eval_loss": eval_loss,
                "perplexity": perplexity
            },
            step=completed_steps
        )
        
        logger.info(f"Epoch {epoch}: Eval Loss: {eval_loss} Perplexity: {perplexity}")
        
    # Save final model
    logger.info("Saving final model...")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            args.output_dir,
            is_main_process=accelerator.is_main_process,
            save_function=accelerator.save,
        )
        tokenizer.save_pretrained(args.output_dir)
        logger.info(f"Model saved to {args.output_dir}")

    accelerator.end_training()
    logger.info("Training completed!")

if __name__ == "__main__":
    args = parse_args()
    train(args)
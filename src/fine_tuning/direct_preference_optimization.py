# fine_tune_helpdesk_dpo.py
import logging
import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import DPOConfig, DPOTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_SFT_CKPT = "microsoft/Phi-3-mini-4k-instruct"
DPO_DATA = "training_data/dpo_it_help_desk_training_data.jsonl"
OUTPUT_DIR = "phi3-mini-helpdesk-dpo"

logger.info("=== DPO Fine-Tuning Setup ===")
logger.info("Base model: %s", BASE_SFT_CKPT)
logger.info("DPO data: %s", DPO_DATA)
logger.info("Output dir: %s", OUTPUT_DIR)

# 1️⃣ Model + tokenizer
logger.info("Loading tokenizer from %s...", BASE_SFT_CKPT)
tok = AutoTokenizer.from_pretrained(BASE_SFT_CKPT, padding_side="right", trust_remote_code=True)
logger.info("Tokenizer loaded (vocab_size=%d, pad_token_id=%s)", tok.vocab_size, tok.pad_token_id)

if not os.path.exists(BASE_SFT_CKPT):
    logger.warning("Local path not found; will download '%s' from Hugging Face Hub", BASE_SFT_CKPT)

logger.info("Configuring 4-bit quantization (BitsAndBytes)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,               # quantize weights to 4 bits :contentReference[oaicite:0]{index=0}
    bnb_4bit_use_double_quant=True,  # optional: nested quantization :contentReference[oaicite:1]{index=1}
    bnb_4bit_compute_dtype=torch.bfloat16,
)

logger.info("Loading base model (4-bit quantized)...")
base = AutoModelForCausalLM.from_pretrained(
    BASE_SFT_CKPT,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    quantization_config=bnb_config,
)
logger.info("Base model loaded (hidden_size=%d)", base.config.hidden_size)

logger.info("Applying LoRA adapter (r=8, alpha=16)...")
lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
   target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                    "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(base, lora_cfg)
logger.info("LoRA applied. Trainable params: %s", sum(p.numel() for p in model.parameters() if p.requires_grad))

# 2️⃣ Dataset
logger.info("Loading DPO dataset from %s...", DPO_DATA)
if not os.path.exists(DPO_DATA):
    logger.error("DPO data file not found: %s", DPO_DATA)
    raise FileNotFoundError(f"DPO data not found: {DPO_DATA}")
ds = load_dataset("json", data_files=DPO_DATA, split="train")
logger.info("Dataset loaded: %d preference pairs (chosen vs rejected)", len(ds))
if len(ds) > 0:
    sample_keys = list(ds[0].keys())
    logger.info("Dataset columns: %s", sample_keys)

# 3️⃣ DPO Trainer
logger.info("Configuring DPO trainer (beta=0.1, loss=sigmoid, epochs=3)...")
dpo_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size  = 4,
    gradient_accumulation_steps  = 4,
    learning_rate           = 5e-6,
    num_train_epochs        = 3.0,
    bf16                    = True,
    logging_steps           = 10,
    save_strategy           = "epoch",
    report_to               = None,
    beta                    = 0.1,
    loss_type               = "sigmoid",
    label_smoothing         = 0.0,
    max_prompt_length       = 4096,
    max_completion_length   = 4096,
    max_length              = 8192,
    padding_value           = tok.pad_token_id,
    label_pad_token_id      = tok.pad_token_id,
    truncation_mode         = "keep_end",
    generate_during_eval    = False,
    disable_dropout         = False,
    reference_free          = True,
    model_init_kwargs       = None,
    ref_model_init_kwargs   = None,
)

trainer = DPOTrainer(
    model,
    ref_model=None,
    args=dpo_args,
    train_dataset=ds,
)

logger.info("=== Starting DPO training ===")
trainer.train()
logger.info("Training complete. Saving model and tokenizer to %s...", OUTPUT_DIR)
trainer.save_model()
tok.save_pretrained(OUTPUT_DIR)
logger.info("Done! Model saved to %s", OUTPUT_DIR)

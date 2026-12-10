# Urdu ASR — Fine-tuning Speech Recognition Models for Urdu

Notebooks for training and fine-tuning automatic speech recognition (ASR) models on Urdu speech, using the Mozilla Common Voice Urdu dataset and Hugging Face `transformers`.

The repo covers three experiments:

| Notebook | Approach | Base model | Init |
|---|---|---|---|
| `train_whisper.ipynb` | Fine-tune Whisper (seq2seq) | `openai/whisper-small` (244M) | Pretrained |
| `train_qwen_asr.ipynb` | Full fine-tune of Qwen3-ASR | `Qwen/Qwen3-ASR-0.6B-hf` | Pretrained |
| `train_urdu_asr_from_scratch.ipynb` | Train a compact Qwen3-ASR-style model from scratch | Config from `Qwen/Qwen3-ASR-0.6B-hf`, shrunk | Random weights |

---

## Results

Word Error Rate (WER) on the Common Voice Urdu evaluation split. Lower is better.

| Model | Params | WER (before) | WER (after) |
|---|---|---|---|
| Whisper small | 244M | 46.34% | **34.69%** |
| Qwen3-ASR 0.6B (fine-tuned) | 0.6B | TBD | TBD |
| Qwen3-ASR-style (from scratch) | small | — | TBD |

> Results depend on the Common Voice version, the eval subset and text normalization. Urdu WER is very sensitive to normalization (Arabic vs. Persian character forms, punctuation, spacing), so always normalize references and predictions the same way before comparing.

---

## Repository structure

```
Urdu_ASR/
├── train_whisper.ipynb                  # Fine-tune Whisper small on Urdu
├── train_qwen_asr.ipynb                 # Full fine-tune of Qwen3-ASR-0.6B on Urdu
├── train_urdu_asr_from_scratch.ipynb    # Compact Qwen3-ASR-style model trained from random init
└── README.md
```

---

## Dataset

**Mozilla Common Voice — Urdu (`ur`)**, Scripted Speech 27.0 (`cv-corpus-27.0-2026-09-11`).

- Audio clips are `.mp3`; metadata comes as `train.tsv`, `dev.tsv`, `test.tsv` and `validated.tsv`.
- You must accept the Common Voice terms before downloading: <https://commonvoice.mozilla.org/en/datasets>
- The Colab notebooks expect the dataset archive (`.tar.gz`) in Google Drive and extract it at runtime.

The Qwen notebooks train on `train.tsv` and evaluate on a fixed random sample of **500 clips from `dev.tsv`** (seed 42) to keep evaluation fast.

---

## Approaches

### 1. Whisper fine-tuning (`train_whisper.ipynb`)

1. Load the TSV files and link each sentence to its audio clip.
2. Resample audio to 16 kHz mono.
3. Extract log-Mel features with `WhisperFeatureExtractor`.
4. Tokenize with `WhisperTokenizer` (`language="urdu"`, `task="transcribe"`).
5. Fine-tune with `Seq2SeqTrainer`.
6. Evaluate WER on the test split.

### 2. Qwen3-ASR fine-tuning (`train_qwen_asr.ipynb`)

- Model: `Qwen/Qwen3-ASR-0.6B-hf` via `Qwen3ASRForConditionalGeneration`, output dir `qwen-asr-0_6_B-ur`.
- Method: full fine-tuning with the Hugging Face `Trainer` (no LoRA/PEFT), gradient checkpointing on.
- Audio is loaded on the fly through the processor's chat template.

| Hyperparameter | Value |
|---|---|
| Batch size / grad accumulation | 8 / 2 (effective 16) |
| Learning rate | 1e-5, 200 warmup steps |
| Epochs | 5 |
| Precision | bf16 |
| Eval / save / log every | 500 / 500 / 25 steps |
| Best model by | lowest WER |

### 3. Training from scratch (`train_urdu_asr_from_scratch.ipynb`)

An encoder–decoder model that uses the Qwen3-ASR architecture, shrunk and **randomly initialized** to see how far a small model gets on Urdu data alone.

- Audio encoder: 6 layers, `d_model` 256
- Text decoder: 4 layers, hidden size 256
- Tokenizer: reused from the Qwen3-ASR processor
- Targets formatted as `language Urdu<asr_text>{sentence}`

| Hyperparameter | Value |
|---|---|
| Batch size | 8 |
| Learning rate | 1e-3, cosine schedule, 1000 warmup steps |
| Weight decay / max grad norm | 0.01 / 1.0 |
| Dropout (attention) | 0.2 |
| Epochs | 100 |
| Precision | fp32 |
| Eval / save every | 1000 steps |

> Note: during training, WER/CER here is computed from the argmax of teacher-forced logits, not from free-running generation. Use `model.generate()` on the test set to get final numbers.

### Urdu text normalization (Qwen notebooks)

Applied to both references and predictions before scoring:

- Unicode NFC normalization
- Arabic letter forms mapped to Persian/Urdu forms (`ي → ی`, `ك → ک`)
- Punctuation replaced with spaces, whitespace collapsed

---

## Setup

### Google Colab (recommended)

1. Open a notebook in Colab and select a **GPU runtime** (A100/L4 recommended for Qwen; T4 is enough for Whisper small).
2. Upload the Common Voice Urdu archive to Google Drive.
3. Update the dataset path in the notebook.
4. Run the cells in order.

### Local

```bash
git clone https://github.com/wrafique007/Urdu_ASR.git
cd Urdu_ASR

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install torch torchaudio transformers datasets accelerate evaluate \
            jiwer librosa soundfile pandas huggingface_hub jupyter

jupyter notebook
```

You also need **FFmpeg** to decode `.mp3` audio:

```bash
# Ubuntu/Debian
sudo apt install ffmpeg
# macOS
brew install ffmpeg
```

Qwen3-ASR needs a recent `transformers` release. If `Qwen3ASRForConditionalGeneration` isn't found, upgrade with `pip install -U transformers`.

---

## Inference

### Whisper

```python
from transformers import pipeline

asr = pipeline(
    "automatic-speech-recognition",
    model="path/to/your-whisper-urdu-checkpoint",
    device=0,  # -1 for CPU
)

result = asr(
    "sample.mp3",
    generate_kwargs={"language": "urdu", "task": "transcribe"},
)
print(result["text"])
```

### Qwen3-ASR

```python
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ckpt = "path/to/qwen-asr-0_6_B-ur"
processor = AutoProcessor.from_pretrained(ckpt)
model = Qwen3ASRForConditionalGeneration.from_pretrained(
    ckpt, torch_dtype=torch.bfloat16, device_map="auto"
)

# Build inputs with the processor's chat template, as in the training notebook,
# then decode:
# out = model.generate(**inputs, max_new_tokens=256)
# print(processor.batch_decode(out, skip_special_tokens=True)[0])
```

---

## Tips

- **Out of memory:** lower the batch size, raise gradient accumulation, enable gradient checkpointing, or use bf16/fp16.
- **Colab disconnects:** save checkpoints to Google Drive so you can resume.
- **Fair comparisons:** evaluate every model on the same split with the same normalization.

---

## Roadmap

- [x] Baseline vs. fine-tuned WER for Whisper small
- [ ] Report WER/CER for Qwen3-ASR fine-tuned and from-scratch models
- [ ] Generation-based evaluation on the full test split
- [ ] Publish models on the Hugging Face Hub
- [ ] Standalone inference script
- [ ] LoRA/PEFT on larger Whisper and Qwen checkpoints
- [ ] Gradio demo

---

## Acknowledgements

- [Mozilla Common Voice](https://commonvoice.mozilla.org/) for the Urdu speech data
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Qwen3-ASR](https://huggingface.co/Qwen) by the Qwen team
- [Hugging Face Transformers](https://github.com/huggingface/transformers)

## License

No license has been chosen yet. Until one is added, all rights are reserved by the author. The Common Voice data is released under CC0. The pretrained models keep their own licenses.

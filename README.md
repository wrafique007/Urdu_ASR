# Whisper Urdu 🎙️🇵🇰

Fine-tuning OpenAI's [Whisper](https://github.com/openai/whisper) speech recognition model on Urdu speech to improve the quality of Urdu transcription.

Whisper already supports Urdu out of the box, but as a low-resource language its zero-shot accuracy is limited: dialect variation, code-switching with English, and inconsistent spelling all push the Word Error Rate (WER) up. This repository contains a notebook that fine-tunes Whisper on the Mozilla Common Voice Urdu corpus to close that gap.

---

## 📂 Repository Structure

```
Whisper_Urdu/
├── train_whisper.ipynb   # End-to-end notebook: data setup, preprocessing, fine-tuning, evaluation
└── README.md
```

---

## 📊 Dataset

| Item | Details |
|------|---------|
| Corpus | [Mozilla Common Voice](https://mozilladatacollective.com/datasets/cmu5x1w3400cyo107st8cgsoq) |
| Version | `cv-corpus-27.0-2026-09-11` |
| Language | Urdu (`ur`) |
| Audio format | `.mp3` clips |
| Splits used | `train.tsv`, `dev.tsv`, `test.tsv` (plus `validated.tsv`) |

Expected layout after extraction:

```
common_voice/
└── cv-corpus-27.0-2026-09-11/
    └── ur/
        ├── clips/            # common_voice_ur_*.mp3
        ├── train.tsv
        ├── dev.tsv
        ├── test.tsv
        └── validated.tsv
```

> **Note:** Common Voice requires you to accept its terms before downloading. Download the Urdu archive from the Common Voice website and place it in your Google Drive (or local disk) before running the notebook.

---

## 🚀 Getting Started

### Option 1 — Google Colab (recommended)

The notebook is designed for Google Colab with a GPU runtime.

1. Open `train_whisper.ipynb` in Colab.
2. Go to **Runtime → Change runtime type** and select a **GPU** (T4 or better).
3. Upload the Common Voice Urdu archive to your Google Drive.
4. Run the cells in order. The notebook will:
   - Mount Google Drive (`/content/drive`)
   - Create a `common_voice/` working folder and extract the dataset
   - Preprocess audio and transcripts
   - Fine-tune Whisper
   - Evaluate on the test split

### Option 2 — Local machine

```bash
git clone https://github.com/wrafique007/Whisper_Urdu.git
cd Whisper_Urdu

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install torch torchaudio
pip install transformers datasets accelerate evaluate jiwer librosa soundfile
pip install jupyter

jupyter notebook train_whisper.ipynb
```

You will also need **FFmpeg** installed to decode `.mp3` audio:

```bash
# Ubuntu / Debian
sudo apt install ffmpeg
# macOS
brew install ffmpeg
```

When running locally, skip the Google Drive mount cell and point the dataset path at your local copy.

---

## 🧠 Training Pipeline

1. **Load data** — read the Common Voice TSV files and link each `sentence` to its audio clip.
2. **Resample audio** — convert clips to **16 kHz** mono, the sampling rate Whisper expects.
3. **Feature extraction** — compute log-Mel spectrograms with `WhisperFeatureExtractor`.
4. **Tokenization** — encode transcripts with `WhisperTokenizer` set to `language="urdu"` and `task="transcribe"`.
5. **Fine-tuning** — train with Hugging Face `Seq2SeqTrainer`.
6. **Evaluation** — measure **Word Error Rate (WER)** on the test split.

---

## 📈 Results

| Model | WER (before fine-tuning) | WER (after fine-tuning) |
|-------|:------------------------:|:-----------------------:|
| Whisper (small 244M) | 46.34% | 34.69% |

_Fill in with the numbers from your training run._

---

## 🔍 Inference

Once trained, transcribe an Urdu audio file with your fine-tuned checkpoint:

```python
from transformers import pipeline

asr = pipeline(
    "automatic-speech-recognition",
    model="path/to/your/fine-tuned-whisper-urdu",
)

result = asr(
    "sample_urdu.mp3",
    generate_kwargs={"language": "urdu", "task": "transcribe"},
)
print(result["text"])
```

---

## 💡 Tips

- **Out of GPU memory?** Lower `per_device_train_batch_size` and raise `gradient_accumulation_steps`, enable `fp16=True`, or switch to a smaller Whisper size (`tiny` / `base` / `small`).
- **Colab disconnects:** save checkpoints to Google Drive so training can resume.
- **Text normalization:** Urdu has several spelling variants for the same word; normalizing text before computing WER gives fairer scores.

---

## 🗺️ Roadmap

- [ ] Report baseline vs. fine-tuned WER
- [ ] Publish the fine-tuned model on the Hugging Face Hub
- [ ] Add a standalone inference script
- [ ] Try parameter-efficient fine-tuning (LoRA / PEFT) on larger Whisper checkpoints
- [ ] Add a Gradio demo

---

## 🤝 Contributing

Contributions are welcome. Open an issue to discuss an idea, or fork the repo and submit a pull request.

---

## 🙏 Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Mozilla Common Voice](https://commonvoice.mozilla.org/) and its Urdu contributors

---

## 📜 License

_Add a license (for example MIT or Apache-2.0)._ Note that the Common Voice dataset is released under **CC0**, and Whisper model weights are released under the **MIT** license.

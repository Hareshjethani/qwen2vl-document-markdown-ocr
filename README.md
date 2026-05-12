# Project Overview
This project fine-tunes **Qwen2-VL-2B-Instruct** using **LoRA** and **4-bit quantization** for converting document images into structured Markdown format.

The notebook combines:
- Nougat dataset samples
- LaTeX OCR dataset samples
- QLoRA fine-tuning
- Vision-language processing
- Markdown generation
- Zero-shot and fine-tuned evaluation

---

# Features

- Qwen2-VL-2B-Instruct fine-tuning
- LoRA parameter-efficient training
- 4-bit quantization for low VRAM GPUs
- OCR to Markdown conversion
- Multi-dataset training
- Visualization of dataset samples
- Training and validation split
- Zero-shot baseline testing
- Structured ChatML formatting

---

# Technologies Used

- Python
- PyTorch
- Transformers
- TRL
- PEFT
- BitsAndBytes
- HuggingFace Datasets
- Qwen2-VL
- Matplotlib

---

# Dataset Sources

## Nougat Dataset
Used for document-to-markdown OCR samples.

## LaTeX OCR Dataset
Loaded directly from HuggingFace:

```python
load_dataset("unsloth/LaTeX_OCR", split="train")
Model Information
```
Base Model:
```python
Qwen/Qwen2-VL-2B-Instruct
```
Fine-Tuning Method:

LoRA
```python
QLoRA (4-bit)
Installation
```
Install dependencies:
```python
pip install -q --upgrade pip

pip install -q transformers==4.47.0 \
    trl==0.13.0 \
    peft==0.14.0 \
    bitsandbytes==0.45.3 \
    accelerate==1.4.0 \
    datasets==3.3.2 \
    qwen-vl-utils==0.0.11 \
    rouge-score \
    jiwer \
    gradio \
    Pillow \
    matplotlib \
    sentencepiece
    ```
Training Pipeline
1. Load Datasets
Nougat dataset
LaTeX OCR dataset
2. Preprocessing
Convert images into ChatML format
Pair image with markdown labels
3. Model Loading
Load Qwen2-VL in 4-bit mode
4. Apply LoRA

Train only lightweight adapter layers.

5. Fine-Tuning

Train on document OCR samples.

6. Evaluation

Compare:

Zero-shot predictions
Fine-tuned predictions
Example Prompt
```python
Convert this document image to structured Markdown.
Output only the Markdown content, nothing else.
```
Project Structure
```python
├── AI_Assign05_22P-9077 & 22F-3876.ipynb
├── README.md
├── outputs/
├── images/
└── models/
```
Hardware Used
NVIDIA Tesla T4 GPU
CUDA Support
4-bit Quantization for memory efficiency
Results

The fine-tuned model improves:

Markdown formatting
OCR accuracy
Mathematical expression extraction
Structured document understanding
Future Improvements
Train on larger OCR datasets
Add table recognition
Improve handwritten OCR
Deploy with Gradio UI
Export predictions as Markdown files

Authors
Haresh kumae and zahid iqbal

License

This project is for academic and educational purposes.

# QLoRA Fine-Tuned Trading Code Generator

```
This project demonstrates fine-tuning the Hugging Face model Qwen CodeQwen1.5-7B using QLoRA to automatically generate Python trading functions. It builds a custom dataset of `trade()` method examples, formats them for supervised fine-tuning, and trains the model to produce structured stock-trading logic. The workflow includes dataset preparation, token filtering, and Hugging Face Hub integration for version control and sharing.

Technologies used include Python, PyTorch, Transformers, PEFT (LoRA), TRL (SFTTrainer), BitsAndBytes for 4-bit quantization, Weights & Biases for experiment tracking, and the Hugging Face Hub for dataset and model hosting. The training pipeline leverages QLoRA hyperparameters, gradient optimization strategies, and automated logging to efficiently fine-tune large language models on limited hardware such as Google Colab T4 GPUs.

```

# Git

```
echo "# 8-ai-qlora-fine-tuned-trading-code-generator" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/sf-co/8-ai-qlora-fine-tuned-trading-code-generator.git
git push -u origin main

```

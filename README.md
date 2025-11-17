---
title: Mini Chatbot
emoji: 🔥
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
code: https://huggingface.co/spaces/lawrence010/mini-chatbot
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference


# 🤖 NLP Mini Chatbot (CAP6640 Assignment)

This repository contains the implementation of a **Mini Chatbot** built with [DialoGPT](https://huggingface.co/microsoft/DialoGPT-medium) and [Gradio](https://www.gradio.app/).  
It was developed as part of the **CAP6640 – Natural Language Processing** course assignment.

## 📌 Overview
- Uses Hugging Face’s DialoGPT-medium model for conversational responses.
- Built with Gradio for an interactive web interface.
- Demonstrates continuous conversation handling with token history management.
- Includes instructions for embedding the chatbot on a webpage via iframe.

## 🚀 How to Run
```bash
pip install -r requirements.txt
python app.py

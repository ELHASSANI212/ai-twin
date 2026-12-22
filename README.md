# Abdellah El Hassani - AI twin chatbot

Digital twin chatbot for https://elhassani212.github.io. It answers visitors'
questions about Abdellah's career from `twin/resume.txt` and `twin/profile.pdf`,
using a free model served by OpenRouter, with a Gradio chat interface.

## Run locally

    pip install -r requirements.txt
    copy .env.example .env      # then put your OpenRouter key in .env
    python app.py               # opens http://127.0.0.1:7860

## Deploy

Hosted on Render's free plan (`render.yaml`). Set the `OPENROUTER_API_KEY`
environment variable in the Render dashboard. The free plan sleeps after
15 minutes without visits, so the first reply after a pause can take about
a minute.

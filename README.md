# Multi-Agent Research Studio

A simple and user-friendly Streamlit app that turns a topic into a research report using a multi-agent workflow.

## Features

- Enter a research topic from the sidebar
- Run a pipeline with:
  - web search
  - URL scraping
  - report writing
  - critique feedback
- View results in separate sections for summary, report, and feedback

## Project Structure

- app.py - Streamlit web interface
- agents.py - agent and chain definitions
- pipeline.py - main research workflow
- tools.py - search and scraping tools
- requirements.txt - Python dependencies

## Requirements

Make sure you have Python 3.10+ installed.

## Installation

1. Clone the project
2. Create and activate a virtual environment
3. Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

This project expects API keys to be available in your environment.

Set these variables before running:

```bash
export TAVILY_API_KEY="your_tavily_key"
export GROQ_API_KEY="your_groq_key"
```

On Windows PowerShell:

```powershell
$env:TAVILY_API_KEY="your_tavily_key"
$env:GROQ_API_KEY="your_groq_key"
```

## Run Locally

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Deployment

This app can be deployed on platforms like:

- Streamlit Cloud
- Render
- Railway

For deployment, make sure to add the same environment variables in the hosting platform.

## Notes

- The app is designed to be simple and understandable for users.
- It is intended for development and experimentation with multi-agent research workflows.

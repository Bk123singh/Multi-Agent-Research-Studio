# Multi-Agent Research Studio

A FastAPI + HTML/JS web application that turns a topic into a structured research report using a multi-agent workflow, ready for deployment on Vercel.

## Features

- Enter a research topic from the sidebar
- Live step-by-step progress across four stages:
  - **Search Agent**: web search via Tavily
  - **Reader Agent**: URL selection and scraping
  - **Writer Chain**: structured report drafting
  - **Critic Chain**: quality evaluation and scoring
- View results in separate tabs for **Summary**, **Report**, and **Feedback**

## Project Structure

- `app.py` - FastAPI entrypoint (`app = FastAPI()`) serving the API and static UI
- `static/index.html` - Single-page HTML/CSS/JS frontend
- `agents.py` - Gemini LLM, agents, and writer/critic chains
- `pipeline.py` - synchronous and streaming multi-agent workflow
- `tools.py` - Tavily search and URL scraping tools
- `vercel.json` - Vercel function configuration (`maxDuration`)
- `requirements.txt` - Python dependencies
- `streamlit_app.py` - Legacy Streamlit UI backup (optional local use)

## Requirements

Make sure you have Python 3.10+ installed.

## Installation

1. Clone the project
2. Create and activate a virtual environment
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
TAVILY_API_KEY=your_tavily_key
GEMINI_API_KEY=your_gemini_key
```

Do not commit `.env`. It is already excluded by `.gitignore`.

## Run Locally

```bash
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000` in your browser.

## Deploy on Vercel

1. Push your updated repository to GitHub.
2. Import the repository in the Vercel dashboard (or run `vercel --prod`).
3. In **Project Settings → Environment Variables**, add:
   - `GEMINI_API_KEY`
   - `TAVILY_API_KEY`
4. Deploy. Vercel automatically detects `app.py` (`app = FastAPI()`) and installs `requirements.txt`.

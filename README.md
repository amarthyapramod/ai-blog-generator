# 🧠 Blog Generator Agent (LangChain + Gemini)

### 🚀 Overview
This project demonstrates a **retrieval-augmented generation (RAG) agent** that creates full-length, research-based blogs using multiple data sources — including **Wikipedia**, **DuckDuckGo**, and **SerpAPI**.  

It’s built with **LangChain**, powered by **Google Gemini Flash**, and implements a **controlled multi-step reasoning agent** to collect, summarize, and synthesize information into structured blog posts.

---

### 🧩 Features
- 🔍 **Multi-source retrieval:**  
  Automatically queries Wikipedia, DuckDuckGo, and SerpAPI to gather relevant facts and current information.

- ✂️ **Recursive summarization system:**  
  Handles long responses (>1500 words) by progressively summarizing text to stay within token limits.

- 🧱 **Structured output:**  
  Ensures every blog includes clear sections:
  ```
  # Heading  
  ## Introduction  
  ## Main Content  
  ## Summary
  ```

- 🔄 **Fail-safe generation:**  
  Even if the agent stops early or hits iteration/time limits, it will automatically summarize partial context and still generate a complete blog.

- ⚙️ **Built-in limits & safeguards:**  
  - `max_iterations = 15`  
  - `max_execution_time = 300s`  
  - `SERPAPI_LIMIT = 5`  
  These prevent runaway loops and API overuse.  
  The prompt is adjusted to produce valid output **even without these limits**.

---

### 🧠 Architecture
- **LLM:** `gemini-flash-latest` (via `ChatGoogleGenerativeAI`)  
- **Framework:** LangChain (ReAct Agent pattern)  
- **Tools:**
  - WikipediaQueryRun
  - DuckDuckGoSearchRun
  - SerpAPIWrapper (backup for failed searches)

---

### 🧰 Installation

```bash
pip install -r requirements.txt
```

> ⚠️ Note: You’ll also need a **Google API key** for Gemini and optionally a **SerpAPI key** if you want web backup search.

---

### 🔑 Environment Setup

Before running the script:

```bash
export GOOGLE_API_KEY="your_api_key_here"
# Optional
export SERPAPI_API_KEY="your_serpapi_key_here"
```

---

### ▶️ Usage

Run the script directly:

```bash
python blog_generator.py
```

You’ll be prompted to enter a topic (e.g. *"AI in Healthcare"*).  
The agent will then:
1. Collect data from web sources  
2. Summarize and synthesize it  
3. Generate a structured, readable blog  
4. Save it as a Markdown file (`<topic>_blog.md`)

---

### 📦 Example Output

```
# The Future of AI in Healthcare

## Introduction
Artificial Intelligence is rapidly reshaping healthcare systems across the globe...

## Main Content
### 1. AI Diagnostics
Modern diagnostic models can detect diseases like cancer and diabetes...
...

## Summary
AI promises to make healthcare more accessible, accurate, and efficient.
```

---

### 🧠 Key Highlights
- Shows understanding of:
  - LangChain Agents and Tools
  - Error handling and summarization logic
  - Practical prompt design for structured outputs
- Generates consistent results even when APIs timeout or exceed limits

---

### 🧑‍💻 Author
**Amarthya Pramod K** 
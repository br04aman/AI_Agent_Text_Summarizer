import os
import asyncio
import threading
import traceback
from datetime import datetime
from dotenv import load_dotenv
from autogen import AssistantAgent
import requests
from bs4 import BeautifulSoup
import re

# Load environment variables
load_dotenv()

# ---------- Global state ----------
summary_history = []
stats = {
    "total_summaries": 0,
    "characters_processed": 0,
    "last_summary": None
}

# ---------- LLM config ----------
def get_llm_config():
    if os.getenv("GEMINI_API_KEY"):
        return {
            "config_list": [{
                "model": "gemini-2.0-flash",
                "api_key": os.getenv("GEMINI_API_KEY"),
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
                "api_type": "google"
            }],
            "temperature": 0.7
        }
    else:
        return None

# ---------- Coroutine runner ----------
def _run_coro_in_new_loop(coro, timeout=None):
    def _loop_runner(loop):
        asyncio.set_event_loop(loop)
        loop.run_forever()

    new_loop = asyncio.new_event_loop()
    t = threading.Thread(target=_loop_runner, args=(new_loop,), daemon=True)
    t.start()

    future = asyncio.run_coroutine_threadsafe(coro, new_loop)
    try:
        res = future.result(timeout=timeout)
    finally:
        try:
            new_loop.call_soon_threadsafe(new_loop.stop)
            t.join(timeout=2)
        except Exception:
            pass
    return res

# ---------- Enforce 3 sentences ----------
def enforce_three_sentences(text: str) -> str:
    # Split sentences by punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) > 3:
        return " ".join(sentences[:3])
    elif len(sentences) < 3:
        # Pad with truncated repetition to make 3
        while len(sentences) < 3:
            sentences.append(sentences[-1])
        return " ".join(sentences[:3])
    else:
        return " ".join(sentences)

# ---------- Summarizer ----------
def run_summary_sync(assistant, text, timeout: float = 60.0):
    """Ask assistant to summarize text into exactly 3 sentences."""
    try:
        prompt = f"Summarize the following text into exactly 3 sentences. No bullet points, no lists, just 3 plain sentences:\n\n{text}"
        coro = assistant.a_generate_reply([{"role": "user", "content": prompt}])

        try:
            result = asyncio.run(coro)
        except RuntimeError:
            result = _run_coro_in_new_loop(coro, timeout=timeout)

        if isinstance(result, dict) and "content" in result:
            summary = result["content"]
        elif hasattr(result, "content"):
            summary = result.content
        else:
            summary = str(result)

        return enforce_three_sentences(summary)
    except Exception as e:
        tb = traceback.format_exc()
        return f"❌ Error: {str(e)[:200]}\nTraceback:\n{tb}"

# ---------- Helper: fetch article from URL ----------
def fetch_article_text(url: str) -> str:
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        paragraphs = [p.get_text() for p in soup.find_all("p")]
        article_text = "\n".join(paragraphs)

        return article_text.strip()
    except Exception as e:
        return f"❌ Error fetching article: {e}"

# ---------- Main ----------
def main():
    print("📰 AI Text Summarizer")
    print("Summarize any article/blog into EXACTLY 3 sentences!\n")

    llm_config = get_llm_config()
    if not llm_config:
        print("⚠️ No GEMINI_API_KEY found. Please set it in your environment.")
        return

    assistant = AssistantAgent(
        name="summary_assistant",
        llm_config=llm_config,
        system_message="You are a strict summarizer. Always summarize into exactly 3 sentences.",
        code_execution_config={"use_docker": False}
    )

    choice = input("Do you want to enter (1) Text or (2) URL? [1/2]: ").strip()

    if choice == "2":
        url = input("Enter article/blog URL: ").strip()
        text_to_summarize = fetch_article_text(url)
        if text_to_summarize.startswith("❌ Error"):
            print(text_to_summarize)
            return
    else:
        text_to_summarize = input("\nPaste the article or blog text:\n\n").strip()

    print("\nSummarizing...")

    summary = run_summary_sync(assistant, text_to_summarize)

    print("\n--- SUMMARY ---")
    print(summary)

    summary_history.append({
        "original": text_to_summarize[:200] + ("..." if len(text_to_summarize) > 200 else ""),
        "summary": summary,
        "timestamp": datetime.now().isoformat()
    })
    stats["total_summaries"] += 1
    stats["characters_processed"] += len(text_to_summarize)
    stats["last_summary"] = datetime.now().isoformat()

    print("\n---")
    print(f"📊 Stats: {stats['total_summaries']} summaries | {stats['characters_processed']} characters processed")
    print("🤖 Powered by Radicals | 📰 Summarizer CLI")
    print("© 2023 AI Text Summarizer")

if __name__ == "__main__":
    main()

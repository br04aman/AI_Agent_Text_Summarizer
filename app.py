import os
from flask import Flask, render_template, request, jsonify
from tex_summ import run_summary_sync, get_llm_config, AssistantAgent
from datetime import datetime

app = Flask(__name__)

# Initialize the AI assistant
llm_config = get_llm_config()
assistant = None
if llm_config:
    assistant = AssistantAgent(
        name="summary_assistant",
        llm_config=llm_config,
        system_message="You are a strict summarizer. Always summarize into exactly 3 sentences.",
        code_execution_config={"use_docker": False}
    )

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    if not assistant:
        return jsonify({"error": "No GEMINI_API_KEY found"}), 400
        
    data = request.json
    text = data.get('text', '')
    url = data.get('url', '')
    
    if not text and not url:
        return jsonify({"error": "No text or URL provided"}), 400
        
    try:
        if url:
            from tex_summ import fetch_article_text
            text = fetch_article_text(url)
            if text.startswith('❌'):
                return jsonify({"error": text}), 400
                
        summary = run_summary_sync(assistant, text)
        return jsonify({
            "summary": summary,
            "original": text[:200] + ("..." if len(text) > 200 else ""),
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
import ollama

app = FastAPI(title="Aircraft AI Knowledge Server")

# Enable browser communication privileges across local network ports
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Open the persistent local book database layout folder
chroma_client = chromadb.PersistentClient(path="./aircraft_vector_db")
collection = chroma_client.get_collection(name="combat_aircraft")

class ChatRequest(BaseModel):
    prompt: str

# 1. The Core AI Conversational Chat Pipeline
@app.post("/ask-aircraft")
async def ask_aircraft(request: ChatRequest):
    try:
        print(f"\n🔍 1. Received user question: '{request.prompt}'")
        
        # Pull the absolute best single matching block from the book matrix
        db_results = collection.query(query_texts=[request.prompt], n_results=1)
        
        # Unpack the nested list safe and clean
        book_context = "No relevant technical data found in manual."
        if db_results and 'documents' in db_results and db_results['documents']:
            outer_list = db_results['documents']
            if outer_list and len(outer_list) > 0:
                inner_list = outer_list[0]
                if inner_list and len(inner_list) > 0:
                    book_context = str(inner_list[0])
        
        print(f"📖 2. Extracted book snippet: {book_context[:80]}...")

        # Structured messages designed for conversational chat models
        messages_payload = [
            {
                "role": "system",
                "content": (
                    "You are a precise combat aircraft engineer assistant. "
                    "Answer the user's question using ONLY the context text block provided. "
                    "If the context text does not contain the answer, say 'Information not found in the book data.' "
                    "CRITICAL: Do not mention any aircraft models or specifications not listed in the text below."
                )
            },
            {
                "role": "user",
                "content": f"CONTEXT BOOK TEXT:\n{book_context}\n\nUSER QUESTION: {request.prompt}"
            }
        ]

        # Define a background token stream generator loop
        def stream_generator():
            print("⚡ 3. Starting Ollama stream generation...")
            response_stream = ollama.chat(
                model='llama3.2',
                messages=messages_payload,
                stream=True,
                options={"temperature": 0.1}
            )
            for chunk in response_stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    token = chunk['message']['content']
                    yield token

        return StreamingResponse(stream_generator(), media_type="text/plain")

    except Exception as e:
        print(f"❌ Server internal error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# 2. Host and serve the HTML Interface directly over the local network port
@app.get("/", response_class=HTMLResponse)
async def get_interface():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Combat Aircraft AI Brain</title>
        <style>
            body { font-family: 'Segoe UI', Arial, sans-serif; background: #eef2f3; max-width: 700px; margin: 30px auto; padding: 10px; }
            .chat-container { background: white; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); padding: 20px; }
            h2 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; margin-top: 0; }
            #chatbox { height: 400px; border: 1px solid #dcdde1; border-radius: 8px; padding: 15px; overflow-y: auto; background: #f8f9fa; margin-bottom: 15px; }
            .input-area { display: flex; gap: 10px; }
            #user-input { flex-grow: 1; padding: 12px; border: 1px solid #ccc; border-radius: 6px; font-size: 15px; }
            button { background: #3498db; color: white; border: none; padding: 12px 20px; border-radius: 6px; font-weight: bold; cursor: pointer; }
            .user-msg { color: #2980b9; margin-bottom: 12px; padding: 8px; background: #e3f2fd; border-radius: 6px; }
            .ai-msg { color: #2c3e50; margin-bottom: 15px; padding: 8px; background: #f1f2f6; border-radius: 6px; line-height: 1.5; }
        </style>
    </head>
    <body>
    <div class="chat-container">
        <h2>Combat Aircraft Knowledge Base</h2>
        <div id="chatbox"></div>
        <div class="input-area">
            <input type="text" id="user-input" placeholder="Ask about aircraft specifications..." onkeydown="if(event.key==='Enter') sendMessage()">
            <button onclick="sendMessage()">Ask AI</button>
        </div>
    </div>

    <script>
        async function sendMessage() {
            const inputField = document.getElementById('user-input');
            const chatbox = document.getElementById('chatbox');
            const query = inputField.value.trim();
            if (!query) return;

            chatbox.innerHTML += `<div class="user-msg"><b>You:</b> ${query}</div>`;
            inputField.value = '';
            chatbox.scrollTop = chatbox.scrollHeight;

            const loadingId = "load-" + Date.now();
            chatbox.innerHTML += `<div class="ai-msg" id="${loadingId}"><b>AI Assistant:</b><br><i>Searching database...</i></div>`;
            const aiMessageDiv = document.getElementById(loadingId);
            chatbox.scrollTop = chatbox.scrollHeight;

            try {
                const response = await fetch('/ask-aircraft', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: query })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                aiMessageDiv.innerHTML = "<b>AI Assistant:</b><br>";

                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    aiMessageDiv.innerHTML += decoder.decode(value, { stream: true });
                    chatbox.scrollTop = chatbox.scrollHeight;
                }
            } catch (error) {
                console.error(error);
                aiMessageDiv.innerHTML = `<span style="color:red;"><b>Error:</b> Data pipeline broken.</span>`;
            }
        }
    </script>
    </body>
    </html>
    """
    return html_content

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)

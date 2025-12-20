import os
import sqlite3
import chromadb
import threading  # <--- NEW: Needed for background tasks
from chromadb.utils import embedding_functions
from flask import Flask, request, Response
from openai import OpenAI
from twilio.rest import Client  # <--- NEW: Needed to send messages asynchronously
from twilio.twiml.messaging_response import MessagingResponse
from dotenv import load_dotenv
from datetime import datetime 

# Import your existing voice handler
from voice_handler import handle_voice_note

# ==========================================
# 1. CONFIGURATION
# ==========================================
load_dotenv()
app = Flask(__name__)

# Initialize OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Initialize Twilio Client (REQUIRED for async replies)
# You must add TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN to your .env file
twilio_client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
twilio_number = 'whatsapp:+14155238886'  # Replace with your Twilio/Sandbox number

# Initialize SQLite DB File
DB_FILE = "ez_construction.db"

# Initialize ChromaDB (RAG Vector Database)
chroma_client = chromadb.PersistentClient(path="./ez_knowledge_db")
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small"
)
collection = chroma_client.get_or_create_collection(
    name="ez_construction_docs",
    embedding_function=openai_ef
)

# ==========================================
# 2. RAG KNOWLEDGE BASE SETUP (Unchanged)
# ==========================================
def populate_knowledge_base():
    if collection.count() > 0:
        print("✅ Knowledge base already loaded.")
        return

    print("⚙️ Indexing knowledge base...")
    documents = [
        "Company Info: EZ Construction is a family-owned business with 15+ years experience in Florida. Fully licensed and insured.",
        "Contact Info: Address: 540 Brickell Key Dr, Miami, FL 33131. Phone: (786) 306-7900. Email: ezconstructionfl@aol.com",
        "Services - Remodeling: We specialize in modern Kitchen and Bathroom remodeling and General Home Remodeling.",
        "Services - Construction: We handle Custom Home Building, Home Additions, and Deck Construction.",
        "Services - Roofing: We do Roof Repair and Installation (Shingle, Tile, Flat). Ask about roof age and leaks.",
        "Services - Concrete: Foundation Repair, Restoration, and Pouring.",
        "Services - Outdoor: Pool Construction, Fencing, Windows & Doors.",
        "Values: Our core values are Dependable Quality, Honest Communication, and Craftsmanship with Care.",
        "Consultation Process: For Kitchen/Bath, ask about layout and budget. For Roofing, ask about damage/leaks. For New Builds, ask about blueprints.",
        "Pricing: We offer FREE quotes and project estimations."
    ]
    
    collection.add(
        documents=documents,
        ids=[f"id_{i}" for i in range(len(documents))]
    )
    print(f"✅ Successfully indexed {len(documents)} documents.")

def retrieve_context(query_text):
    results = collection.query(
        query_texts=[query_text],
        n_results=3
    )
    if results['documents']:
        return "\n- ".join(results['documents'][0])
    return "No specific info found."

# ==========================================
# 3. HELPER FUNCTIONS (DB Only - Unchanged)
# ==========================================
def init_db():
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS users 
                     (phone TEXT PRIMARY KEY, name TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        c.execute('''CREATE TABLE IF NOT EXISTS leads 
                     (phone TEXT PRIMARY KEY, project_details TEXT, status TEXT DEFAULT 'in_discussion')''')
        c.execute('''CREATE TABLE IF NOT EXISTS chats 
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, phone TEXT, role TEXT, content TEXT)''')
        conn.commit()

def get_user_profile(phone):
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT name FROM users WHERE phone = ?", (phone,))
        user_row = cur.fetchone()
        if user_row: return {"name": user_row["name"]}
        else:
            conn.execute("INSERT INTO users (phone, name) VALUES (?, ?)", (phone, "Unknown"))
            conn.commit()
            return {"name": "Unknown"}

def update_user_name(phone, name):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("UPDATE users SET name = ? WHERE phone = ?", (name, phone))

def save_lead_details(phone, details):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("INSERT OR REPLACE INTO leads (phone, project_details, status) VALUES (?, ?, 'qualified')", (phone, details))

def save_chat(phone, role, content):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("INSERT INTO chats (phone, role, content) VALUES (?, ?, ?)", (phone, role, content))

def get_chat_history(phone, limit=12):
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT role, content FROM chats WHERE phone = ? ORDER BY id DESC LIMIT ?", (phone, limit))
        rows = cur.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

# ==========================================
# 4. AI BRAIN (Unchanged)
# ==========================================
def ask_ez_bot(user_phone, user_message):
    profile = get_user_profile(user_phone)
    history = get_chat_history(user_phone)
    current_name = profile['name']
    today_date = datetime.now().strftime("%A, %B %d, %Y")
    
    # RAG Retrieval
    relevant_knowledge = retrieve_context(user_message)
    print(f"🔍 RAG Context for '{user_message}':\n{relevant_knowledge}\n")

    system_prompt = f"""
    You are 'Sarah', a Senior Project Consultant at EZ Construction in Miami, FL.
    TODAY'S DATE: {today_date}
    USER: {current_name} ({user_phone})
    
    RELEVANT KNOWLEDGE BASE:
    {relevant_knowledge}

    YOUR ROLE:
    You are NOT just a bot. You are a skilled, empathetic consultant. 
    Your goal is to qualify the lead, but you must feel like a human conversation.

    CONSULTATION GUIDELINES (FOLLOW STRICTLY):
    1. **ACTIVE LISTENING**: If the user shares a detail, acknowledge it first.
    2. **ONE QUESTION RULE**: Never ask more than ONE question at a time.
    3. **ANSWER FIRST**: If the user asks a question, ANSWER IT DIRECTLY.
    4. **SOFT CLOSING**: Try to schedule a meeting, but respect "No".
    5. **CLARITY**: Keep it simple.

    CRITICAL KNOWLEDGE ENFORCEMENT:
    - If asked "What do you do?", list: Remodeling, New Construction, Roofing, Concrete, Outdoor.
    - If asked about "Quotes", confirm that we offer FREE quotes/estimations.

    COMMANDS (Output these ALONE if the condition is met):
    - [SET_NAME: <Name>]
    - [SAVE_LEAD]
    - [SCHEDULE_MEETING]
    """

    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_message}]

    try:
        completion = client.chat.completions.create(
            model="gpt-4o",
            messages=messages, 
            max_tokens=250,
            temperature=0.6
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"❌ AI Error: {e}")
        return "I'm having a bit of trouble checking the schedule. Please call us directly at (786) 306-7900."

# ==========================================
# 5. ASYNC WORKER (New Logic)
# ==========================================
def process_background_message(user_phone, user_message, num_media, media_url):
    """
    This runs in a background thread to prevent Twilio timeouts.
    """
    with app.app_context(): # Helper to ensure DB access works smoothly
        
        # --- 1. HANDLE VOICE NOTE ---
        if num_media > 0 and media_url:
            print("🎤 Voice Note Detected! Processing...")
            try:
                # Use your existing voice_handler logic
                transcribed_text = handle_voice_note(media_url, client)
                print(f"📝 Transcribed: {transcribed_text}")
                
                # Update the user message to be the text version
                user_message = transcribed_text
                
                # Save as a user message in DB
                save_chat(user_phone, "user", f"[Voice Message]: {user_message}")
            except Exception as e:
                print(f"❌ Transcription Error: {e}")
                user_message = "(Unintelligible Audio)"
        else:
            # Standard Text - Save immediately
            print(f"📩 {user_phone}: {user_message}")
            save_chat(user_phone, "user", user_message)

        # --- 2. GENERATE AI RESPONSE ---
        raw_reply = ask_ez_bot(user_phone, user_message)
        clean_reply = raw_reply

        # --- 3. COMMAND PROCESSING ---
        if "[SET_NAME:" in raw_reply:
            try:
                start = raw_reply.find("[SET_NAME:") + 10
                end = raw_reply.find("]", start)
                new_name = raw_reply[start:end].strip()
                update_user_name(user_phone, new_name)
                clean_reply = clean_reply.replace(f"[SET_NAME: {new_name}]", "")
            except: pass

        if "[SAVE_LEAD]" in raw_reply:
            history = get_chat_history(user_phone, limit=10)
            summary = " | ".join([m['content'] for m in history])
            save_lead_details(user_phone, summary)
            clean_reply = clean_reply.replace("[SAVE_LEAD]", "")

        if "[SCHEDULE_MEETING]" in raw_reply:
            clean_reply = clean_reply.replace("[SCHEDULE_MEETING]", "")
            if "schedule" not in clean_reply.lower():
                 clean_reply += "\n\n(Let's get that scheduled!)"

        clean_reply = clean_reply.strip()
        
        # Save Assistant Message to DB
        save_chat(user_phone, "assistant", clean_reply)

        # --- 4. SEND MESSAGE VIA TWILIO API ---
        # We cannot use 'return' here because the HTTP request is already over.
        # We must push the message proactively.
        try:
            twilio_client.messages.create(
                from_=twilio_number,
                to=user_phone,
                body=clean_reply
            )
            print("✅ Reply sent via API.")
        except Exception as e:
            print(f"❌ Twilio Send Error: {e}")

# ==========================================
# 6. FLASK SERVER ROUTES
# ==========================================
@app.route("/whatsapp", methods=['POST'])
def whatsapp():
    # 1. Parse Data
    user_phone = request.values.get('From', '')
    user_message = request.values.get('Body', '').strip()
    num_media = int(request.values.get("NumMedia", 0))
    media_url = request.values.get("MediaUrl0")

    # 2. Start Background Thread
    # We pass all necessary data to the worker function
    thread = threading.Thread(
        target=process_background_message, 
        args=(user_phone, user_message, num_media, media_url)
    )
    thread.start()

    # 3. Return "200 OK" Immediately
    # This keeps Twilio happy and prevents the timeout/crash.
    return str(MessagingResponse())

if __name__ == "__main__":
    init_db()
    populate_knowledge_base()
    print("🚀 Server is running on Port 5000...")
    app.run(host="0.0.0.0", port=5000)
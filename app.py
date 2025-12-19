import os
import sqlite3
import chromadb
from chromadb.utils import embedding_functions
from flask import Flask, request, Response
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime  # Added to track today's date

# ==========================================
# 1. CONFIGURATION
# ==========================================
load_dotenv()
app = Flask(__name__)

# Initialize OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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
# 2. RAG KNOWLEDGE BASE SETUP
# ==========================================
def populate_knowledge_base():
    """
    Loads company data into the vector database if it's empty.
    """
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
    """
    Searches the database for the 3 most relevant facts.
    """
    results = collection.query(
        query_texts=[query_text],
        n_results=3
    )
    if results['documents']:
        return "\n- ".join(results['documents'][0])
    return "No specific info found."

# ==========================================
# 3. SQLITE DATABASE HELPERS (User Memory)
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
        
        if user_row:
            return {"name": user_row["name"]}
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

def get_chat_history(phone, limit=12): # Increased limit to remember more context
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT role, content FROM chats WHERE phone = ? ORDER BY id ASC", (phone,))
        rows = cur.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows][-limit:]

# ==========================================
# 4. AI BRAIN (Consultant Logic)
# ==========================================
def ask_ez_bot(user_phone, user_message):
    profile = get_user_profile(user_phone)
    history = get_chat_history(user_phone)
    current_name = profile['name']
    today_date = datetime.now().strftime("%A, %B %d, %Y")
    
    # 1. RETRIEVE RELEVANT INFO (RAG)
    relevant_knowledge = retrieve_context(user_message)
    print(f"🔍 RAG Context for '{user_message}':\n{relevant_knowledge}\n")

    # 2. CONSTRUCT SYSTEM PROMPT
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
    1. **ACTIVE LISTENING**: If the user shares a detail (e.g., "I want a pool"), you MUST acknowledge it first (e.g., "A pool would be a fantastic addition!") BEFORE asking your next question.
    2. **ONE QUESTION RULE**: Never ask more than ONE question at a time. Do not overwhelm the user.
    3. **ANSWER FIRST**: If the user asks a question (e.g., "What do you do?", "Where are you located?"), ANSWER IT DIRECTLY. Do not ignore it to push your agenda.
    4. **SOFT CLOSING**: Try to schedule a meeting ("Would you be open to a site visit?"), but if the user says "No" or "Chat first", IMMEDIATELY respect that and continue the consultation via text.
    5. **CLARITY**: If the user asks to "break it down" or says they are overwhelmed, apologize and switch to asking simple, single questions.

    CRITICAL KNOWLEDGE ENFORCEMENT:
    - If asked "What do you do?", list: Remodeling, New Construction, Roofing, Concrete, Outdoor.
    - If asked about "Quotes", confirm that we offer FREE quotes/estimations.

    COMMANDS (Output these ALONE if the condition is met):
    - [SET_NAME: <Name>]
    - [SAVE_LEAD] (Trigger this when you have gathered: Project Type + Timeline/Budget)
    - [SCHEDULE_MEETING] (Trigger this ONLY if the user explicitly agrees to a date/time or visit)
    """

    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_message}]

    try:
        completion = client.chat.completions.create(
            model="gpt-4o",
            messages=messages, 
            max_tokens=250,
            temperature=0.6 # Slightly higher for flow
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"❌ AI Error: {e}")
        return "I'm having a bit of trouble checking the schedule. Please call us directly at (786) 306-7900."

# ==========================================
# 5. FLASK SERVER ROUTES
# ==========================================
@app.route("/whatsapp", methods=['POST'])
def whatsapp():
    # Parse Twilio Request
    user_phone = request.values.get('From', '').replace('whatsapp:', '')
    user_message = request.values.get('Body', '').strip()
    
    print(f"📩 {user_phone}: {user_message}")

    # Save User Message
    save_chat(user_phone, "user", user_message)
    
    # Generate AI Response
    raw_reply = ask_ez_bot(user_phone, user_message)
    clean_reply = raw_reply

    # --- COMMAND PROCESSING ---
    if "[SET_NAME:" in raw_reply:
        try:
            start = raw_reply.find("[SET_NAME:") + 10
            end = raw_reply.find("]", start)
            new_name = raw_reply[start:end].strip()
            update_user_name(user_phone, new_name)
            clean_reply = clean_reply.replace(f"[SET_NAME: {new_name}]", "")
        except:
            pass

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
    
    # Save Assistant Message
    save_chat(user_phone, "assistant", clean_reply)
    
    # Return TwiML (XML) to Twilio
    return Response(f"<Response><Message>{clean_reply}</Message></Response>", mimetype='application/xml')

# ==========================================
# 6. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    init_db()               # Create SQLite tables
    populate_knowledge_base() # Load RAG data
    print("🚀 Server is running on Port 5000...")
    app.run(host="0.0.0.0", port=5000)
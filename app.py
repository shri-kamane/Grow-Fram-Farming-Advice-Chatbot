import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import chromadb

load_dotenv()

# ---------- setup (runs once, cached) ----------
@st.cache_resource
def setup():
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    # PersistentClient -> embeddings disk pe "chroma_db" folder me save hote hain,
    # dobara run karne pe wahi se load ho jayenge, dobara embed nahi hoga
    chroma = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma.get_or_create_collection("Crop_data")

    # agar collection me pehle se data hai, to seedha usi ko use karo
    if collection.count() > 0:
        return client, collection

    with open("Crop_data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # split by blank lines -> har crop ka pura block (naam + details) ek chunk banega,
    # sirf ek line nahi (jaise pehle ho raha tha)
    raw_blocks = [p.strip() for p in text.split('\n\n') if p.strip()]

    # chhote separator/section-header blocks (===, ###, etc.) ko hata do,
    # sirf real crop info wale blocks rakho
    chunk = [b for b in raw_blocks if len(b) > 50]

    if not chunk:
        st.error("Crop_data.txt khaali hai. Usme crop info daalo.")
        st.stop()

    if collection.count() == 0:
        collection.add(
            documents=chunk,
            ids=[f"doc_{i}" for i in range(len(chunk))]
        )

    return client, collection


client, collection = setup()


# ---------- language detect + translate-to-English ----------
def detect_and_translate_to_english(text):
    """User ka input language detect karke English me translate karta hai.
    Retrieval hamesha English query se karni hai kyunki Chroma me stored
    crop data English me hai."""
    prompt = f'''Detect the language of the following text and translate it to English.
Respond ONLY in this exact JSON format, nothing else, no markdown fences:
{{"language": "<detected language name>", "translated": "<English translation>"}}

Text: {text}'''

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0
    )

    raw = response.choices[0].message.content.strip()
    # kabhi kabhi model ```json fences laga deta hai, unhe hata do
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(raw)
        return data["language"], data["translated"]
    except (json.JSONDecodeError, KeyError):
        # fallback: agar JSON parse fail ho jaye, English hi maan lo
        return "English", text


# ---------- rag answer function ----------
def ask(question_english, target_lang):
    results = collection.query(
        query_texts=[question_english],
        n_results=3
    )
    chunk = results['documents'][0]
    context = "\n".join(chunk)

    rag_prompt = f'''Use ONLY the context given below to answer the question. Translate your answer into {target_lang}.
If the context does not contain the answer, say "I don't have information about this in my documents."
But if the question is related to crops in general, then give a general answer based on your own knowledge.
If the question is at a basic level, give a simple answer.
At the end of every answer, add this line (also translated into {target_lang}): "Note: I am not a professional, so please consult an expert for accurate advice."

context: {context}
question: {question_english}
answer:'''

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": rag_prompt}],
        max_tokens=300,
        temperature=0.5
    )
    return response.choices[0].message.content


# ---------- streamlit ui ----------
st.set_page_config(page_title="GrowFarm - Crop Advisor", page_icon="🌾")
st.title("🌾 GrowFarm - Crop Advice Chatbot")
st.caption("Apni bhasha me sawaal poocho — language automatically detect ho jayegi.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# show past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# chat input
user_input = st.chat_input("Apna crop-related sawaal likho...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Sochte hain..."):
            detected_lang, translated_question = detect_and_translate_to_english(user_input)
            answer = ask(translated_question, target_lang=detected_lang)
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
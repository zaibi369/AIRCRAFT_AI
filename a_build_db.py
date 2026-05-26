import os
import chromadb
import ollama

def build_offline_database():
    text_file = "extracted_book_text.txt"
    
    if not os.path.exists(text_file):
        print(f"❌ Error: {text_file} not found! Run ocr_processor.py first.")
        return

    print("📖 Reading extracted book text...")
    with open(text_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Split the book into paragraphs
    chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
    print(f"✂️ Split book into {len(chunks)} text segments.")

    print("🗄️ Initializing local database storage...")
    chroma_client = chromadb.PersistentClient(path="./aircraft_vector_db")
    
    # Delete the old broken 384-dimension version to clear the error
    try:
        chroma_client.delete_collection(name="combat_aircraft")
        print("🗑️ Cleared out old incorrect database version.")
    except:
        pass

    # Create a fresh database collection
    collection = chroma_client.get_or_create_collection(name="combat_aircraft")

    print("🧠 Generating professional 768-dimension embeddings via Ollama...")
    for index, chunk in enumerate(chunks):
        try:
            # Manually get the 768-width embedding map from Ollama
            response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
            embedding = response["embedding"]
            
            # Save the text alongside its matching mathematical embedding vector
            collection.add(
                ids=[f"chunk_{index}"],
                embeddings=[embedding],
                documents=[chunk]
            )
        except Exception as e:
            print(f"⚠️ Error indexing chunk {index}: {e}")
            
        if index % 20 == 0:
            print(f" Indexed {index}/{len(chunks)} segments...")

    print("✅ Success! Your high-speed book database is permanently saved offline.")

if __name__ == "__main__":
    build_offline_database()

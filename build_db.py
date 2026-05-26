import os
import chromadb
import ollama

def build_offline_database():
    text_file = "extracted_book_text.txt"
    
    if not os.path.exists(text_file):
        print(f"❌ Error: '{text_file}' not found! Place your text file in this folder.")
        return

    print("📖 Reading extracted book text...")
    with open(text_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Split the book into paragraphs using double line breaks
    chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
    print(f"✂️ Split book into {len(chunks)} text segments.")

    print("🗄️ Initializing local database storage...")
    chroma_client = chromadb.PersistentClient(path="./aircraft_vector_db")
    collection = chroma_client.get_or_create_collection(name="combat_aircraft")

    print("🧠 Ingesting book contents using local Ollama embeddings...")
    for index, chunk in enumerate(chunks):
        try:
            # Calculate the vector layout map offline
            embed_resp = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
            vector = embed_resp["embedding"]
            
            # Save data to your hard drive database folder
            collection.add(
                ids=[f"chunk_{index}"],
                embeddings=[vector],
                documents=[chunk]
            )
            
            if index % 20 == 0:
                print(f" Indexed {index}/{len(chunks)} segments...")
                
        except Exception as e:
            print(f"⚠️ Error indexing chunk_{index}: {e}")

    print("✅ Success! Your book database is permanently saved offline.")

if __name__ == "__main__":
    build_offline_database()

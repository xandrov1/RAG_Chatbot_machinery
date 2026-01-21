from sentence_transformers import SentenceTransformer
import faiss
import pickle
import requests

# 1. Load saved data and models
print("Loading model and database...")
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("forming_heading.index")
with open('chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)
print("Ready!\n")

# Returns top k results that match question contents
def retrieve_relevant_chunks(question, k=3): 
    
    # 2. Embed the question
    query_embedding = model.encode([question])
    
    # 3. Search FAISS
    distances, indices = index.search(query_embedding.astype('float32'), k)
    
    # 4. Get matching chunks
    retrieved_chunks = [chunks[i] for i in indices[0]]
    
    # 5. Return context
    return retrieved_chunks

def answer_question(user_question):

    # Retrieve relevant chunks
    retrieved_chunks = retrieve_relevant_chunks(user_question, k=10)
    # Format context
    context = "\n".join(retrieved_chunks)

    # DEBUG output:
    print("\n--- Retrieved Context ---")
    print(context)
    print("--- End Context ---\n")
    
    # Send to Ollama API
    url = "http://localhost:11434/api/chat"
    
    payload = {
        "model": "llama3.2", # Model used
        "messages": [   # Chat format
            {
                "role": "user",
                "content": f"""You are a technical assistant. Based ONLY on this exact data: 
                {context}
                Answer this question using the exact values from the data above: {user_question}""" # Prompt. Starts from "content:..."
            }
        ],
        "stream": False, # Get full response at once (not word-by-word)
        "options": {"temperature": 0} # temperature: 0 => Produce predictable, consistent, responses (no randomness/creativity). HOPEFULLY!
    }
    
    response = requests.post(url, json=payload) # Send HTTP POST request to Ollama
    result = response.json() # Extract the answer from JSON response returned by Ollama
    return result['message']['content'] # Return just text answer

# Interactive loop
print("Ask questions about the machines. Type 'end' or 'END' to quit.\n")
while True:
    question = input("Question: ").strip()
    
    if question.lower() == "end":
        print("Goodbye!")
        break
    
    if not question:
        print("Please enter a question.\n")
        continue
    
    answer = answer_question(question)
    print(f"\nAnswer: {answer}\n")
    print("-" * 50 + "\n") 
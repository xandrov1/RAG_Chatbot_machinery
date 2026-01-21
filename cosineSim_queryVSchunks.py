# Test for sentence transformer to use for vector database using cosine similarity

from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

# Test queries
q1 = "What is the heading load for SP260?" # - full natural language question
q2 = "SP260 heading load" #  - short, keyword-style query
q3 = "Tell me about the knife diameter" # - different topic entirely

# Test chunks
c1 = "Machine: SP260, Characteristic: Heading load, Value: 800 KN"
c2 = "Machine: SP260, Characteristic: Knife - Ø, Value: 31 mm"
c3 = "Machine: SP160, Characteristic: Heading load, Value: 500 KN"

# Get embeddings
queries = model.encode([q1, q2, q3])
chunks = model.encode([c1, c2, c3])

# Check similarity scores
print("All Queries vs All Chunks:")
for i, query in enumerate([q1, q2, q3]):
    print(f"\nQuery {i+1} ('{query[:30]}...') vs Chunks:")
    for j, chunk in enumerate(chunks):
        score = util.cos_sim(queries[i], chunks[j])
        print(f"  Chunk {j+1}: {score.item():.3f}")
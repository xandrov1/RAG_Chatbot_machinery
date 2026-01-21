# Checking retrieval's performance
# Given embedding model (all-MiniLM-L6-v2) and chunking strategy (row-by-row), does FAISS retrieve the right information?

# Evaluation set with 30 questions across different categories

eval_set = [
    # QUANTITATIVE QUERIES (specific single values) - 10 questions
    {
        "id": 1,
        "question": "What is the heading load for SP260?",
        "expected_keywords": ["SP260", "Heading load", "800", "KN"],
        "category": "quantitative",
        "expected_answer": "800 KN"
    },
    {
        "id": 2,
        "question": "What is the main motor power for SP570?",
        "expected_keywords": ["SP570", "Main motor", "100", "KW"],
        "category": "quantitative",
        "expected_answer": "100 KW"
    },
    {
        "id": 3,
        "question": "What's the speed range for SP360?",
        "expected_keywords": ["SP360", "Speed", "200", "rpm"],
        "category": "quantitative",
        "expected_answer": "200 rpm"
    },
    {
        "id": 4,
        "question": "What is the net mass of SP460?",
        "expected_keywords": ["SP460", "Net mass", "44000", "Kg"],
        "category": "quantitative",
        "expected_answer": "44000 Kg"
    },
    {
        "id": 5,
        "question": "What is the knife diameter for SP260-WF?",
        "expected_keywords": ["SP260-WF", "Knife", "31", "mm"],
        "category": "quantitative",
        "expected_answer": "31 mm"
    },
    {
        "id": 6,
        "question": "How many dies does KSP12 have?",
        "expected_keywords": ["KSP12", "Number of dies", "10D2B"],
        "category": "quantitative",
        "expected_answer": "10D2B"
    },
    {
        "id": 7,
        "question": "What is the cut-off diameter for SP670-AL?",
        "expected_keywords": ["SP670-AL", "Cut-off diameter", "33", "mm"],
        "category": "quantitative",
        "expected_answer": "33 mm"
    },
    {
        "id": 8,
        "question": "What is the heating power for SP360-WF?",
        "expected_keywords": ["SP360-WF", "Heating power", "25+50", "kW"],
        "category": "quantitative",
        "expected_answer": "25+50 kW"
    },
    {
        "id": 9,
        "question": "What is the thread diameter for SP38?",
        "expected_keywords": ["SP38", "Thread diameter", "M14/M12"],
        "category": "quantitative",
        "expected_answer": "M14/M12"
    },
    {
        "id": 10,
        "question": "What is the die kick-out max for SP451-EL?",
        "expected_keywords": ["SP451-EL", "Die kick-out", "60-300", "mm"],
        "category": "quantitative",
        "expected_answer": "60-300 mm"
    },
    
    # COMPARATIVE QUERIES (compare 2 machines) - 10 questions
    {
        "id": 11,
        "question": "Compare the net mass of SP570 and SP260-EL-WF",
        "expected_keywords": ["SP570", "SP260-EL-WF", "Net mass", "50000", "15000"],
        "category": "comparative",
        "expected_answer": "SP570: 50000 kg, SP260-EL-WF: 15000 kg"
    },
    {
        "id": 12,
        "question": "What's the difference in heading load between SP160 and SP260?",
        "expected_keywords": ["SP160", "SP260", "Heading load", "500", "800"],
        "category": "comparative",
        "expected_answer": "SP160: 500 KN, SP260: 800 KN"
    },
    {
        "id": 13,
        "question": "Compare the main motor power between SP360 and SP460",
        "expected_keywords": ["SP360", "SP460", "Main motor", "45", "75"],
        "category": "comparative",
        "expected_answer": "SP360: 45 KW, SP460: 75 KW"
    },
    {
        "id": 14,
        "question": "Which has more dies, SP270 or SP370?",
        "expected_keywords": ["SP270", "SP370", "Number of dies", "6"],
        "category": "comparative",
        "expected_answer": "Both have 6 dies"
    },
    {
        "id": 15,
        "question": "Compare speed range between SP570 and SP570-C",
        "expected_keywords": ["SP570", "SP570-C", "Speed", "120", "130"],
        "category": "comparative",
        "expected_answer": "SP570: 120 rpm, SP570-C: 130 rpm"
    },
    {
        "id": 16,
        "question": "What's the difference in net mass between SP670-AL and SP670-AS?",
        "expected_keywords": ["SP670-AL", "SP670-AS", "Net mass", "115000"],
        "category": "comparative",
        "expected_answer": "Both have 115000 kg"
    },
    {
        "id": 17,
        "question": "Compare the cut-off length between SP260-EL and SP270-EL",
        "expected_keywords": ["SP260-EL", "SP270-EL", "Cut-off length", "115"],
        "category": "comparative",
        "expected_answer": "Both have 115 mm max"
    },
    {
        "id": 18,
        "question": "Which has higher heading load, SP38 or SP48?",
        "expected_keywords": ["SP38", "SP48", "Heading load", "1400", "2200"],
        "category": "comparative",
        "expected_answer": "SP48 has higher (2200 KN vs 1400 KN)"
    },
    {
        "id": 19,
        "question": "Compare knife diameter between SP18 and SP28",
        "expected_keywords": ["SP18", "SP28", "Knife", "20", "31"],
        "category": "comparative",
        "expected_answer": "SP18: 20 mm, SP28: 31 mm"
    },
    {
        "id": 20,
        "question": "What's the difference in main motor between SP260-WF and SP360-WF?",
        "expected_keywords": ["SP260-WF", "SP360-WF", "Main motor", "30", "45"],
        "category": "comparative",
        "expected_answer": "SP260-WF: 30 kW, SP360-WF: 45 kW"
    },
    
    # SUPERLATIVE/QUALITATIVE QUERIES (max, min, which has highest) - 10 questions
    {
        "id": 21,
        "question": "Which warm former has the highest temperature?",
        "expected_keywords": ["900", "temperature", "°C"],
        "category": "superlative",
        "expected_answer": "All warm formers have max temperature of 900°C"
    },
    {
        "id": 22,
        "question": "Which machine has the highest heading load?",
        "expected_keywords": ["SP670-AS", "Heading load", "6500", "KN"],
        "category": "superlative",
        "expected_answer": "SP670-AS with 6500 KN"
    },
    {
        "id": 23,
        "question": "What's the smallest cut-off diameter available?",
        "expected_keywords": ["KSP12", "SP18", "Cut-off diameter", "7.2", "8"],
        "category": "superlative",
        "expected_answer": "KSP12 with 7.2 mm"
    },
    {
        "id": 24,
        "question": "Which machine has the most dies?",
        "expected_keywords": ["KSP12", "10D2B", "Number of dies"],
        "category": "superlative",
        "expected_answer": "KSP12 with 10D2B configuration"
    },
    {
        "id": 25,
        "question": "Which machine is the heaviest?",
        "expected_keywords": ["SP670-AL", "SP670-AS", "Net mass", "115000"],
        "category": "superlative",
        "expected_answer": "SP670-AL and SP670-AS at 115000 kg"
    },
    {
        "id": 26,
        "question": "What's the highest main motor power available?",
        "expected_keywords": ["SP670-AL", "SP670-AS", "Main motor", "150", "KW"],
        "category": "superlative",
        "expected_answer": "150 KW (SP670-AL and SP670-AS)"
    },
    {
        "id": 27,
        "question": "Which machine has the fastest speed range?",
        "expected_keywords": ["SP160", "SP18", "Speed", "350", "rpm"],
        "category": "superlative",
        "expected_answer": "SP160 and SP18 at 350 rpm"
    },
    {
        "id": 28,
        "question": "What's the longest cut-off length available?",
        "expected_keywords": ["SP451-EL", "Cut-off length", "350", "mm"],
        "category": "superlative",
        "expected_answer": "SP451-EL with 350 mm"
    },
    {
        "id": 29,
        "question": "Which machine has the largest die pocket size?",
        "expected_keywords": ["SP670-AL", "SP670-AS", "Die", "150x295"],
        "category": "superlative",
        "expected_answer": "SP670-AL and SP670-AS: 150x295 mm"
    },
    {
        "id": 30,
        "question": "Which combined header has the lowest heading load?",
        "expected_keywords": ["KSP12", "Heading load", "270", "KN"],
        "category": "superlative",
        "expected_answer": "KSP12 with 270 KN"
    }
]

from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Load saved data and models
print("Loading model and database...")
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("forming_heading.index")
with open('chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)
print("Ready!\n")

# Returns top k results that match question contents
def retrieve_relevant_chunks(question, k=3): 
    
    # Embed the question
    query_embedding = model.encode([question])
    
    # Search FAISS
    distances, indices = index.search(query_embedding.astype('float32'), k)
    
    # Get matching chunks
    retrieved_chunks = [chunks[i] for i in indices[0]]
    
    # Return context
    return retrieved_chunks

def evaluate_retrieval(question, expected_keywords):
    chunks = retrieve_relevant_chunks(question, k=10)
    context = "\n".join(chunks)
    score = sum(1 for kw in expected_keywords if kw in context)
    return score / len(expected_keywords)

# Run evaluation
results = []
for test in eval_set:
    score = evaluate_retrieval(test["question"], test["expected_keywords"])
    results.append({
        "id": test["id"],
        "question": test["question"],
        "category": test["category"],
        "score": score,
        "passed": score >= 0.75  # 75% threshold
    })

# Summary statistics
total_score = sum(r["score"] for r in results) / len(results)
passed = sum(1 for r in results if r["passed"])

print(f"\n=== EVALUATION RESULTS ===")
print(f"Overall Retrieval Accuracy: {total_score:.2%}")
print(f"Tests Passed (≥75%): {passed}/{len(results)}")

# Breakdown by category
for category in ["quantitative", "comparative", "superlative"]:
    cat_results = [r for r in results if r["category"] == category]
    cat_score = sum(r["score"] for r in cat_results) / len(cat_results)
    print(f"{category.capitalize()}: {cat_score:.2%}")

# Show failures
print("\n=== FAILED TESTS ===")
for r in results:
    if not r["passed"]:
        print(f"Q{r['id']}: {r['question']} (score: {r['score']:.2%})")
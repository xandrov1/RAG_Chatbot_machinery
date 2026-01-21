# RAG Chatbot

A Retrieval-Augmented Generation (RAG) system for querying technical specifications of industrial machinery. Built with FAISS for vector search and Llama 3.2 for answer generation, running locally for cost efficiency.

## Overview

This chatbot allows users to ask natural language questions about machine specifications and receive answers based on technical documentation. Instead of manually searching through PDFs or tables, users can ask questions like "What is the heading load for SP260?" and get responses derived from the underlying data.

## Technical Stack

- **Embeddings**: sentence-transformers (`all-MiniLM-L6-v2`) - 384-dimensional vectors
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **LLM**: Llama 3.2 (locally hosted via Ollama)
- **Data Processing**: pandas
- **API**: Ollama local API

## Setup

### Prerequisites

- Python 3.8+
- Ollama installed and running locally ([installation guide](https://ollama.ai))
- 8GB RAM minimum (for running Llama 3.2 on CPU)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Pull Llama 3.2 model:
```bash
ollama pull llama3.2
```

4. Build the vector database:
```bash
python src/build_database.py
```

This will:
- Convert wide-format CSVs to long format
- Generate embeddings for all machine specifications
- Create FAISS index for similarity search
- Save processed data to `all_machines_long.csv`

## Usage

Run the chatbot:
```bash
python src/chatbot.py
```

Example queries:
- "What is the heading load for SP260?"
- "Compare the net mass of SP570 and SP260-EL-WF"
- "Which warm former has the highest temperature?"
- "What's the speed for SP360?"

Type `end` or `END` to quit.

## How It Works

1. **Data Preprocessing**: Machine specifications are converted from wide format (machine names as columns) to long format (one row per characteristic per machine) for better retrieval context.

2. **Embedding Generation**: Each specification row is converted to a 384-dimensional vector using sentence-transformers.

3. **Retrieval**: When a user asks a question:
   - The question is embedded using the same model
   - FAISS finds the top-k most similar specification chunks (k=10)
   - Retrieved context is passed to the LLM

4. **Answer Generation**: Llama 3.2 generates an answer based strictly on the retrieved context, with temperature=0 for consistency.

## Model Selection

I evaluated two models for this project:

| Model | Performance |
|-------|-------------|
| **Phi3** | Correct units, but hallucinated numerical values (e.g., invented "3600 KN" instead of actual values) |
| **Llama 3.2** | Correct numerical values, occasional unit errors (fixed with improved chunking) |

**Decision**: Chose Llama 3.2 because accurate numbers are critical for machine specifications - wrong values could cause equipment damage. Units can be verified separately or are implied by context.

## Evaluation Results

### Two-Phase Testing Approach

**Phase 1: Retrieval-Only Evaluation**

Initial testing focused on evaluating FAISS retrieval quality by checking whether retrieved chunks contained the necessary keywords to answer each question.

| Category | Retrieval Accuracy | Tests Passed (≥75%) |
|----------|-------------------|---------------------|
| **Quantitative** (single values) | 100% | 10/10 |
| **Comparative** (2 machines) | 85.5% | 8/10 |
| **Superlative** (max/min) | 76.8% | 6/10 |
| **Overall** | **87.4%** | **24/30** |

This showed strong retrieval performance, with expected degradation on superlative queries where semantic similarity search doesn't capture all relevant machines.

**Phase 2: End-to-End System Evaluation**

Testing the complete system (retrieval + LLM answer generation) revealed significantly lower performance:

| Category | Answer Accuracy | Correct Answers |
|----------|----------------|-----------------|
| **Quantitative** (single values) | 70% | 7/10 |
| **Comparative** (2 machines) | 30% | 3/10 |
| **Superlative** (max/min) | 50% | 5/10 |
| **Overall** | **50%** | **15/30** |

### Key Findings

**Retrieval Issues:**
- Machine name variants cause problems (e.g., SP260 vs SP260-WF, SP360 vs SP360-EL)
- Fixed k=10 insufficient for comparative queries requiring data from multiple machines
- Superlative queries struggle because FAISS returns semantically similar chunks rather than comprehensive scans

**LLM Issues:**
- Hallucinations even with correct context (e.g., said 85mm when context clearly states 115mm)
- Cannot compare multi-dimensional values (e.g., chose 100x195mm over 150x295mm as "largest")
- Truncates range values (60-300 → 60)
- Confused by similar machine names in context (e.g., SP38 vs SP38-SL)
- Hangs on non-standard formats (e.g., "10D2B" for die count)

### Example Successes
```
Q: "Which warm former has the highest temperature?"
A: "Based on the provided data, all machines have the same maximum temperature 
    of 900°C (1652°F). Therefore, it is not possible to determine which specific 
    machine has the highest temperature, as they are all tied for this characteristic."
✓ Correct - properly identified all machines share the same value
```
```
Q: "Which machine is the heaviest?"
A: "The largest value for net mass is 115000 Kg, which belongs to two machines:
    Machine Type: Large Part Formers, Machine: SP670-AL
    Machine Type: Large Part Formers, Machine: SP670-AS
    Both machines have the same weight, so they are tied as the heaviest."
✓ Correct - found maximum value and identified both machines
```

### Example Failures
```
Q: "What's the smallest cut-off diameter available?"
Context retrieved: KSP12 (7.2mm), SP160 (8mm), and others
A: "The smallest cut-off diameter available is 8 mm... Machine: SP160"
✗ Wrong - LLM ignored 7.2mm value that was in the context
```
```
Q: "Compare the cut-off length between SP260-EL and SP270-EL"
Context: SP260-EL: 115mm, SP270-EL: 115mm
A: "The cut-off length for SP260-EL is 115 mm and for SP270-EL is 85 mm"
✗ Wrong - LLM hallucinated 85mm despite context showing 115mm for both
```

## Limitations

**System-Level:**
- 50% end-to-end accuracy indicates significant room for improvement
- Prototype scope covers forming/heading machines and related equipment
- ~20 second average response time on CPU
- No conversational memory - each query is independent

**Retrieval-Level:**
- FAISS struggles with machine name variants and suffixes
- Fixed k=10 misses relevant chunks for complex queries
- Semantic similarity not optimal for superlative queries requiring exhaustive search

**LLM-Level:**
- Llama 3.2 cannot reliably compare multi-dimensional values
- Prone to hallucination even with correct retrieved context
- Struggles with edge cases (non-numeric values, ranges, similar names)

## Lessons Learned

This project demonstrated the gap between retrieval quality and end-to-end system performance in RAG applications. While FAISS retrieval achieved 87.4% accuracy, the complete system only achieved 50% accuracy due to LLM reasoning failures and edge case handling issues.

**Key Takeaways:**
1. Retrieval accuracy is necessary but not sufficient for RAG system success
2. LLM selection critically impacts answer quality - Llama 3.2's reasoning limitations became the bottleneck
3. Systematic evaluation revealed failure modes that wouldn't be apparent from casual testing
4. Machine name normalization and adaptive k would improve retrieval performance

## Data Source

Machine specifications data represents technical characteristics of industrial forming and heading machinery, including progressive headers, combined headers, warm formers, and large part formers. Data includes specifications such as heading load, cut-off diameter, number of dies, motor power, and dimensional measurements across multiple machine models.

## Future Improvements

**High Priority:**
- Switch to more capable LLM or fine-tune for numerical reasoning
- Implement adaptive k based on query type (k=20 for comparisons, k=30 for superlatives)
- Add machine name normalization and exact-match filtering

**Medium Priority:**
- Post-processing validation to catch obvious hallucinations
- Timeout handling for edge cases that cause LLM to hang
- Explicit prompt engineering to handle range values and similar machine names

**Lower Priority:**
- Multi-turn conversations with chat history
- GPU deployment for faster inference
- Expand coverage to additional machine types

## Testing

Run embedding similarity tests:
```bash
python tests/test_embeddings.py
```

Run retrieval evaluation (checks if correct chunks are retrieved):
```bash
python tests/evaluate_retrieval.py
```

Run end-to-end evaluation (checks if final answers are correct):
```bash
python tests/evaluate_system.py
```

## License

MIT
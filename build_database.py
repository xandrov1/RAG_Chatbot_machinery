import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os

# CSVs directories
csv_files=[
    'data/Progressive_Headers/progressive_headers.csv', 
    'data/Progressive_Headers_LSS/progressive_headers_lss.csv',
    'data/Combined_Headers/combined_headers.csv',
    'data/Combined_Headers_LSS/combined_headers_lss.csv',
    'data/Large_Part_Formers/large_part_formers.csv',
    'data/1D_2B_Combined_Headers/1D_2B_combined_headers.csv',
    'data/Warm_Formers/warm_formers.csv'
]

all_data = [] # Temporary dataset holder

# Load and process each csv
for csv_file in csv_files:
    if not os.path.exists(csv_file):
        print(f"Skipping {csv_file} - not found")
        continue

    print(f"Loading{csv_file}...")
    df = pd.read_csv(csv_file)

    # Covert from wide to long format
    df_long = df.melt(id_vars=['Section', 'Characteristic', 'Unit'], var_name='Machine', value_name='Value')

    # Add machine type from folder name
    machine_type = os.path.basename(os.path.dirname(csv_file)).replace('_', ' ')
    df_long['Machine_Type'] = machine_type

    all_data.append(df_long)

# Combine all machine types
combined_df = pd.concat(all_data, ignore_index=True)
# Reorder Columns
combined_df = combined_df[['Machine_Type', 'Machine', 'Section', 'Characteristic', 'Unit', 'Value']]
print(f"\nTotal rows: {len(combined_df)}")
# Save combined long formats
combined_df.to_csv('all_machines_long.csv', index=False)

# Reload from file for database building
print("\nLoading processed data for embedding...")
df = pd.read_csv('all_machines_long.csv')

# Create text chunks
chunks = []
for index, row in df.iterrows():
    chunk = f"Machine Type: {row['Machine_Type']}, Machine: {row['Machine']}, Section: {row['Section']}, Characteristic: {row['Characteristic']}, Unit: {row['Unit']}, Value: {row['Value']}"
    chunks.append(chunk)
print(f"Created {len(chunks)} text chunks")

# Generate embeddings
print("Generating embeddings...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks)
print(f"Shape of embeddings: {embeddings.shape}")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings.astype('float32'))

# Save to disk
faiss.write_index(index, "forming_heading.index")
with open('chunks.pkl', 'wb') as f:
    pickle.dump(chunks, f)

print("\nDatabase built successfully!")
print(f"- Index saved: forming_heading.index")
print(f"- Chunks saved: chunks.pkl")
print(f"- Long format CSV: all_machines_long.csv")


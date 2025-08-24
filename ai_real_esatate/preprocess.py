import pandas as pd
from langchain_core.documents import Document
from langchain.embeddings.sentence_transformer import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm  # progress bar

# Load CSV
df = pd.read_csv('zameen-reduced.csv')

# Clean the dataset
def clean_dataframe(df):
    critical_columns = ['property_id', 'location', 'city', 'property_type', 'price', 'purpose']
    df = df.dropna(subset=critical_columns)
    
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    
    numeric_columns = ['bedrooms', 'baths', 'latitude', 'longitude', 'Area Size']
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    string_columns = ['agency', 'agent', 'Area Type', 'Area Category', 'page_url', 'province_name']
    df[string_columns] = df[string_columns].fillna('Unknown')
    
    df['date_added'] = df['date_added'].fillna('Unknown')
    
    return df

df = clean_dataframe(df)

# Convert row to document string
def row_to_document(row):
    return f"""
Property ID: {row['property_id']}
Location: {row['location']}, {row['city']}, {row['province_name']}
Type: {row['property_type']}
Price: {row['price']}
Purpose: {row['purpose']}
Bedrooms: {row['bedrooms']}
Bathrooms: {row['baths']}
Area: {row['area']} {row['Area Type']} (Size: {row['Area Size']}, Category: {row['Area Category']})
Agency: {row['agency']}
Agent: {row['agent']}
Date Added: {row['date_added']}
Latitude: {row['latitude']}, Longitude: {row['longitude']}
Page URL: {row['page_url']}
"""

# Create LangChain Documents with progress bar
documents = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Creating documents"):
    doc_text = row_to_document(row)
    metadata = row.to_dict()
    documents.append(Document(page_content=doc_text, metadata=metadata))

# Set up embeddings and vector DB
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("✅ Vector database created and saved to ./chroma_db")

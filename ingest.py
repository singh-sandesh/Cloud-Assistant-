import sys
from snowflake.snowpark import Session
from PyPDF2 import PdfReader
from snowflake.snowpark.functions import col
# Load secrets from Streamlit
connection_parameters = st.secrets["connections"]["snowflake"]

def get_chunks_from_pdf(file_path):
    print(f"Reading {file_path}...")
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    
    # Simple chunking: Split by 1000 characters
    chunk_size = 1000
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def main():
    print("Connecting to Snowflake...")
    session = Session.builder.configs(connection_parameters).create()
    
    pdf_path = "aws_guide.pdf" 
    try:
        chunks = get_chunks_from_pdf(pdf_path)
    except FileNotFoundError:
        print(f"Error: Could not find {pdf_path}. Make sure it is in the same folder!")
        return

    print(f"Found {len(chunks)} chunks. Uploading to Snowflake...")

    # Prepare data for insertion
    data_to_insert = []
    for chunk in chunks:
        data_to_insert.append((pdf_path, chunk))

    # Create a DataFrame and write to a temporary table
    df = session.create_dataframe(data_to_insert, schema=["file_name", "chunk_text"])
    df.write.mode("overwrite").save_as_table("raw_text_chunks")

    print("Generating Vector Embeddings (This runs on Snowflake Cortex)...")
    
    # Use Snowflake Cortex to turn text into numbers (Vectors)
    # We use 'snowflake-arctic-embed-m' model which is optimized for retrieval
    session.sql("""
        INSERT INTO doc_embeddings (file_name, chunk_text, embedding)
        SELECT 
            file_name, 
            chunk_text, 
            SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m', chunk_text) 
        FROM raw_text_chunks
    """).collect()
    
    print("Success! Documents embedded and stored.")

if __name__ == "__main__":
    main()
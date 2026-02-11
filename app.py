import streamlit as st
from snowflake.snowpark import Session

# Load secrets from Streamlit
connection_parameters = st.secrets["connections"]["snowflake"]

st.set_page_config(page_title="Cloud Ops Assistant", page_icon="🛡️")
st.title("🛡️ Private Cloud Ops Assistant")
st.caption("Powered by Snowflake Cortex & Llama 3")

@st.cache_resource
def get_session():
    return Session.builder.configs(connection_parameters).create()

try:
    session = get_session()
except Exception as e:
    st.error(f"Could not connect to Snowflake: {e}")
    st.stop()

# User Input
question = st.text_input("Ask a question about your uploaded docs:")

if question:
    with st.spinner("Analyzing documents..."):
        try:
            # OPTIMIZED: Generate embedding AND search in a single SQL query.
            # This keeps the vector inside Snowflake and avoids data type errors.
            cmd_search = f"""
            SELECT chunk_text, 
                   VECTOR_L2_DISTANCE(
                       embedding, 
                       SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m', '{question.replace("'", "''")}')
                   ) as distance
            FROM doc_embeddings
            ORDER BY distance ASC
            LIMIT 3
            """
            
            results = session.sql(cmd_search).collect()
            
            if not results:
                st.warning("No relevant information found in the documents.")
            else:
                # Combine the top 3 chunks into one block of text (Context)
                context_text = "\n\n".join([row['CHUNK_TEXT'] for row in results])

                # 3. Send Context + Question to Llama 3
                prompt = f"""
                You are an expert Cloud DevOps assistant. Answer the question based ONLY on the context below.
                If the answer is not in the context, say "I don't have that information in the provided docs."
                
                Context:
                {context_text}
                
                Question: 
                {question}
                """
                
                # Clean the prompt for SQL (escape single quotes)
                prompt_clean = prompt.replace("'", "''")
                
                cmd_llm = f"SELECT SNOWFLAKE.CORTEX.COMPLETE('llama3-70b', '{prompt_clean}') as answer"
                answer = session.sql(cmd_llm).collect()[0]['ANSWER']
                
                st.markdown("### 🤖 Assistant Answer:")
                st.write(answer)
                
                with st.expander("🔎 View Source Context (RAG)"):
                    st.text(context_text)

        except Exception as e:
            st.error(f"An error occurred: {e}")
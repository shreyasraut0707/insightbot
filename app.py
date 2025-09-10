import os
import streamlit as st
import pickle
import time
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings

import google.generativeai as genai
import numpy as np
from typing import List
import requests
from bs4 import BeautifulSoup
from langchain.schema import Document as LangchainDocument

# Custom GeminiEmbeddings class
class GeminiEmbeddings(Embeddings):
    def __init__(self, model_name="models/embedding-001"):
        self.model_name = model_name
        # Don't store the module, import it when needed

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        import google.generativeai as genai
        embeddings = []
        for text in texts:
            try:
                resp = genai.embed_content(
                    model=self.model_name,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(resp['embedding'])
            except Exception as e:
                print(f"Error embedding document: {e}")
                # Fallback to zero vector if embedding fails
                embeddings.append([0.0] * 768)  # Default embedding size
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        import google.generativeai as genai
        try:
            resp = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_query"
            )
            return resp['embedding']
        except Exception as e:
            print(f"Error embedding query: {e}")
            return [0.0] * 768  # Default embedding size

# Function to extract main article content
def extract_article_content(url):
    """Extract main article content from a URL using BeautifulSoup"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe', 'noscript']):
            element.decompose()
        
        # Try to find main content using common article selectors
        article_selectors = [
            'article',
            '[role="main"]',
            '.article-content',
            '.post-content',
            '.entry-content',
            '.content',
            'main',
            '.article-body',
            '.story-body'
        ]
        
        article_content = None
        for selector in article_selectors:
            article_content = soup.select_one(selector)
            if article_content:
                break
        
        # If no specific article element found, try to get the largest text block
        if not article_content:
            # Look for divs with substantial text content
            potential_content = soup.find_all(['div', 'section'], string=True)
            if potential_content:
                article_content = max(potential_content, key=lambda x: len(x.get_text()))
            else:
                article_content = soup
        
        # Extract and clean text
        text = article_content.get_text(separator='\n', strip=True)
        
        # Clean up the text
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        cleaned_text = '\n'.join(lines)
        
        return cleaned_text, url
        
    except Exception as e:
        print(f"Error extracting content from {url}: {e}")
        return "", url

# Load Gemini API key from env.txt
load_dotenv("env.txt")

st.title("Bot: News Research Tool 📈")
st.sidebar.title("News Article URLs")
st.write("Enter up to 3 news article URLs in the sidebar and click 'Process URLs'. Then ask a question below!")

st.info("To get started, enter URLs in the sidebar and click 'Process URLs'.")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    if url.strip():
        urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_gemini.pkl"

main_placeholder = st.empty()

# Check if Gemini API Key is loaded
api_key = "AIzaSyBDQ2_rTkBh0nabV_j862TZ7ODGuR_fKHI"
if not api_key:
    st.error("GOOGLE_API_KEY is missing in env.txt or not loaded properly.")
else:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

if process_url_clicked:
    if not urls:
        st.error("Please enter at least one valid URL.")
    else:
        try:
            # Extract main article content from URLs
            main_placeholder.text("Extracting article content...✅✅✅")
            extracted_docs = []
            
            for i, url in enumerate(urls):
                main_placeholder.text(f"Processing URL {i+1}/{len(urls)}: {url[:50]}...")
                content, source_url = extract_article_content(url)
                if content.strip():
                    # Create a document-like object
                    doc_dict = {
                        'page_content': content,
                        'metadata': {'source': source_url}
                    }
                    extracted_docs.append(doc_dict)
                    st.write(f"✅ Successfully extracted content from URL {i+1}")
                else:
                    st.warning(f"⚠️ Could not extract content from URL {i+1}: {url}")
                    
            if not extracted_docs:
                st.error("Could not extract content from any of the provided URLs.")
            else:
                main_placeholder.text("Text Splitter...Started...✅✅✅")
                
                # Convert to format expected by text splitter
                class SimpleDoc:
                    def __init__(self, content, metadata):
                        self.page_content = content
                        self.metadata = metadata
                
                docs_for_splitting = [SimpleDoc(doc['page_content'], doc['metadata']) for doc in extracted_docs]
                
                text_splitter = RecursiveCharacterTextSplitter(
                    separators=['\n\n', '\n', '.', ','],
                    chunk_size=1000
                )
                docs = text_splitter.split_documents(docs_for_splitting)
                
                main_placeholder.text(f"Created {len(docs)} text chunks from {len(extracted_docs)} articles")
                
                # Use GeminiEmbeddings instead of OpenAIEmbeddings
                embeddings = GeminiEmbeddings()
                vectorstore_gemini = FAISS.from_documents(docs, embeddings)
                main_placeholder.text("Embedding Vector Started Building...✅✅✅")
                time.sleep(2)
                
                with open(file_path, "wb") as f:
                    pickle.dump(vectorstore_gemini, f)
                st.success(f"URL processing complete! Processed {len(extracted_docs)} articles with {len(docs)} chunks. You can ask a question below.")
        except Exception as e:
            st.error(f"Error processing URLs: {e}")
            import traceback
            st.error(f"Detailed error: {traceback.format_exc()}")

query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path) and api_key:
        try:
            with open(file_path, "rb") as f:
                vectorstore = pickle.load(f)
                # Get the most relevant chunk from the vector store
                docs = vectorstore.similarity_search(query)
                # Concatenate the context
                context = "\n\n".join([doc.page_content for doc in docs])
                prompt = f"""Use the following context to answer the question:
                {context}
                Question: {query}
                """
                response = model.generate_content(prompt)
                st.header("Answer")
                st.write(response.text)
                st.subheader("Context Chunks Used:")
                for doc in docs:
                    st.write(doc.metadata.get('source', ''))
        except Exception as e:
            st.error(f"Error answering your question: {e}")
    else:
        st.error("No processed data found. Please process URLs first.")
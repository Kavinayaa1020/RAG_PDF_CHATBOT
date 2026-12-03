# RAG PDF Chatbot

A Retrieval-Augmented Generation (RAG) based chatbot that allows users to upload PDF documents and ask questions based on their content.

## Features
- Upload and process PDF documents.
- Extract and split text into chunks.
- Generate embeddings using Sentence Transformers.
- Retrieve relevant information using FAISS.
- Generate context-based answers using Google Gemini.
- Display source pages for answers.

## Tech Stack
- Python
- Streamlit
- FAISS
- Sentence Transformers
- Google Gemini API
- PyPDF

## Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Kavinayaa1020/RAG_PDF_CHATBOT.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key
   ```

4. Run the application:
   ```bash
   streamlit run app.py
   ```

## Note
The chatbot answers questions using the uploaded PDF content and provides relevant source references.

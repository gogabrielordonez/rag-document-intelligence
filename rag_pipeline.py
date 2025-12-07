import os
import boto3
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings, ChatBedrock
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

class DocumentIntelligence:
    def __init__(self, region_name="us-east-1"):
        """Initialize the RAG pipeline with AWS Bedrock clients"""
        self.bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=region_name
        )
        
        self.embeddings = BedrockEmbeddings(
            client=self.bedrock_client,
            model_id="amazon.titan-embed-text-v1"
        )
        
        self.llm = ChatBedrock(
            client=self.bedrock_client,
            model_id="anthropic.claude-v2",
            model_kwargs={"max_tokens_to_sample": 2000, "temperature": 0.1}
        )
        
        self.vector_store = None
        self.qa_chain = None

    def ingest_document(self, file_path):
        """
        Ingest a PDF document:
        1. Load PDF
        2. Split text
        3. Create embeddings
        4. Store in FAISS
        """
        print(f"Ingesting {file_path}...")
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200
        )
        docs = text_splitter.split_documents(documents)
        
        self.vector_store = FAISS.from_documents(
            documents=docs,
            embedding=self.embeddings
        )
        
        self._setup_qa_chain()
        return len(docs)

    def _setup_qa_chain(self):
        """Configure RetrievalQA chain with custom prompt"""
        template = """
        Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Use three sentences maximum and keep the answer as concise as possible.
        
        Context: {context}
        
        Question: {question}
        
        Helpful Answer:"""
        
        QA_CHAIN_PROMPT = PromptTemplate(
            input_variables=["context", "question"],
            template=template,
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            ),
            chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
        )

    def query(self, question):
        """Run the QA chain against the vector store"""
        if not self.qa_chain:
            raise ValueError("Document not ingested. Please run ingest_document first.")
        
        result = self.qa_chain.invoke({"query": question})
        return result["result"]
    
    def save_index(self, path="faiss_index"):
        """Save FAISS index to disk"""
        if self.vector_store:
            self.vector_store.save_local(path)
    
    def load_index(self, path="faiss_index"):
        """Load FAISS index from disk"""
        self.vector_store = FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)
        self._setup_qa_chain()

if __name__ == "__main__":
    # Test stub
    # Set AWS_PROFILE environment variable if needed
    try:
        rag = DocumentIntelligence()
        print("RAG Pipeline initialized successfully.")
    except Exception as e:
        print(f"Error initializing RAG: {e}")
        print("Ensure valid AWS credentials are configured.")

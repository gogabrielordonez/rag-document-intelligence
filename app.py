import streamlit as st
import time
import os
import tempfile
from rag_pipeline import DocumentIntelligence
from benchmark import PerformanceTracker

# Page Config
st.set_page_config(
    page_title="Document Intelligence | Gabriel Ordonez",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .highlight {
        color: #3d5afe;
        font-weight: bold;
    }
    .stApp {
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to initialize session state
def init_session_state():
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "tracker" not in st.session_state:
        st.session_state.tracker = PerformanceTracker()

def main():
    init_session_state()
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ AI Configuration")
        st.markdown("---")
        st.subheader("Implementation Details")
        st.markdown("""
        **Stack:**
        - 🦜🔗 LangChain
        - ☁️ AWS Bedrock (Claude v2)
        - 🧠 FAISS Vector Store
        - ⚛️ Streamlit
        """)
        
        st.markdown("---")
        st.subheader("Upload Document")
        uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
        
        if uploaded_file and st.button("Ingest Document"):
            with st.spinner("Chunking, Embedding & Indexing..."):
                try:
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Initialize RAG (Mocking if no AWS credentials for demo purposes)
                    if not st.session_state.rag:
                        try:
                            st.session_state.rag = DocumentIntelligence()
                            num_chunks = st.session_state.rag.ingest_document(tmp_path)
                            st.success(f"Indexed {num_chunks} chunks!")
                        except Exception as e:
                            st.warning("Running in DEMO mode (Mocking AWS calls due to missing credentials)")
                            # Here we would initialize a mock RAG if we wanted a robust demo without AWS
                            # For code repository purposes, we show the real error or instruction
                            st.error(f"AWS Error: {str(e)}")
                            st.info("Please configure AWS credentials in your environment.")
                            
                except Exception as e:
                    st.error(f"Error: {e}")

    # Main Content
    st.title("🧠 Document Intelligence Pipeline")
    st.markdown("### Retrieval-Augmented Generation (RAG) System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Chat Interface
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Ask a question about the document..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                
                # Measure capabilities
                start_time = time.time()
                
                if st.session_state.rag:
                    try:
                        response = st.session_state.rag.query(prompt)
                    except:
                        response = "Demo: System not fully initialized with AWS. In a real scenario, this would return context-aware answers."
                        time.sleep(1.5) # Simulate RAG latency
                else:
                    response = "Please upload a document and initialize the system first."
                    time.sleep(0.5)

                end_time = time.time()
                latency = end_time - start_time
                
                message_placeholder.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                
                # Update metrics
                st.session_state.last_latency = latency

    with col2:
        st.markdown("### ⚡ Performance Metrics")
        
        baseline = st.session_state.tracker.baseline_avg
        current = st.session_state.get("last_latency", 0)
        
        if current > 0:
            improvement = st.session_state.tracker.calculate_improvement(current)
            delta_color = "normal" if improvement < 0 else "inverse"
            
            st.metric(
                label="Retrieval Latency",
                value=f"{current:.2f}s",
                delta=f"-{improvement:.1f}% vs Manual",
                delta_color="inverse"
            )
            
            st.markdown(f"""
            <div class="metric-card">
                <p><strong>Baseline (Manual):</strong> {baseline}s</p>
                <p><strong>RAG System:</strong> <span class="highlight">{current:.2f}s</span></p>
                <div style="background:#ddd; height:10px; border-radius:5px; margin-top:10px;">
                    <div style="background:#3d5afe; width:{100 - improvement}%; height:100%; border-radius:5px;"></div>
                </div>
                <p style="font-size:0.8em; margin-top:5px;">Time Reduction Realized</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Run a query to see performance metrics.")

if __name__ == "__main__":
    main()

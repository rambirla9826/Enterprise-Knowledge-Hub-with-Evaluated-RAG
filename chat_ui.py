import streamlit as st
import requests

st.set_page_config(page_title="Enterprise AI Assistant", layout="wide")

st.title("Enterprise AI Knowledge Assistant")
st.markdown("Ask questions based on your private documents and view real-time hallucination metrics.")

# Define backend URL
BASE_URL = "http://127.0.0.1:8000"

# --- SIDEBAR: FILE UPLOAD ---
with st.sidebar:
    st.header("📄 Upload Documents")
    st.write("Drag and drop a PDF or CSV to add it to the knowledge base.")
    
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "csv"], label_visibility="hidden")
    department = st.text_input("Department Tag (Optional)", value="General")
    
    if st.button("Upload to Knowledge Base"):
        if uploaded_file is not None:
            with st.spinner("Processing and vectorizing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {"department": department}
                
                try:
                    response = requests.post(f"{BASE_URL}/upload", files=files, data=data)
                    if response.status_code == 200 and "error" not in response.json():
                        st.success(response.json().get("message", "Upload successful!"))
                    else:
                        st.error("Upload failed. Make sure FastAPI backend is running!")
                except Exception as e:
                    st.error(f"Error connecting to backend: {str(e)}")
        else:
            st.warning("Please select a file first.")

# --- MAIN SCREEN: TABS ---
tab1, tab2 = st.tabs(["💬 Chat Interface", "📊 Evaluation Dashboard"])

# --- TAB 1: CHAT INTERFACE ---
with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Searching documents..."):
            try:
                # Included the department from the sidebar to ensure filtering works correctly
                res = requests.post(f"{BASE_URL}/ask", json={"query": prompt, "department": department})
                data = res.json()
                
                answer = data.get("answer", "No answer found.")
                log_id = data.get("log_id")
                
                # Save the latest log_id to session state so Tab 2 can auto-populate
                if log_id:
                    st.session_state.latest_log_id = log_id
                    
            except Exception as e:
                answer = "Error connecting to backend. Please ensure Uvicorn is running on port 8080."

        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

# --- TAB 2: EVALUATION DASHBOARD ---
with tab2:
    st.header("Real-Time Ragas Evaluation")
    st.write("View the faithfulness and hallucination metrics calculated by the background evaluation engine.")
    
    # Retrieve the specific log ID to check (defaults to the last asked question)
    log_to_check = st.number_input("Enter Log ID to evaluate:", 
                                   value=st.session_state.get("latest_log_id", 1), 
                                   step=1)
    
    if st.button("Fetch Metrics"):
        with st.spinner("Retrieving metrics from Neon PostgreSQL..."):
            try:
                log_res = requests.get(f"{BASE_URL}/logs/{log_to_check}")
                
                if log_res.status_code == 200:
                    log_data = log_res.json()
                    
                    if log_data.get("status") == "Pending Background Evaluation":
                        st.info("Metrics are currently processing in the background. Please try again in a few moments.")
                    else:
                        st.success("Evaluation Metrics Retrieved Successfully!")
                        
                        # Display Metrics
                        col1, col2 = st.columns(2)
                        
                        faith_score = log_data.get('faithfulness_score') or 0
                        col1.metric(label="Faithfulness (Groundedness)", 
                                    value=f"{faith_score * 100:.1f}%", 
                                    delta="High Accuracy" if faith_score > 0.8 else "Hallucination Risk",
                                    delta_color="normal" if faith_score > 0.8 else "inverse")
                        
                        relevancy_score = log_data.get('answer_relevancy_score') or 0
                        col2.metric(label="Answer Relevancy", 
                                    value=f"{relevancy_score * 100:.1f}%",
                                    delta="On Topic" if relevancy_score > 0.8 else "Off Topic",
                                    delta_color="normal" if relevancy_score > 0.8 else "inverse")
                        
                        st.divider()
                        st.subheader("Query Context")
                        st.write(f"**Question:** {log_data.get('query')}")
                        st.write(f"**LLM Answer:** {log_data.get('answer')}")
                        
                else:
                    st.error(f"Could not find logs for ID {log_to_check}. Ensure the query was logged successfully.")
            except Exception as e:
                st.error(f"Error connecting to DB lookup: {e}")
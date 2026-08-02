import streamlit as st
import requests

st.set_page_config(page_title="Enterprise AI Assistant", layout="wide")

st.title("Enterprise AI Knowledge Assistant")
st.markdown("Ask questions based on your private documents.")

# --- SIDEBAR: FILE UPLOAD ---
with st.sidebar:
    st.header("📄 Upload Documents")
    st.write("Drag and drop a PDF or CSV to add it to the knowledge base.")
    
    uploaded_file = st.file_uploader("", type=["pdf", "csv"])
    department = st.text_input("Department Tag (Optional)", value="General")
    
    if st.button("Upload to Knowledge Base"):
        if uploaded_file is not None:
            with st.spinner("Processing and vectorizing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {"department": department}
                
                try:
                    response = requests.post("http://127.0.0.1:8000/upload", files=files, data=data)
                    if response.status_code == 200 and "error" not in response.json():
                        st.success(response.json()["message"])
                    else:
                        st.error("Upload failed. Make sure FastAPI backend is running!")
                except Exception as e:
                    st.error(f"Error connecting to backend: {str(e)}")
        else:
            st.warning("Please select a file first.")

# --- MAIN SCREEN: CHAT INTERFACE ---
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
            res = requests.post("http://127.0.0.1:8000/ask", json={"query": prompt})
            answer = res.json().get("answer", "No answer found.")
        except:
            answer = "Error connecting to backend. Please ensure Uvicorn is running on port 8000."

    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
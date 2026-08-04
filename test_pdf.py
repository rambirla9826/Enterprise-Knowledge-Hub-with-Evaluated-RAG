import pypdf

# Updated with your specific file path
file_path = r"C:\Users\dell\Downloads\Fake_HR_Policies_Sample.pdf"

try:
    reader = pypdf.PdfReader(file_path)
    text = reader.pages[0].extract_text()
    
    print("--- EXTRACTED TEXT ---")
    print(text)
    print("----------------------")
    
    if not text.strip():
        print("WARNING: pypdf extracted nothing! The document appears blank to the AI.")
except Exception as e:
    print(f"Error reading PDF: {e}")
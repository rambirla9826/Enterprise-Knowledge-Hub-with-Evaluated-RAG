import os

# Define folders and placeholder files to generate
structure = {
    "app": [
        "__init__.py",
        "core/__init__.py",
        "core/config.py",
        "core/qdrant.py",
        "api/__init__.py",
        "api/ingestion.py",
        "api/query.py",
        "api/evaluation.py",
        "services/__init__.py",
        "services/document_loader.py",
        "services/hybrid_search.py",
        "services/reranker.py",
        "services/evaluator.py",
        "models/__init__.py",
        "models/schemas.py",
    ],
    "../frontend/src": [
        "components/ChatWindow.tsx",
        "components/FileUploader.tsx",
        "components/EvaluationCard.tsx",
        "components/SourceCitation.tsx",
        "lib/api.ts",
        "types/index.ts",
    ]
}

def create_structure():
    for base_path, files in structure.items():
        for relative_file_path in files:
            full_path = os.path.join(base_path, relative_file_path)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            
            # Create empty file if it doesn't exist
            if not os.path.exists(full_path):
                with open(full_path, "w", encoding="utf-8") as f:
                    pass
                print(f"Created file: {full_path}")
            else:
                print(f"Already exists: {full_path}")

if __name__ == "__main__":
    print("🚀 Building project directory structure...\n")
    create_structure()
    print("\n✅ Structure created successfully!")
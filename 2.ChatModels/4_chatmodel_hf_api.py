from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os

# Make sure your Hugging Face token is set
# Either export as env variable: set HF_API_TOKEN=your_token
# Or directly in code:
os.environ["HUGGINGFACEHUB_API_TOKEN"] = ""

# Step 1: Create HuggingFaceEndpoint LLM
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.7,
    max_new_tokens=256,
)

# Step 2: Wrap with ChatHuggingFace
chat_model = ChatHuggingFace(llm=llm)

# Step 3: Use
result = chat_model.invoke("What is the capital of India?")
print(result.content)

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os
load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

model1 = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite", 
    temperature=1.0,
    max_retries=2,
    google_api_key=google_api_key
)

model2 = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model2 | parser

# Run it
result = chain.invoke({"question": "What is the capital of Australia?"})
print(result)
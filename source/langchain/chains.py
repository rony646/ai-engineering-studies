from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()


prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")

model = ChatOpenAI(model="gpt-4o-mini")

chain = prompt | model | StrOutputParser()

result = chain.invoke({"topic": "dogs"})

print("Result:", result)
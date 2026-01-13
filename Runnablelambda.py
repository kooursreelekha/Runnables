from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda

chat=HuggingFaceEndpoint(
       repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
       task="text-generation",
       max_new_tokens=512,
       temperature=0.7,
       huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

model=ChatHuggingFace(llm=chat)

prompt=PromptTemplate(
    template = "generate a joke on this {topic}",
    input_variables=["topic"]
)

parser=StrOutputParser()

joke_genarator= prompt | model | parser



def word_len(text):
    return len(text.split())

parallel_chain=RunnableParallel({
    "joke":RunnablePassthrough(),
    "length":RunnableLambda(word_len)
})

final_chain= joke_genarator | parallel_chain

response=final_chain.invoke({"topic":"AI"})

print(response)
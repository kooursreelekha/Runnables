from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough

chat=HuggingFaceEndpoint(
       repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
       task="text-generation",
       max_new_tokens=512,
       temperature=0.7,
       huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

model=ChatHuggingFace(llm=chat)

prompt=PromptTemplate(
    template="genarate a joke on {topic}",
    input_variables=["topic"]
)

prompt2=PromptTemplate(
    template="give explanation of this joke {text}",
    input_variables=["text"]
)


parser=StrOutputParser()


joke_chain= prompt | model | parser

response=joke_chain.invoke({"topic":"AI"})

# print(response)

parallel_chain=RunnableParallel({
    
    "joke":RunnablePassthrough(),
    "explanation": prompt2 | model | parser
}   
)

result =parallel_chain.invoke({"text":response})

print(result)
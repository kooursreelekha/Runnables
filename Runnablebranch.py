from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch

chat=HuggingFaceEndpoint(
       repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
       task="text-generation",
       max_new_tokens=512,
       temperature=0.7,
       huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

model=ChatHuggingFace(llm=chat)

prompt=PromptTemplate(
    template = "generate a report on this {topic}",
    input_variables=["topic"]
)

prompt2=PromptTemplate(
    template = "generate a summary on this {text}",
    input_variables=["text"]
)

parser=StrOutputParser()

report_chain= prompt | model | parser

branch_chain = RunnableBranch(
    (lambda x:len(x.split())>500, prompt2 | model | parser),
    RunnablePassthrough()
)

final_chain= report_chain | branch_chain 

response=final_chain.invoke({"topic" : "AI"})

print(response)
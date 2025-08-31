from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
model = OllamaLLM(model="llama3.2")


template = """
you are an expert in answerign questions about the stock market data 
here are the details : {reviews}
here is the anser to the question : {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model
while True:
    print("\n\n--------------------")
    question = input("Ask your question (type 'q' to quit): ")
    print("\n\n")
    if question == "q":
        break
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)
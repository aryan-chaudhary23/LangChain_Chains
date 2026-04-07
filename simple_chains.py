from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = OllamaLLM(
    model="llama3",      
    temperature=0.7
)

prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

chain = prompt | llm | parser
result = chain.invoke({'topic':'space exploration'})
print(result)
chain.get_graph().print_ascii() #used for visualization of the chain structure not working here due to missing graphviz library, you can install it using pip install graphviz and also make sure to have graphviz installed in your system.


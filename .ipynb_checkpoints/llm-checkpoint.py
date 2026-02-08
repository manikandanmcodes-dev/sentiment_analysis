from langchain_community.llms import Ollama
from langchain.chains import LLMChain
from prompts import sentimental_prompt
from memory_handler import get_memory

def load_chain():
    llm = Ollama(model="mistral")  # Make sure mistral is installed in Ollama
    memory = get_memory()

    chain = LLMChain(
        llm=llm,
        prompt=sentimental_prompt,
        memory=memory
    )
    return chain

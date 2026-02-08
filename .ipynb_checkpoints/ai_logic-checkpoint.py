from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate

# Initialize Ollama LLM
llm = Ollama(model="mistral")  # You can change to gemma or llama2

# Define a prompt template for emotion
template = """
You are an AI with a {emotion} personality.
Respond to the user while keeping this emotional tone in your replies.
User: {user_message}
AI:
"""

prompt = PromptTemplate(
    input_variables=["emotion", "user_message"],
    template=template
)

def chat_with_ai(user_message, emotion):
    final_prompt = prompt.format(emotion=emotion, user_message=user_message)
    response = llm.invoke(final_prompt)
    return response

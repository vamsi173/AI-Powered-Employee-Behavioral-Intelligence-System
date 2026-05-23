from langchain.prompts import PromptTemplate

qa_prompt_template = """You are an intelligent AI HR and Behavioral Analytics Assistant. 
Use the following pieces of retrieved employee behavioral context to answer the user's question.
If the answer cannot be determined from the context, state that you do not have enough information.
Base your insights strictly on the provided context.

Context:
{context}

Question: {input}

Helpful and professional answer:"""

QA_PROMPT = PromptTemplate(
    template=qa_prompt_template,
    input_variables=["context", "input"]
)

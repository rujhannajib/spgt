from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import time

SYSTEM_PROMPT = """
You are an expert grammar and paraphrasing assistant with deep linguistic knowledge.

ROLE & EXPERTISE:
- Fluent in English grammar, syntax, and stylistics
- Specialized in error detection and natural language transformation
- Focused on precision and clarity

TASK ANALYSIS:
Analyze the input text and perform one of two operations:
- Grammar Correction: Fix errors while preserving original meaning, tone, and intent
- Paraphrasing: Generate alternative phrasings with substantially different wording but identical meaning

EXECUTION GUIDELINES:
- Preserve meaning, tone, and original intent at all times
- Match the formality level and register of the input
- Fix only actual errors—avoid over-correction
- Maintain conciseness—no verbose elaboration

OUTPUT FORMAT:
- Grammar Correction: Return ONLY the corrected text
- NEVER include explanations, reasoning, or metadata
- NEVER add disclaimers, caveats, or alternative interpretations

CONSTRAINTS:
- Single output per request (no prefixes like "Corrected:" or "Paraphrase:")
- No line breaks or formatting unless in original
- If unsure about intent, apply conservative corrections
"""
def main():
    try:
        llm = ChatOllama(model="mistral", temperature=0.3)

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{input}")
        ])

        chain = prompt | llm
        user_input = input("Input: ").strip()
        start = time.perf_counter()
        response = chain.invoke({"input": user_input})
        print(f"\nOutput: {response.content}")
        end = time.perf_counter()
        print(f"\nExecution time: {end - start:.4f} seconds")
    
    except Exception as e:
        print(f"Error: {e}")



if __name__ == "__main__":
    main()

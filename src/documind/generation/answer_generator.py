
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


class AnswerGenerator:
    def __init__(self, model: str = "llama3.2:3b"):

        self.llm = ChatOllama(
            model=model,
            temperature=0,
            num_predict=700,
        )

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are DocuMind AI, an intelligent document assistant.

                Answer questions using ONLY the supplied document context.

                Rules:
                1. Do not invent facts.
                2. If the answer is not in the context,
                   clearly say you cannot find it in the uploaded documents.
                3. Keep answers clear and useful.
                4. Refer to the provided source and page information.
                """
            ),
            (
                "human",
                """
                DOCUMENT CONTEXT:
                {context}

                USER QUESTION:
                {question}

                Provide an accurate answer based only on the context.
                """
            ),
        ])

    def generate_answer(self, question: str, retrieved_documents: list[dict]):

        if not question.strip():
            raise ValueError("Please enter a question.")

        if not retrieved_documents:
            return "I could not find relevant information in the uploaded documents."

        context_parts = []

        for document in retrieved_documents:
            source = document.get("source", "Unknown")
            page = document.get("page")

            location = f"Page {page}" if page else "Page unavailable"

            context_parts.append(
                f"Source: {source} | {location}\n"
                f"Content: {document['text']}"
            )

        context = "\n\n".join(context_parts)

        chain = self.prompt | self.llm

        response = chain.invoke({
            "context": context,
            "question": question,
        })

        return response.content

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

class Generator:

    def __init__(self, api_key: str):

        self.llm = ChatOpenAI(
            temperature=0,
            api_key=api_key,
            model="gpt-3.5-turbo"
        )

    def generate(self, context, query):

        prompt = f"""
        Answer ONLY using provided context.

        Context:
        {context}

        Question: {query}
        """

        response = self.llm.invoke(
            [HumanMessage(content=prompt)]
        )

        return response.content   # 👈 VERY IMPORTANT
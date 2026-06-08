

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from vector_stores import VectorStoreService
from langchain_deepseek import ChatDeepSeek
from file_history_store import get_history
def print_(input:str):
    print(input)
    return input

class RagService(object):
    def __init__ (self):
        self.vector_store = VectorStoreService(DashScopeEmbeddings(model="text-embedding-v4"))

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system","以我提供的参考资料为主，简洁和专业的回答用户问题，参考资料:{context}。"),
                ("system","对话历史如下："),
                MessagesPlaceholder("history"),
                ("user","请回答用户提问:{input}")

            ]
            )

        self.chat_model =ChatDeepSeek(model="deepseek-chat")


        self.chain = self.__get_chain()

    def format_document(self,docs:list[Document]):
        if not docs:
            return "无参考资料"
        formatted_str = ""
        for doc in docs:
            formatted_str += f"文档数据:{doc.metadata} 文档内容:{doc.page_content}\n"
        return formatted_str


    def __get_chain(self):
        retriever = self.vector_store.get_retriever()
        def temp1(value)->str:
            return value['input']
        def temp2(value):
            new_value = {}
            new_value['input'] = value['input']['input']
            new_value['context'] = value['context']
            new_value['history'] = value['input']['history']

            return new_value
        chain = (
            {
                "input":RunnablePassthrough(),
                "context":RunnableLambda(temp1) | retriever | self.format_document

            } | RunnableLambda(temp2) | self.prompt_template | print_ |self.chat_model | StrOutputParser()

        )
        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history"
        )
        return conversation_chain

if __name__ == "__main__":
    session_config = {
        "configurable":{
            "session_id":"peng",
        }
    }

    rag = RagService()
    print(rag.chain.invoke({"input":"身高179该穿什么码数的衣服"}, session_config))



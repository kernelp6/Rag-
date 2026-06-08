import config_data as config
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings


class VectorStoreService(object):
    def __init__(self,embedding):

        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name =config.collection_name,
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory = "./chroma_db"
        )
    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k":1})



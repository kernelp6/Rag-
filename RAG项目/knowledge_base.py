import os
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime
from langchain_community.embeddings import DashScopeEmbeddings

def check_md5(md5_str: str):
    """检查MD5是否被处理过"""
    if not os.path.exists(config.md5_path):
        open(config.md5_path, 'w', encoding='utf-8').close()
        return False
    else :
        with open(config.md5_path, 'r', encoding='utf-8') as f:
            md5_list = f.readlines()
            for md5 in md5_list:
                if md5_str == md5.strip():
                    return True
            return False

def save_md5(md5_str: str):
    """保存MD5"""
    with open(config.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + '\n')

def get_string_md5(string: str):
    """获取字符串的MD5"""
    m = hashlib.md5()
    m.update(string.encode('utf-8'))
    return m.hexdigest()

class knowledgeBaseService(object):

    def __init__(self):
        os.makedirs("./chroma_db",exist_ok=True)
        self.chroma = Chroma(
            collection_name =config.collection_name,
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory = "./chroma_db"
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,  # 分割后的文本长度
            chunk_overlap=config.chunk_overlap,  # 连续文本长度
            separators=config.separators,  # 自然段落划分长度
            length_function=len,  # 使用Python自动分割长度
        )

    def upload_by_str(self,data:str,filename):
        md5_str = get_string_md5(data)
        if check_md5(md5_str):
            return "已存在跳过"
        if len(data) > 100:
            text_splits : list[str] = self.splitter.split_text(data)
        else :
            text_splits = [data]

        metadata = {
            "source":filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator":"peng"
        }
        self.chroma.add_texts(
            text_splits,
            metadatas=[metadata] * len(text_splits),
        )
        save_md5(md5_str)
        return "成功加入向量库"






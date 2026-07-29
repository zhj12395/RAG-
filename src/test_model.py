import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from sentence_transformers import SentenceTransformer

print("正在加载模型...")
try:
    model = SentenceTransformer('BAAI/bge-large-zh-v1.5')
    print("模型加载成功！")
    print(f"嵌入维度: {model.get_sentence_embedding_dimension()}")
except Exception as e:
    print(f"加载失败: {e}")
    print("尝试使用小模型...")
    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("小模型加载成功！")
    except Exception as e2:
        print(f"小模型也失败: {e2}")

from docx import Document
from sentence_transformers import SentenceTransformer
from embeddings import Embeddings
from vector_db import VectorDatabase
import pandas as pd
import openai
from rerank import Reranker
from pymongo import MongoClient

# Q6V8Zfk8bb79m7u1
doc = Document("./data/CLB_PROPTIT.docx")

# Sửa chỗ FIX_ME để dùng DB mà các em muốn hoặc các em có thể tự sửa code trong lớp VectorDatabase để dùng các DB khác

vector_db = VectorDatabase(db_type="mongodb") # baseline model: "mongodb"

# Sửa chỗ FIX_ME để dùng embedding model mà các em muốn, hoặc các em có tự thêm embedding model trong lớp Embeddings

model_path = './best_model' 

try:
    model = SentenceTransformer(model_path)
    print("Tải mô hình thành công!")
except Exception as e:
    print(f"Chi tiết lỗi: {e}")
    exit()
embedding = Embeddings(model_name= model_path, type= "sentence_transformers") # baseline model: "text-embedding-3-large", "openai"



# TODO: Embedding từng document trong file CLB_PROPTIT.docx và lưu vào DB. 
# Code dưới là sử dụng mongodb, các em có thể tự sửa lại cho phù hợp với DB mà mình đang dùng
#--------------------Code Lưu Embedding Document vào DB--------------------------
cnt = 1
if vector_db.count_documents("information") == 0:
    for para in doc.paragraphs:
        if para.text.strip():
            embedding_vector = embedding.encode(para.text).tolist()
            # Lưu vào cơ sở dữ liệu
            vector_db.insert_document(
                collection_name="information",
                document={
                    "title": f"Document {cnt}",
                    "information": para.text,
                    "embedding": embedding_vector
                }
            )
            cnt += 1
else:
    print("Documents already exist in the database. Skipping insertion.")

#------------------------------------------------------------------------------------

# 145

query = "Anh chị có thể chia sẻ 1 chút về những anh chị cựu thành viên CLB được không"
user_embedding = embedding.encode(query).tolist()
results = vector_db.query("information", user_embedding, limit=10)
rerank_model = Reranker()
reranked_passages = rerank_model.rerank(user_embedding, results, top_k=5)
passages = [result["information"] for result in reranked_passages]
doc = [result["title"].split(" ")[-1] for result in reranked_passages]

for passage in passages:
    print("-----"*20)
    print(doc)
    print("-----"*20)
    print(passage)

# from test_rewrite import hit_k
# hit_k_value = hit_k("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db,k=3)
# print(f"hit@k: {hit_k_value:.4f}")

# Các em có thể import từng hàm một để check kết quả, trick là nên chạy trên data nhỏ thôi để xem hàm có chạy đúng hay ko rồi mới chạy trên toàn bộ data

# from metrics_rag import calculate_metrics_retrieval, calculate_metrics_llm_answer
# from metrics_rag import hit_k, recall_k, precision_k, f1_k, map_k, mrr_k, ndcg_k, context_precision_k, context_recall_k, context_entities_recall_k

# top_k = 3
# hit_k_value = hit_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)
# recall_k_value = recall_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)
# precision_k_value = precision_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)   
# map_k_value = map_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)
# mrr_k_value = mrr_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)
# ndcg_k_value = ndcg_k("./data/CLB_PROPTIT.csv", "./data/train_data_proptit.xlsx", embedding, vector_db,k = top_k)
# print(f"hit@{top_k}: {hit_k_value:.4f}")
# print(f"recall@{top_k}: {recall_k_value:.4f}")
# print(f"precision@{top_k}: {precision_k_value:.4f}")
# print(f"map@{top_k}: {map_k_value:.4f}")
# print(f"mrr@{top_k}: {mrr_k_value:.4f}")
# print(f"ndcg@{top_k}: {ndcg_k_value:.4f}")

# context_entities_recall_k_value = context_entities_recall_k("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db, k=7)
# context_recall_k_value = context_recall_k("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db, k=7)
# context_precision_k_value = context_precision_k("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db, k=7)
# print(f"context_precision@k: {context_precision_k_value:.4f}")
# print(f"context_recall@k: {context_recall_k_value:.4f}")
# print(f"context_entities_recall@k: {context_entities_recall_k_value:.4f}")
# df_retrieval_metrics = calculate_metrics_retrieval("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db, True) # đặt là True nếu là tập train, False là tập test
# df_llm_metrics = calculate_metrics_llm_answer("CLB_PROPTIT.csv", "train_data_proptit.xlsx", embedding, vector_db, True) # đặt là True nếu là tập train, False là tập test
# print(df_retrieval_metrics.head())
# print(df_llm_metrics.head())

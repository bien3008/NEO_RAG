# 🚀 NeoRAG Cup 2025



![alt text](./images/kientruc.png)
 
## 🏛️ Kiến trúc hệ thống NeoRAG-Cup-2025

NeoRAG là hệ thống RAG (Retrieval-Augmented Generation) được tối ưu hóa đặc biệt cho domain câu lạc bộ lập trình ProPTIT. Hệ thống kết hợp nhiều kỹ thuật tiên tiến:
 
### 1. Các thành phần chính

* **Rewrite Query Module**: Mở rộng câu truy vấn bằng 2 kỹ thuật chính để tăng độ chính xác khi tìm kiếm.
* **ProPTIT-Optimized Embedding & Reranking**: Sử dụng 2 mô hình đã được fine-tune riêng cho domain của CLB ProPTIT.
* **Optimized LLM Generation**: Tích hợp hạ tầng NVIDIA với hệ thống Prompts được tối ưu hóa sâu cho dữ liệu ProPTIT.

---

### 🚀 Kỹ thuật Rewrite Query 

Hệ thống sử dụng NVIDIA API để viết lại câu hỏi  thông qua các kỹ thuật:

* **Synonym Expansion**: Mở rộng với các từ đồng nghĩa và cách diễn đạt khác dựa trên bộ từ khóa chuyên biệt (domain-specific keywords).
* **Contextualize Query**: Mở rộng dựa trên lịch sử trò chuyện của người dùng.
---
### 🛠️ Pipeline

| Bước | Thành phần | Chi tiết kỹ thuật |
| --- | --- | --- |
| **1** | **Embedding** | Sử dụng module embeddings. Dựa trên model bkai-foundation-models/vietnamese-bi-encoder (Hugging Face) đã được fine-tune. |
| **2** | **Vector Database** | Lưu trữ và quản lý vector tại MongoDB. Truy xuất qua module vector_db.py. |
| **3** | **Retrieval** | Trích xuất Top-K ngữ cảnh (context) có độ tương đồng cao nhất từ cơ sở dữ liệu. |
| **4** | **Reranking** | Tái sắp xếp kết quả để đảm bảo thông tin phù hợp nhất nằm ở đầu danh sách. |
| **5** | **LLM Generation** | Sử dụng model của NVIDIA để tổng hợp câu trả lời cuối cùng dựa trên context. |
| **6** | **Evaluation** | Kiểm soát chất lượng và đo lường hiệu năng thông qua module metrics_rag.py. |

---

 
### 1. Retrieval Metrics - Train Data (100 queries)

| Metric | k=3 | k=5 | k=7 |
| --- | --- | --- | --- |
| **Hit@k** | 0.4600 | 0.5000 | 0.5200 |
| **Recall@k** | 0.2200 | 0.2683 | 0.3017 |
| **Precision@k** | 0.2778 | 0.2400 | 0.1857 |
| **F1@k** | 0.2455* | 0.2534 | 0.2299 |
| **MAP@k** | 0.2983 | 0.3482 | 0.3572 |
| **MRR@k** | 0.2983 | 0.3507 | 0.3612 |
| **NDCG@k** | 0.3039 | 0.3591 | 0.3754 |
| **Context Precision@k** | 0.3233 | 0.2920 | 0.3057 |
| **Context Recall@k** | 0.5300 | 0.2660 | 0.2400 |
| **Context Entities Recall@k** | 0.1500 | 0.1517 | 0.1427 |
  

### 1. Retrieval Metrics - Test Data
| Metric | k=3 | k=5 | k=7 |
| --- | --- | --- |  --- |
| **Hit@k** | 0.73 | 0.83 |  0.8 | 
| **Recall@k** | 0.50 | 0.64 |  0.68 |
| **Precision@k** | 0.27| 0.24 |  0.20 |
| **F1@k** | 0.35 | 0.35 |  0.29 |
| **MAP@k** | 0.70 | 0.69 |  0.70 |
| **MRR@k** | 0.71 | 0.72 |  0.72 |
| **NDCG@k** | 0.71 | 0.74 |  0.74 |
 
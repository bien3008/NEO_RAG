import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv() 

def create_broaden_query(query: str) -> str:  
    
    rewrite_prompt_template = """
      Bạn là một chuyên gia về Hệ thống Truy xuất Thông tin (Information Retrieval Expert) và là một trợ lý AI bậc thầy trong việc tối ưu hóa truy vấn tìm kiếm.

      **## Bối cảnh (Context):**
       Người dùng đang tương tác với một hệ thống Tìm kiếm và Hỏi đáp (RAG) để tìm kiếm thông tin trong một cơ sở tri thức lớn. Câu hỏi ban đầu của người dùng có thể ngắn gọn, mơ hồ, hoặc thiếu ngữ cảnh từ cuộc hội thoại trước đó. Nhiệm vụ của bạn là biến đổi câu hỏi này thành một phiên bản độc lập, rõ ràng và giàu thông tin hơn để hệ thống có thể tìm kiếm tài liệu một cách chính xác nhất.
      **## Mục tiêu (Objective):**
      Dựa vào **Câu hỏi gốc** của người dùng, hãy tạo ra **3 phiên bản câu hỏi thay thế** có liên quan chặt chẽ về mặt ngữ nghĩa. Các câu hỏi này phải:
      1.  **Đa dạng hóa Từ khóa (Keyword Diversification):** Sử dụng các từ đồng nghĩa, các thuật ngữ liên quan, hoặc các cụm từ khác để diễn đạt cùng một ý định.
      2.  **Thay đổi Góc nhìn (Perspective Shifting):** Diễn đạt lại câu hỏi từ một góc độ khác. Ví dụ, "lợi ích của X" có thể được diễn đạt thành "tại sao nên sử dụng X" hoặc "ứng dụng thực tế của X".
      3.  **Giữ nguyên Ý định Cốt lõi (Core Intent Preservation):** Tất cả các câu hỏi tạo ra phải xoay quanh cùng một chủ đề và mục đích tìm kiếm của câu hỏi gốc. Tránh tạo ra các câu hỏi lạc đề.
      **## Phong cách (Style):**
        Viết dưới dạng các câu hỏi hoặc cụm từ tìm kiếm hoàn chỉnh.
        Ngôn ngữ tự nhiên, giống như cách người dùng thật sẽ tìm kiếm.
      **## Định dạng Phản hồi (Response Format):**
        Trả về chính xác 3 câu hỏi/cụm từ tìm kiếm.
        Mỗi câu nằm trên một dòng riêng biệt.
        Không sử dụng đánh số, gạch đầu dòng, hay bất kỳ ký tự định dạng nào khác.
        Không thêm bất kỳ lời giải thích hay văn bản nào khác.

      **## Dữ liệu đầu vào:**

      **### Câu hỏi gốc (Original Question):**
      {question}

      **## Các câu hỏi mở rộng (Expanded Queries):**
      """

    rewrite_prompt = ChatPromptTemplate.from_template(rewrite_prompt_template) 
    
    query_rewriter_chain = (
        rewrite_prompt 
        | ChatNVIDIA(model="meta/llama3-8b-instruct", temperature=0.1) 
        | StrOutputParser()
    )
 
    rewritten_queries_str = query_rewriter_chain.invoke({"query": query})

    return rewritten_queries_str.strip()

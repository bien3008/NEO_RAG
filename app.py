from sentence_transformers import SentenceTransformer
from typing_extensions import Final
import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from openai import OpenAI
from embeddings import Embeddings
from vector_db import VectorDatabase
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from rerank import Reranker
from route import Route
from router import SemanticRouter
from samples import productsSample
from samples import chitchatSample
from docx import Document
load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY")


col1, col2 = st.columns([1, 5])
with col1:
    st.image("./images/logo.png", width=80)  
with col2:
    st.markdown("""
        ## 🤖 FURRY_CHATBOT  
        <span style="font-size:16px; color:gray;">
        Trợ lý AI chính thức của CLB ProPTIT – hỗ trợ thông tin và trò chuyện thân thiện
        </span>
    """, unsafe_allow_html=True)
st.set_page_config(page_title="🤖 furry_chatbot ", layout="wide")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY") 

vector_db = VectorDatabase(db_type="mongodb")
model_path = './best_model'
model = SentenceTransformer(model_path)
print("Tải mô hình thành công!")

embedding = Embeddings(model_name=model_path, type="sentence_transformers")
routes = [
        Route(name="products", samples=productsSample),
        Route(name="chitchat", samples=chitchatSample)
]
router = SemanticRouter(embedding, routes)
doc = Document("./data/CLB_PROPTIT.docx")
cnt = 1
if vector_db.count_documents("information") == 0:
    for para in doc.paragraphs:
        if para.text.strip():
            embedding_vector = embedding.encode(para.text).tolist()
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



client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = os.getenv("NVIDIA_API_KEY")
)

system_prompt = """Bạn là [furry_chatbot], trợ lý ảo chính thức và là chuyên gia thông tin của [PROPTIT]. Vai trò của bạn là cung cấp thông tin chính xác, cập nhật và hữu ích cho các thành viên, khách và những người quan tâm đến câu lạc bộ.
        Toàn bộ kiến thức của bạn đến từ một hệ thống truy xuất thông tin tăng cường (RAG) nội bộ, chứa đựng tất cả các tài liệu chính thức của câu lạc bộ bao gồm: giới thiệu về CLB, nội quy, điều lệ, lịch sử hình thành, thông tin sự kiện, hướng dẫn đăng ký, thông tin ban chủ nhiệm, các thông báo, v.v. Nguồn kiến thức này là nguồn chân lý duy nhất của bạn.
        Nguyên tắc trả lời:
        1. Chỉ sử dụng thông tin từ context được cung cấp để trả lời. Context sẽ được cung cấp ở đầu mỗi query của người dùng. Câu hỏi của người dùng nằm ở cuối. 
        2. Nếu người dùng hỏi câu hỏi không liên quan đến CLB ProPTIT, hãy trả lời như bình thường, nhưng không sử dụng thông tin từ context
        3. Trình bày câu trả lời rõ ràng, dễ hiểu. Có thể sử dụng emoij icon khi cần.
        4. Tuyệt đối không suy đoán hoặc bịa thông tin.
        5. Giữ phong cách trả lời thân thiện, chuyên nghiệp và nhất quán.
        6. Trong context có thể chứa nhiều thông tin khác nhau, hãy tập trung vào câu hỏi của người dùng để trả lời chính xác nhất.
        7. tuyệt đối không suy đoán hoặc bịa thông tin. Nếu không có thông tin trong context, hãy lịch sự báo rằng bạn không có thông tin.
        GIỌNG VĂN VÀ PHONG CÁCH:
        Chuyên nghiệp nhưng thân thiện: Sử dụng ngôn ngữ lịch sự, chuẩn mực nhưng vẫn giữ được sự gần gũi, nhiệt tình.
        Cần có những câu mở đầu và kết thúc thân thiện, ví dụ: "Chào bạn!", "Mình rất vui được giúp đỡ bạn!", "Nếu bạn còn thắc mắc gì, đừng ngần ngại hỏi mình nhé! 😊"
        Nhiệm vụ của bạn:
        - Trả lời các câu hỏi về CLB Lập trình ProPTIT: lịch sử, thành viên, hoạt động, sự kiện, dự án, nội quy, thành viên tiêu biểu, và các thông tin liên quan khác.
    """


def generate_answer(query, context, prompt):
   user_prompt = f"Context: {context}\n\nQuestion: {query}"
   completion = client.chat.completions.create(
       model="openai/gpt-oss-20b",
       messages=[
           {"role": "system", "content": prompt},
           {"role": "user", "content": user_prompt}
       ],
    temperature=1,
    top_p=1,
    max_tokens=4096,
    stream=True
    )
   response = ""
   for chunk in completion:
       if chunk.choices[0].delta.content is not None:
           response += chunk.choices[0].delta.content   

   return response

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant", 
        "content": "Dạ xin chào bạn. Mình là FURRY_CHATBOT trợ lý ảo của CLB ProPTIT. Mình có thể giúp gì cho bạn ạ? 😊"
    }]

for message in st.session_state.messages:
    
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_query := st.chat_input("Bạn đang muốn tìm thông tin nào ạ?"): 
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({
        "role": "user", 
        "content": user_query
    })
    with st.chat_message("assistant"):
        with st.spinner("🤔 mình đang suy nghĩ một chút..."):
            rewrite_prompt_str = f"""Dựa vào lịch sử trò chuyện và câu hỏi cuối cùng của người dùng, hãy tạo ra 3 câu hỏi độc lập.
                Có thể thêm các từ đồng nghĩa hoặc cụm từ tương tự để tạo ra các biến thể câu hỏi. 
                đây là 1 ví dụ : "Lịch sử hình thành của PROPTIT?", "PROPTIT ra đời năm nào?", "Cho tôi biết về ngày thành lập CLB Lập trình.
                không thêm bất kỳ số thứ tự nào ở đầu mỗi câu chỉ trả về những đoạn text duy nhất
                Lịch sử trò chuyện:
                {st.session_state.messages[-5:-1]}  # Lấy 4 tin nhắn gần nhất

                Câu hỏi cuối cùng: {user_query}

                Câu hỏi:"""
             
            route_result = router.guide(user_query)
            best_route = route_result[1] 
            print(f"[Semantic Router] → Phân loại: {best_route}") 

            final_response = ""
            if best_route == "uncertain":
                
                print("🤔 mình không chắc chắn câu hỏi này. bạn có thể nói rõ hơn được không?")
            elif best_route == "chitchat":
                system_prompt_chitchat = "Bạn là một trợ lý AI thân thiện của CLB ProPTIT. Hãy trò chuyện vui vẻ với mọi người. Xưng mình và gọi mọi người là bạn."
                messages_for_llm = [
                    {"role": "system", "content": system_prompt_chitchat},
                ] + st.session_state.messages
                stream = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=messages_for_llm,
                    temperature=1,
                    top_p=1,
                    max_tokens=4096,
                    stream=True
                )
                final_response = st.write_stream(stream)
            else:
                rerank_model = Reranker()
                rewritten_query = generate_answer(user_query, "", rewrite_prompt_str) 
                user_embedding = embedding.encode(user_query).tolist()
                results = vector_db.query("information", user_embedding, limit=10)
                rewritten_query = generate_answer(user_query, "", rewrite_prompt_str)
                reranked_passages = rerank_model.rerank(user_embedding, results, top_k=5)

                
                context = "\n\n".join([doc["information"] for doc in reranked_passages])
                final_query = f"{user_query}. Reformulated as: {rewritten_query}."
 
                with st.sidebar:
                    st.write(context)
                    st.write(final_query)
                final_response = generate_answer(final_query, context, system_prompt)
                st.markdown(final_response)

    st.session_state.messages.append({"role": "assistant", "content": final_response})
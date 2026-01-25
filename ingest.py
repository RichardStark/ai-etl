# ingest.py
import os
import re
import requests
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pypdf

# --- 1. 环境配置 ---
env_path = Path(__file__).resolve().parent / ".env.local"
if not env_path.exists():
    env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path)

SUPABASE_URL = os.getenv("NEXT_PUBLIC_SUPABASE_URL")
SUPABASE_KEY = os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3") 

# 初始化客户端
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
ai_client = OpenAI(api_key=SILICONFLOW_API_KEY, base_url=SILICONFLOW_BASE_URL)

def clean_text(text: str) -> str:
    """
    清洗文本：
    1. 移除 HTML 注释 (包括跨行注释)
    2. 移除多余的空行
    """
    # 移除 HTML 注释：<!-- ... --> (支持跨行，非贪婪匹配)
    pattern = r"<!--.*?-->"
    text = re.sub(pattern, "", text, flags=re.DOTALL)
    
    # 可选：移除连续的3个以上换行符，变成2个，保持段落感但不过分松散
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

def get_embedding(text: str):
    """调用 SiliconFlow 生成向量"""
    try:
        # 移除换行符，减少向量噪音 (Embedding API 最佳实践)
        text = text.replace("\n", " ")
        response = ai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"❌ Embedding Error: {e}")
        return None

def fetch_url_via_jina(url: str):
    """使用 Jina Reader 抓取网页内容"""
    try:
        jina_url = f"https://r.jina.ai/{url}"
        response = requests.get(jina_url)
        response.raise_for_status()
        return response.text
    except Exception as e:
        raise Exception(f"Jina 抓取失败: {e}")

def parse_file_content(uploaded_file):
    """解析上传的文件 (支持 PDF 和 MD/TXT)"""
    content = ""
    if uploaded_file.name.endswith(".pdf"):
        pdf_reader = pypdf.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            content += page.extract_text() + "\n"
    else:
        # 默认当做文本处理
        content = uploaded_file.getvalue().decode("utf-8")
    return content

def process_and_ingest(content: str, source: str, chunk_size=800, chunk_overlap=100, progress_callback=None):
    """
    核心处理流程：清洗 -> 切分 -> 向量化 -> 入库
    """
    
    # 1. 【新增步骤】 清洗数据，移除注释
    cleaned_content = clean_text(content)
    
    print(f"🧹 清洗完成。原长度: {len(content)} -> 新长度: {len(cleaned_content)}")

    # 2. 切分
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", " ", ""]
    )
    chunks = splitter.split_text(cleaned_content)
    total_chunks = len(chunks)
    print(f"✂️ 切分完成: {total_chunks} 片段 (Source: {source})")

    success_count = 0
    
    # 3. 遍历处理
    for i, chunk_text in enumerate(chunks):
        vector = get_embedding(chunk_text)
        
        if vector:
            data = {
                "content": chunk_text,
                "metadata": {
                    "source": source,
                    "chunk_index": i,
                    "model": EMBEDDING_MODEL
                },
                "embedding": vector
            }
            
            try:
                # 写入 Supabase
                supabase.table("documents").insert(data).execute()
                success_count += 1
            except Exception as e:
                print(f"❌ DB Insert Error: {e}")
        
        # 回调更新进度
        if progress_callback:
            progress_callback((i + 1) / total_chunks)

    return total_chunks, success_count
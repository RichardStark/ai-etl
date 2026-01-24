import streamlit as st
import os
from pathlib import Path
import requests
from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 初始化配置
st.set_page_config(page_title="FSO 知识库后台", layout="wide")
st.title("📚 Full Stack Open AI - 知识库管理后台")

# 加载环境变量（使用绝对路径，避免运行目录不同导致找不到）
env_path = Path(__file__).resolve().parent / ".env.local"
load_dotenv(env_path)

# 读取环境变量
SUPABASE_URL = os.getenv("NEXT_PUBLIC_SUPABASE_URL")
SUPABASE_KEY = os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
SILCONFLOW_API_KEY = os.getenv("SILCONFLOW_API_KEY")
SILCONFLOW_API_URL = os.getenv("SILCONFLOW_API_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

# 检查环境配置
missing_vars = []
if not SUPABASE_URL:
    missing_vars.append("NEXT_PUBLIC_SUPABASE_URL")
if not SUPABASE_KEY:
    missing_vars.append("NEXT_PUBLIC_SUPABASE_ANON_KEY")
if not SILCONFLOW_API_KEY:
    missing_vars.append("SILCONFLOW_API_KEY")
if not SILCONFLOW_API_URL:
    missing_vars.append("SILCONFLOW_API_URL")
if not EMBEDDING_MODEL:
    missing_vars.append("EMBEDDING_MODEL")

if missing_vars:
    st.error(f"缺少环境变量: {', '.join(missing_vars)}。请检查 .env.local 文件。")
    st.stop()

# 初始化客户端 (加缓存避免每次刷新都重连)
@st.cache_resource
def init_clients():
    supabase: Client = create_client(
        SUPABASE_URL,
        SUPABASE_KEY
    )
    openai_client = OpenAI(
        api_key=SILCONFLOW_API_KEY,  # 建议放环境变量
        base_url=SILCONFLOW_API_URL  # 硅基流动的地址
    )
    return supabase, openai_client

supabase, openai_client = init_clients()

# --- 核心工具函数 ---

def get_embedding(text):
    """调用 OpenAI 生成向量"""
    text = text.replace("\n", " ")
    return openai_client.embeddings.create(input=[text], model=EMBEDDING_MODEL).data[0].embedding

def split_text(text, chunk_size=1000):
    """切片工具"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=200
    )
    return text_splitter.create_documents([text])

def save_to_supabase(chunks, source_url):
    """入库逻辑 (带进度条)"""
    progress_bar = st.progress(0)
    total = len(chunks)
    
    for i, chunk in enumerate(chunks):
        # 生成向量
        vector = get_embedding(chunk.page_content)
        
        data = {
            "content": chunk.page_content,
            "metadata": {"source": source_url, "chunk_index": i},
            "embedding": vector
        }
        
        # 写入 Supabase
        supabase.table("documents").insert(data).execute()
        
        # 更新进度
        progress = (i + 1) / total
        progress_bar.progress(progress)
        
    st.success(f"✅ 成功存入 {total} 个片段！")

# --- 界面逻辑 ---

# 创建两个选项卡
tab1, tab2 = st.tabs(["🌐 网页抓取 (URL)", "📄 文件上传 (Markdown)"])

# === Tab 1: 网页抓取模式 ===
with tab1:
    st.header("网页抓取模式")
    st.info("使用 Jina Reader 将网页转换为 Markdown，适合博客、文档页面。")
    
    target_url = st.text_input("输入目标网址", placeholder="https://fullstackopen.com/zh/part1/...")
    
    if st.button("开始抓取并入库", type="primary"):
        if not target_url:
            st.warning("请输入网址")
        else:
            with st.spinner("正在通过 Jina Reader 获取内容..."):
                try:
                    # 使用 Jina Reader (AI 友好的转换器)
                    jina_url = f"https://r.jina.ai/{target_url}"
                    response = requests.get(jina_url)
                    markdown_content = response.text
                    
                    # 预览抓取结果
                    with st.expander("预览抓取到的 Markdown 内容"):
                        st.text(markdown_content[:1000] + "...")
                    
                    st.write(f"获取成功，长度: {len(markdown_content)} 字符。正在切片...")
                    
                    # 切片
                    chunks = split_text(markdown_content)
                    st.write(f"共切分为 {len(chunks)} 个片段。开始生成向量并入库...")
                    
                    # 入库
                    save_to_supabase(chunks, target_url)
                    
                except Exception as e:
                    st.error(f"发生错误: {e}")

# === Tab 2: 直接上传模式 ===
with tab2:
    st.header("Markdown 源码上传")
    st.info("直接上传 FSO 仓库里的 .md 文件，保留最原始格式。")
    
    uploaded_files = st.file_uploader("选择 Markdown 文件 (支持多选)", type=['md'], accept_multiple_files=True)
    
    if uploaded_files and st.button("处理上传文件"):
        for uploaded_file in uploaded_files:
            with st.spinner(f"正在处理 {uploaded_file.name}..."):
                # 读取文件内容
                content = uploaded_file.read().decode("utf-8")
                
                # 构造一个伪造的 source url (用文件名代替)
                source_name = f"file://{uploaded_file.name}"
                
                # 切片
                chunks = split_text(content)
                
                # 入库
                save_to_supabase(chunks, source_name)
                
        st.balloons() # 撒花特效

# --- 侧边栏：查看数据库状态 ---
with st.sidebar:
    st.header("📊 数据库状态")
    if st.button("刷新统计"):
        res = supabase.table("documents").select("id", count="exact").execute()
        st.metric("当前知识片段总数", res.count)
    
    st.divider()
    st.caption("由 Streamlit & Supabase 驱动")
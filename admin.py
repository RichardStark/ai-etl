# admin.py
import streamlit as st
import os
from ingest import process_and_ingest, fetch_url_via_jina, parse_file_content, supabase

st.set_page_config(page_title="代码之后 - 知识库后台", layout="centered")

st.title("🧠 知识库 ETL 管理台")
st.caption("One Point No Panic Knowledge Base Admin")

# --- 侧边栏：状态监控 ---
with st.sidebar:
    st.header("数据库状态")
    if st.button("刷新统计"):
        try:
            # 获取总行数
            res = supabase.table("documents").select("id", count="exact").execute()
            st.metric("已收录知识片段", res.count)
            
            # 获取最近一条
            latest = supabase.table("documents").select("metadata").order("id", desc=True).limit(1).execute()
            if latest.data:
                meta = latest.data[0]['metadata']
                st.caption(f"最新更新: {meta.get('source', '未知')}")
        except Exception as e:
            st.error(f"连接失败: {e}")
    
    st.divider()
    model_name = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-m3')
    st.info(f"Embedding 模型:\n{model_name}")

# --- 主功能区 ---

tab1, tab2 = st.tabs(["📄 文件上传 (PDF/MD)", "🌐 网页抓取 (Jina)"])

# === Tab 1: 文件处理 ===
with tab1:
    st.subheader("上传本地文档")
    
    uploaded_files = st.file_uploader("支持 Markdown 或 PDF", type=['md', 'txt', 'pdf'], accept_multiple_files=True)
    
    # 高级参数设置
    with st.expander("⚙️ 切分参数设置"):
        chunk_size = st.slider("Chunk Size", 200, 2000, 800)
        chunk_overlap = st.slider("Overlap", 0, 500, 100)

    if uploaded_files and st.button("🚀 开始处理文件", type="primary"):
        progress_bar = st.progress(0, text="准备中...")
        
        for u_file in uploaded_files:
            try:
                # 1. 解析
                content = parse_file_content(u_file)
                st.toast(f"已读取: {u_file.name} ({len(content)} 字符)")
                
                # 2. 处理 (ingest.py 内部会自动清洗注释)
                total, success = process_and_ingest(
                    content, 
                    source=u_file.name, 
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    progress_callback=lambda p: progress_bar.progress(p, text=f"正在处理: {u_file.name}")
                )
                
                if success > 0:
                    st.success(f"✅ {u_file.name}: 成功入库 {success}/{total} 片段")
                else:
                    st.warning(f"⚠️ {u_file.name}: 处理完成但入库数为 0，请检查控制台日志。")
                
            except Exception as e:
                st.error(f"❌ 处理 {u_file.name} 失败: {e}")
        
        progress_bar.empty()

# === Tab 2: 网页抓取 ===
with tab2:
    st.subheader("抓取在线文档")
    url_input = st.text_input("输入目标网址 (如 FSO 课程页面)")
    
    if url_input and st.button("🕷️ 抓取并入库"):
        try:
            with st.status("正在抓取...", expanded=True) as status:
                # 1. 抓取
                status.write("正在调用 Jina Reader...")
                markdown_content = fetch_url_via_jina(url_input)
                status.write(f"抓取成功！长度: {len(markdown_content)} 字符")
                
                # 2. 处理
                progress_bar = st.progress(0)
                total, success = process_and_ingest(
                    markdown_content,
                    source=url_input,
                    progress_callback=lambda p: progress_bar.progress(p, text="正在清洗与向量化...")
                )
                
                status.update(label="处理完成", state="complete")
                st.success(f"✅ 成功入库 {success}/{total} 片段")
                
        except Exception as e:
            st.error(f"出错: {e}")
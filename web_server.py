import os
import uuid
import shutil
import logging
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# 导入 LangGraph 实例
from gragh_app import app 

# --- 1. 初始化与日志配置 ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ShoppingAgent")

server = FastAPI(title="Multi-modal Shopping Agent API")

# --- 2. 目录准备 ---
# 确保项目根目录下有 static 和 static/uploads 文件夹
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")

for d in [STATIC_DIR, UPLOAD_DIR]:
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

# --- 3. 中间件与静态文件挂载 ---
# 跨域配置：允许前端开发环境访问
server.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态资源：让浏览器能访问 http://localhost:8000/static/...
server.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# --- 4. 路由定义 ---

@server.get("/")
async def read_index():
    """访问根路径时返回前端页面"""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return {"error": "index.html not found in static folder. Please create it first."}
    return FileResponse(index_path)

@server.post("/api/v1/chat")
async def chat_endpoint(
    query: str = Form(""), 
    image: UploadFile = File(None)
):
    """
    核心聊天接口：接收文字和/或图片
    """
    try:
        image_path = None
        
        # 1. 如果有图片上传，保存到本地
        if image and image.filename:
            file_ext = os.path.splitext(image.filename)[1]
            file_name = f"{uuid.uuid4()}{file_ext}"
            image_path = os.path.join(UPLOAD_DIR, file_name)
            
            with open(image_path, "wb") as buffer:
                shutil.copyfileobj(image.file, buffer)
            
            # 转换为相对路径供前端展示（如果需要）或供本地逻辑读取
            logger.info(f"Image saved to: {image_path}")

        # 2. 构造 LangGraph 初始状态
        # 即使 query 为空也需要初始化字典
        initial_state = {
            "query": query,
            "image_path": image_path,
            "detected_slots": {},
            "search_results": {},
            "final_response": ""
        }

        # 3. 运行 LangGraph 工作流
        # invoke 会阻塞直到所有 Node 执行完毕
        final_state = app.invoke(initial_state)

        # 4. 解析结果并返回
        # 将 ChromaDB 的原始数据格式化为前端友好的列表
        raw_results = final_state.get("search_results", {})
        items = []
        if raw_results and "metadatas" in raw_results and len(raw_results["metadatas"]) > 0:
            metas = raw_results["metadatas"][0]
            dists = raw_results["distances"][0]
            for m, d in zip(metas, dists):
                # 计算相似度并放入字典
                item = m.copy()
                item["similarity"] = round(1 - d, 4)
                items.append(item)

        return {
            "code": 200,
            "data": {
                "answer": final_state.get("final_response", "未生成回复"),
                "slots": final_state.get("detected_slots", {}),
                "items": items
            }
        }

    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# --- 5. 启动入口 ---
if __name__ == "__main__":
    import uvicorn
    # 这里的 "web_server:server" 对应 文件名:FastAPI实例名
    uvicorn.run(server, host="0.0.0.0", port=8000)
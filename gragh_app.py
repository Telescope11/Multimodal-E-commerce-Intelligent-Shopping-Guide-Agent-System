import os
from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, END

# 1. 导入类
from final_assistant import MultimodalShoppingAssistant, build_search_text

# ==========================================
# 第一步：定义 Agent 状态 (State)
# ==========================================
class AgentState(TypedDict):
    query: str                  # 用户输入的文字
    image_path: Optional[str]   # 图片路径
    detected_slots: Dict        # 识图出来的属性
    search_results: List        # 搜索到的商品数据
    final_response: str         # AI 最终回复的话

# ==========================================
# 第二步：初始化底层服务 
# ==========================================
print("--- 正在初始化底层 AI 模型服务 ---")
service = MultimodalShoppingAssistant()

# ==========================================
# 第三步：定义节点 (Nodes)
# ==========================================

def image_node(state: AgentState):
    """视觉识别节点"""
    print("LOG: [Node] 正在执行图像分析...")
    # 调用你原本在 ImageCaptionAgent 里的逻辑
    slots = service.image_agent.describe(state["image_path"])
    return {"detected_slots": slots}

def search_node(state: AgentState):
    """搜索节点"""
    print("LOG: [Node] 正在检索商品库...")
    # 如果有识图属性优先用属性，否则用原始 query
    slots = state.get("detected_slots", {})
    search_text = build_search_text(slots, state["query"])
    
    # 调用你原本的 search_by_text 逻辑
    results = service.search_by_text(search_text)
    return {"search_results": results}

def responder_node(state: AgentState):
    """【店长节点】汇总所有信息，给出最终答复"""
    print("LOG: [Node] 正在生成完整导购报告...")
    
    results = state.get("search_results", {})
    slots = state.get("detected_slots", {})
    query = state.get("query", "")

    # 1. 整理识图结论
    caption_summary = ""
    if slots:
        caption_summary = f"👗 我为您识别到图片中的商品属性：颜色-{slots.get('color')}, 品类-{slots.get('category')}。\n"

    # 2. 展示搜索到的商品列表（视觉化展示）
    print("\n" + "="*20 + " 智能导购推荐清单 " + "="*20)
    
    item_count = 0
    if results and results.get("metadatas") and len(results["metadatas"][0]) > 0:
        metas = results["metadatas"][0]
        dists = results["distances"][0]
        item_count = len(metas)
        
        for i, (meta, dist) in enumerate(zip(metas, dists), 1):
            similarity = 1 - dist
            print(f"【推荐 {i}】{meta.get('title','未知商品')}")
            print(f"   💰 价格: {meta.get('price','未知')}")
            print(f"   🎯 匹配度: {similarity:.2%}")
            print(f"   🖼️ 图片链接: {meta.get('image_url','无')}")
            print("-" * 50)
    else:
        print("❌ 抱歉，当前库存中没有找到完全匹配的商品。")

    # 3. 组织最终回复语（这是 FinalAssistant 的灵魂）
    if item_count > 0:
        final_msg = f"{caption_summary}根据您的需求“{query}”，我为您精选了 {item_count} 款最匹配的商品。您可以点击链接查看详情，需要我为您对比其中某几款吗？"
    else:
        final_msg = "没能找到合适的商品，您可以尝试换个关键词（例如颜色或品牌）再试一次。"

    return {"final_response": final_msg}



# ==========================================
# 第四步：构建图 (The Graph)
# ==========================================

workflow = StateGraph(AgentState)

# 1. 添加节点
workflow.add_node("image_processor", image_node)
workflow.add_node("product_searcher", search_node)
workflow.add_node("final_responder", responder_node)

# 2. 定义入口路由逻辑
def input_router(state: AgentState):
    # 如果有图片路径且文件存在，走识图节点
    if state.get("image_path") and os.path.exists(state["image_path"]):
        return "image_processor"
    return "product_searcher"

# 3. 设置工作流连线
workflow.set_conditional_entry_point(
    input_router,
    {
        "image_processor": "image_processor",
        "product_searcher": "product_searcher"
    }
)

workflow.add_edge("image_processor", "product_searcher") # 识图完去搜商品
workflow.add_edge("product_searcher", "final_responder") # 搜完去组织语言
workflow.add_edge("final_responder", END)                # 结束

# 4. 编译图
app = workflow.compile()

# ==========================================
# 第五步：运行入口
# ==========================================
if __name__ == "__main__":
    while True:
        user_input = input("\n🛒 请输入购物需求或图片路径 >> ").strip()
        if user_input.lower() in ['q', 'quit']: break
        
        initial_state = {
            "query": user_input,
            "image_path": user_input if user_input.lower().endswith(('.jpg', '.png', '.jpeg')) else None,
            "detected_slots": {},
            "search_results": [],
            "final_response": ""
        }
        
        # 运行 Agent 流
        final_output = None
        for event in app.stream(initial_state):
            for node_name, output in event.items():
                # 我们只记录最后跑完的那个状态
                final_output = output
        
        # --- 最终交付给用户的内容 ---
        print("\n" + "✨ AI 助手回复 " + "✨")
        print(final_output.get("final_response", "处理完成。"))
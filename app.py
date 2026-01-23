
---

## FILE 2: app.py

```python
import streamlit as st
from typing import TypedDict, List, Annotated, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
import operator
import os
from dotenv import load_dotenv

load_dotenv()

# State definition
class SupportState(TypedDict):
    query: str
    category: Literal["billing", "technical", "orders", "general"]
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    context: List[str]
    response: str
    knowledge_results: List[str]
    needs_escalation: bool
    conversation_history: Annotated[List[dict], operator.add]

# Sample knowledge base
KNOWLEDGE_BASE = """
# Billing FAQ
- Refunds are processed within 5-7 business days
- We accept Visa, Mastercard, and PayPal
- Invoices are sent on the 1st of each month
- Contact billing@company.com for billing disputes

# Technical Support
- Clear browser cache to fix loading issues
- Supported browsers: Chrome, Firefox, Safari, Edge
- API rate limit is 1000 requests per hour
- Check status.company.com for service outages

# Orders & Shipping
- Standard shipping takes 5-7 business days
- Express shipping takes 2-3 business days
- Free shipping on orders over $50
- Track orders at company.com/track

# Returns Policy
- 30-day return policy for unused items
- Return shipping is free for defective items
- Refunds processed to original payment method
"""

# Initialize components
def get_llm():
    return ChatOpenAI(
        model="gpt-4",
        temperature=0.3,
        api_key=os.getenv("OPENAI_API_KEY")
    )

def get_knowledge_base():
    """Create vector store from knowledge base"""
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = splitter.create_documents([KNOWLEDGE_BASE])
    return FAISS.from_documents(docs, embeddings)

# Agent nodes
def analyze_sentiment(state: SupportState) -> SupportState:
    """Analyze customer sentiment"""
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content="""Analyze the sentiment of this customer message.
Reply with exactly one word: positive, neutral, negative, or angry"""),
        HumanMessage(content=state["query"])
    ])
    sentiment = response.content.strip().lower()
    if sentiment not in ["positive", "neutral", "negative", "angry"]:
        sentiment = "neutral"
    state["sentiment"] = sentiment
    return state

def route_query(state: SupportState) -> SupportState:
    """Route query to appropriate category"""
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content="""Categorize this customer support query.
Reply with exactly one word: billing, technical, orders, or general

billing = payments, invoices, charges, refunds, subscriptions
technical = bugs, errors, how-to, features, API
orders = shipping, tracking, delivery, returns
general = everything else"""),
        HumanMessage(content=state["query"])
    ])
    category = response.content.strip().lower()
    if category not in ["billing", "technical", "orders", "general"]:
        category = "general"
    state["category"] = category
    return state

def search_knowledge(state: SupportState) -> SupportState:
    """Search knowledge base for relevant info"""
    try:
        kb = get_knowledge_base()
        results = kb.similarity_search(state["query"], k=3)
        state["knowledge_results"] = [doc.page_content for doc in results]
    except Exception as e:
        state["knowledge_results"] = []
    return state

def billing_agent(state: SupportState) -> SupportState:
    """Handle billing inquiries"""
    llm = get_llm()
    context = "\n".join(state["knowledge_results"]) if state["knowledge_results"] else "No specific knowledge found."
    
    tone = "empathetic and apologetic" if state["sentiment"] in ["negative", "angry"] else "friendly and professional"
    
    response = llm.invoke([
        SystemMessage(content=f"""You are a billing support specialist. Be {tone}.
        
Relevant knowledge:
{context}

Guidelines:
- Address billing concerns clearly
- Explain charges and refund policies
- Offer solutions when possible
- Escalate complex disputes"""),
        HumanMessage(content=state["query"])
    ])
    state["response"] = response.content
    state["needs_escalation"] = "dispute" in state["query"].lower() or state["sentiment"] == "angry"
    return state

def technical_agent(state: SupportState) -> SupportState:
    """Handle technical issues"""
    llm = get_llm()
    context = "\n".join(state["knowledge_results"]) if state["knowledge_results"] else "No specific knowledge found."
    
    response = llm.invoke([
        SystemMessage(content=f"""You are a technical support specialist.
        
Relevant knowledge:
{context}

Guidelines:
- Provide clear step-by-step solutions
- Ask clarifying questions if needed
- Suggest workarounds when possible
- Escalate bugs to engineering team"""),
        HumanMessage(content=state["query"])
    ])
    state["response"] = response.content
    state["needs_escalation"] = "bug" in state["query"].lower() or "not working" in state["query"].lower()
    return state

def orders_agent(state: SupportState) -> SupportState:
    """Handle order inquiries"""
    llm = get_llm()
    context = "\n".join(state["knowledge_results"]) if state["knowledge_results"] else "No specific knowledge found."
    
    tone = "empathetic" if state["sentiment"] in ["negative", "angry"] else "helpful"
    
    response = llm.invoke([
        SystemMessage(content=f"""You are an orders and shipping specialist. Be {tone}.
        
Relevant knowledge:
{context}

Guidelines:
- Help with order status and tracking
- Explain shipping options and timelines
- Process returns and exchanges
- Address delivery issues"""),
        HumanMessage(content=state["query"])
    ])
    state["response"] = response.content
    state["needs_escalation"] = "lost" in state["query"].lower() or "stolen" in state["query"].lower()
    return state

def general_agent(state: SupportState) -> SupportState:
    """Handle general inquiries"""
    llm = get_llm()
    context = "\n".join(state["knowledge_results"]) if state["knowledge_results"] else "No specific knowledge found."
    
    response = llm.invoke([
        SystemMessage(content=f"""You are a customer support representative.
        
Relevant knowledge:
{context}

Guidelines:
- Be friendly and helpful
- Answer questions accurately
- Direct to specialists if needed
- Collect feedback gracefully"""),
        HumanMessage(content=state["query"])
    ])
    state["response"] = response.content
    state["needs_escalation"] = False
    return state

def add_escalation_note(state: SupportState) -> SupportState:
    """Add escalation note if needed"""
    if state["needs_escalation"]:
        state["response"] += "\n\n---\n⚠️ *This issue has been flagged for escalation to a senior representative who will follow up within 24 hours.*"
    return state

# Router function
def route_to_specialist(state: SupportState) -> str:
    category = state.get("category", "general")
    return f"{category}_agent"

# Build graph
def create_support_graph():
    workflow = StateGraph(SupportState)
    
    # Add nodes
    workflow.add_node("analyze_sentiment", analyze_sentiment)
    workflow.add_node("route_query", route_query)
    workflow.add_node("search_knowledge", search_knowledge)
    workflow.add_node("billing_agent", billing_agent)
    workflow.add_node("technical_agent", technical_agent)
    workflow.add_node("orders_agent", orders_agent)
    workflow.add_node("general_agent", general_agent)
    workflow.add_node("add_escalation_note", add_escalation_note)
    
    # Define flow
    workflow.set_entry_point("analyze_sentiment")
    workflow.add_edge("analyze_sentiment", "route_query")
    workflow.add_edge("route_query", "search_knowledge")
    
    # Conditional routing to specialists
    workflow.add_conditional_edges(
        "search_knowledge",
        route_to_specialist,
        {
            "billing_agent": "billing_agent",
            "technical_agent": "technical_agent",
            "orders_agent": "orders_agent",
            "general_agent": "general_agent"
        }
    )
    
    # All specialists go to escalation check
    workflow.add_edge("billing_agent", "add_escalation_note")
    workflow.add_edge("technical_agent", "add_escalation_note")
    workflow.add_edge("orders_agent", "add_escalation_note")
    workflow.add_edge("general_agent", "add_escalation_note")
    workflow.add_edge("add_escalation_note", END)
    
    return workflow.compile()

# Streamlit UI
st.set_page_config(page_title="Customer Support Agent", page_icon="🎧", layout="wide")
st.title("🎧 AI Customer Support")
st.markdown("How can we help you today?")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    
    st.markdown("---")
    st.markdown("### 🤖 Specialist Agents")
    st.markdown("- 💳 Billing")
    st.markdown("- 🔧 Technical")
    st.markdown("- 📦 Orders")
    st.markdown("- ❓ General")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Type your question here..."):
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Please provide your OpenAI API key in the sidebar")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Process with agents
        with st.chat_message("assistant"):
            with st.spinner("Connecting you to the right agent..."):
                graph = create_support_graph()
                
                initial_state = {
                    "query": prompt,
                    "category": "general",
                    "sentiment": "neutral",
                    "context": [],
                    "response": "",
                    "knowledge_results": [],
                    "needs_escalation": False,
                    "conversation_history": []
                }
                
                result = graph.invoke(initial_state)
                
                # Show routing info
                st.caption(f"🏷️ Category: {result['category'].title()} | 😊 Sentiment: {result['sentiment'].title()}")
                
                # Show response
                st.markdown(result["response"])
                
                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": result["response"]})

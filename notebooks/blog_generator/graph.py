from langgraph.graph import StateGraph, START, END
from .state import BlogState
from .agent import get_llm, research_agent, writer_agent, editor_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


MAX_RETRIES = 3

def research_node(state: BlogState) -> BlogState:
    """
    Research agent generates the research outline
    """
    llm = get_llm()
    feedback=state.research_feedback
    result = research_agent(llm=llm, topic=state.topic, audience=state.audience, feedback=feedback)
    state["research"] = result
    state.research_feedback = ""
    return state

def human_review_research_node(state: BlogState) -> BlogState:
    """
    Human review node for research and send the feedback
    """
    feedback = interrupt({
        "state": "research_review",
        "research": state["research"],
        "instruction":{
            "reply with approve to continue writing or reject to request changes"
        }
    })
    if isinstance(feedback,dict):
        action = feedback.get("action", "approve")
        if action == "approve":
            state.research_feedback = ""
        else:
            state.research_feedback = feedback.get("feedback", "")
    else:
        text = str(feedback)
        action = "approve" if text.lower() in ["approve", "yes", "ok", "sure"] else "reject"
        feedback = "" if action == "approve" else text
        state.research_feedback = feedback
    return state

def writer_node(state: BlogState) -> BlogState:
    """
    Writer agent generates the blog draft
    """
    llm = get_llm()
    feedback=state.research_feedback
    result = writer_agent(llm=llm, topic=state.topic, research=state.research, feedback=feedback)
    state["draft"] = result
    state.research_feedback = ""
    return state

def editor_node(state: BlogState) -> BlogState:
    """
    Editor agent generates the final blog
    """
    llm = get_llm()
    result = editor_agent(llm, state["topic"], state["draft"])
    state["final_blog"] = result
    return state
    pass
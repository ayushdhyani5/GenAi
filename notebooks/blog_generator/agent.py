import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
def get_llm(model_name: str="openai/gpt-oss-20b",temperature: float=0.5):
    api_key = os.getenv("GROQ_API_KEY")
    llm=ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key
    )
    return llm

#research agent
RESEARCH_PROMPT = ChatPromptTemplate.from_template(
    [{"role": "system", "content": """You are a research expert. Generate a comprehensive research report on the given topic.
    1. 5-7 key points the blog should cover
    2. important facts,stats and examples for each point
    3. suggested angle or hook for the blog
    be concise use bullet points and do not write full blog yet
    """},
    {"role": "user", "content": "Topic: {topic},Audience:{audience},{revision_hints},Write the research outline now"}
])

def research_agent(llm:ChatGroq,topic:str,audience:str,feedback:str="")->str:
    revision_hints = f"the human provideed this feedback on previous attempt: {feedback}" 
    if not feedback:
        revision_hints = "this is the first attempt"
    chain = RESEARCH_PROMPT | llm
    response = chain.invoke({"topic": topic, "audience": audience, "revision_hints": revision_hints})
    return response.content
 

WRITER_PROMPT = ChatPromptTemplate.from_template(
    [{"role": "system", "content": """You are a content writer. Write a comprehensive blog post on the given topic.
    - 500-600 words long
    - structure - catchy title, engaging introduction, main body with key points, and conclusion
    - tone : clear friendly and engaging
    - use markdown format
    - do not add a 'wordcount' line at the end
    """},
    {"role": "user", "content":"""""
    Topic: {topic}
    Audience: {audience}
    Research notes : {research}
    {revision_hints}
    write the full blog post now
    """}
])

def writer_agent(llm:ChatGroq,topic:str,audience:str,research:str,feedback:str="")->str:
    revision_hints = f"the human provideed this feedback on previous draft and asked for these changes: {feedback} please apply these changes" 
    if not feedback:
        revision_hints = "this is the first attempt"
    chain = WRITER_PROMPT | llm
    response = chain.invoke({"topic": topic, "audience": audience, "research": research, "revision_hints": revision_hints})
    return response.content
 
#editor agent

EDITOR_PROMPT = ChatPromptTemplate.from_template(
    [{"role": "system", "content": """You are a content editor. Edit and improve the given blog post.
        - fix grammar, spelling, and punctuation errors
        - improve clarity and flow
        - improve flow and transitions between paragraphs
        - keep the same structure and markdown format
        - blog wording should be natural and engaging not ai and dont use overly complex language / fancy words
        - output only the final polished blog post - no comments
    """},
    {"role": "user", "content":"""""
            Topic: {topic}
            draft : {draft}
            return the final polished blog post
    """}
])

def editor_agent(llm:ChatGroq,topic:str,draft:str)->str:
    chain = EDITOR_PROMPT | llm
    response = chain.invoke(
        {"topic": topic, "draft": draft})
    return response.content



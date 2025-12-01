from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import wiki_tool, save_to_txt

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]
    
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            
            Workflow:
            1. Call wiki_tool ONCE to gather information
            2. Call save_to_txt ONCE to save your findings
            3. Provide your final structured response
            
            DO NOT call the same tool multiple times. Be efficient.
            
            After saving, provide your final response in this format:
            {format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [wiki_tool, save_to_txt]

agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    max_iterations=5,  # Prevent excessive looping
    max_execution_time=30,  # Timeout safety
    early_stopping_method="generate"
)

query = input("What can I help you research? ")
raw_response = agent_executor.invoke({"input": query})

try:
    output_text = raw_response.get("output", "")
    structured_response = parser.parse(output_text)
    print("\n=== Structured Response ===")
    print(structured_response)
except Exception as e:
    print(f"Error parsing response: {e}")
    print(f"\nRaw output:\n{raw_response.get('output', 'No output')}")
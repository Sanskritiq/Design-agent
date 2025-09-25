from google.adk.agents import Agent
from .prompt import agent_instruction
from .tools.tools import meeting_analyzer_tool, diagram_generator_tool, confluence_publisher_tool

root_agent = Agent(
    model="gemini-2.5-flash",
    name="meeting_to_mermaid_agent", 
    instruction=agent_instruction,
    tools=[
        meeting_analyzer_tool,
        diagram_generator_tool,
        confluence_publisher_tool
    ],
)
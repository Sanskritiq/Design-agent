from datetime import datetime
import os
import json
import logging
from typing import Any

from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.langchain_tool import LangchainTool
from google.adk.tools.retrieval.vertex_ai_rag_retrieval import VertexAiRagRetrieval
from google.adk.tools.mcp_tool import MCPToolset, StreamableHTTPConnectionParams
from vertexai.preview import rag
from langchain_community.tools import StackExchangeTool
from langchain_community.utilities import StackExchangeAPIWrapper

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----- Utility Function -----
def get_current_date() -> dict:
    """Get the current date in the format YYYY-MM-DD"""
    return {"current_date": datetime.now().strftime("%Y-%m-%d")}

def convert_anyurl_to_string(obj: Any) -> Any:
    """
    Recursively convert AnyUrl objects to strings to fix JSON serialization issues.
    This is a workaround for the AnyUrl serialization bug in the ADK.
    """
    if isinstance(obj, dict):
        return {k: convert_anyurl_to_string(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_anyurl_to_string(i) for i in obj]
    elif hasattr(obj, "__str__") and type(obj).__name__ == "AnyUrl":
        return str(obj)
    return obj

def safe_json_dumps(data: Any) -> str:
    """
    Safely serialize data to JSON, handling AnyUrl objects.
    """
    try:
        converted_data = convert_anyurl_to_string(data)
        return json.dumps(converted_data)
    except Exception as e:
        logger.error(f"Error serializing data: {e}")
        # Fallback to string representation
        return str(data)

# ----- Monkey Patch for AnyUrl Issue -----
try:
    import google.genai._api_client as api_client
    
    # Store the original method
    original_method = None
    if hasattr(api_client, 'HttpRequest'):
        logger.info("Applying AnyUrl serialization fix...")
        
        # Create a custom JSON encoder that handles AnyUrl
        class SafeJSONEncoder(json.JSONEncoder):
            def default(self, obj):
                if hasattr(obj, "__str__") and type(obj).__name__ == "AnyUrl":
                    return str(obj)
                return super().default(obj)
        
        # Monkey patch json.dumps to use our safe encoder
        original_json_dumps = json.dumps
        def patched_json_dumps(obj, **kwargs):
            try:
                # Try with our safe encoder first
                kwargs['cls'] = SafeJSONEncoder
                return original_json_dumps(obj, **kwargs)
            except TypeError:
                # Fallback to converting the object first
                converted_obj = convert_anyurl_to_string(obj)
                return original_json_dumps(converted_obj, **kwargs)
        
        # Apply the patch
        json.dumps = patched_json_dumps
        logger.info("AnyUrl serialization fix applied successfully")
        
except ImportError as e:
    logger.warning(f"Could not apply AnyUrl fix: {e}. Manual fix may be required.")

# ----- MCP Confluence Tools -----
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "https://custom-jira-mcp-xxxxxxxxx-uc.a.run.app")  

try:
    mcp_confluence_tools = MCPToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=f"{MCP_SERVER_URL}/mcp",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        ),
        tool_filter=[
            # Confluence tools
            "create_page",
            "get_page",
            "search_pages",
        ],
    )
    logger.info("Confluence MCP tools initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Confluence MCP tools: {e}")
    mcp_confluence_tools = None

# ----- Mermaid MCP URL -----
MERMAID_MCP_URL = os.getenv("MERMAID_MCP_URL", "https://mermaid-mcp-server.com") 

# Mermaid MCP tools
try:
    mcp_mermaid_tools = MCPToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=f"{MERMAID_MCP_URL}/mcp",
            
        ),
        tool_filter=[
            "generate_mermaid_diagram"
        ],
    )
    logger.info("Mermaid MCP tools initialized")
except Exception as e:
    logger.error(f"Failed to initialize Mermaid MCP tools: {e}")
    mcp_mermaid_tools = None

# ----- Initialize Base Tools -----

# Search tools
search_agent = Agent(
    model="gemini-2.5-flash",
    name="search_agent",
    instruction="Focus on finding fintech-related technical solutions and industry best practices.",
    tools=[google_search],
)
search_tool = AgentTool(search_agent)

# StackOverflow tool
stack_exchange_tool = StackExchangeTool(api_wrapper=StackExchangeAPIWrapper())
stackoverflow_tool = LangchainTool(stack_exchange_tool)

# Meeting Analyzer Subagent
meeting_analyzer = Agent(
    model="gemini-2.5-flash",
    name="meeting_analyzer",
    instruction="""
    Analyze meeting notes and extract:
    1. Main processes/workflows discussed
    2. Key decisions made
    3. People involved and their roles
    4. Action items with owners and dates
    5. System components mentioned
    
    Focus on information that can be visualized in diagrams.
    Output structured, clear summaries.
    """,
    tools=[get_current_date]
)
meeting_analyzer_tool = AgentTool(meeting_analyzer)

diagram_tools = [get_current_date, search_tool, stackoverflow_tool]
if mcp_mermaid_tools:
    diagram_tools.append(mcp_mermaid_tools)

diagram_generator = Agent(
    model="gemini-2.5-flash",
    name="diagram_generator",
    instruction="""
Create Mermaid diagrams from meeting analysis.

Process:
1. Choose appropriate diagram type (flowchart, sequence, gantt, etc.)
2. Generate clean Mermaid syntax
3. Use generate_mermaid_diagram tool to validate and create PNG image
4. If syntax errors, fix and retry until successful. Use search/stackoverflow tools if needed.
5. Repeat until you get successful PNG generation
6. Maximum 6 attempts (don't give up easily!)
7. Return both diagram code and base64 image data

Keep diagrams simple and readable.
Use professional styling: theme="base", backgroundColor="white".
    """,
    tools=diagram_tools
)
diagram_generator_tool = AgentTool(diagram_generator)

# Confluence Publisher Subagent with MCP Confluence tools
confluence_publisher_tools = [get_current_date]
if mcp_confluence_tools:
    confluence_publisher_tools.append(mcp_confluence_tools)

confluence_publisher = Agent(
    model="gemini-2.5-flash",
    name="confluence_publisher",
    instruction="""
    Create Confluence page with meeting documentation.
    
    Page structure:
    1. Meeting overview (date, participants, purpose)
    2. Process diagram (uploaded image)
    3. Key decisions and action items (table format)
    4. Additional notes
    
    Process:
    1. Upload diagram image as attachment using upload_attachment
    2. Create page with create_page including image reference
    3. Use Space Key: TEST
    4. Keep formatting clean and professional
    """,
    tools=confluence_publisher_tools
)
confluence_publisher_tool = AgentTool(confluence_publisher)
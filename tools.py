from datetime import datetime
from langchain_core.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# --- WIKIPEDIA TOOL ---
wiki_api = WikipediaAPIWrapper(
    top_k_results=1, 
    doc_content_chars_max=2000  # Increased to get full summaries
)

@tool
def wiki_tool(topic: str) -> str:
    """Lookup a topic on Wikipedia. Use this only once per topic."""
    return WikipediaQueryRun(api_wrapper=wiki_api).run(topic)

@tool
def save_to_txt(data: str, filename: str = "research_output.txt") -> str:
    """
    Save research findings to a text file with timestamp. 
    Use this once after completing research to preserve the summary.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)
    
    return f"Data successfully saved to {filename}"
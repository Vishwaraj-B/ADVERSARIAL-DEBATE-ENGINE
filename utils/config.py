import os
from dotenv import load_dotenv

load_dotenv()  # reads your .env file

# LangSmith setup — these 4 lines activate tracking
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = "adversarial-debate-engine"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"

# Model config — experts use cheap model, Manager+Judge use stronger one
EXPERT_MODEL = "gpt-4o-mini"
MANAGER_MODEL = "gpt-4o"
JUDGE_MODEL = "gpt-4o"

# add to utils/config.py
import os
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

def setup_langsmith():
    # Called once at start of main.py
    # Just confirms LangSmith is active
    import os
    print(f"LangSmith tracking: {os.getenv('LANGCHAIN_TRACING_V2')}")
    print(f"LangSmith project: {os.getenv('LANGCHAIN_PROJECT')}")
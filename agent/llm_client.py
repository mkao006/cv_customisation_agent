from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from config.settings import Settings

# Tavily rejects longer queries.
MAX_QUERY_CHARS = 400


class LLMClient:
    def __init__(self, model_name=None, temperature=0.7):
        Settings.validate()
        self.temperature = temperature
        self.standard_model_name = model_name or Settings.DEFAULT_MODEL
        self.strong_model_name = Settings.STRONG_MODEL
        
        # Standard model for general tasks
        self.standard_llm = self._init_llm(self.standard_model_name, is_strong=False)
        
        # Strong model for critical synthesis and review tasks
        self.strong_llm = self._init_llm(self.strong_model_name, is_strong=True)
        
        self.tavily = TavilySearch(max_results=5)

    def _init_llm(self, model_name, is_strong=False):
        return ChatOpenAI(
            model=model_name,
            openai_api_key=Settings.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=self.temperature,
            default_headers={
                "HTTP-Referer": "https://github.com/mkao006/cv_customisation_agent",
                "X-Title": "CV Customisation Agent",
            }
        )

    def invoke_llm(self, prompt: str, use_strong=False, config=None) -> str:
        """Invokes the LLM with optional trace configuration."""
        llm = self.strong_llm if use_strong else self.standard_llm
        return llm.invoke(prompt, config=config).content

    def with_structured_output(self, schema, use_strong=False):
        """Returns an LLM bound to a structured output schema."""
        llm = self.strong_llm if use_strong else self.standard_llm
        return llm.with_structured_output(schema)

    def search(self, query: str, config=None) -> str:
        """Performs a general search."""
        return self._run_search(self.tavily, query, config)

    @staticmethod
    def _run_search(tool, query: str, config=None) -> str:
        """Returns the results, or text starting with SEARCH_FAILED. The Tavily tool
        returns errors as normal output, so they have to be looked for."""
        query = " ".join(query.split())
        if len(query) > MAX_QUERY_CHARS:
            print(f"[!] Search query cut from {len(query)} to {MAX_QUERY_CHARS} characters")
            query = query[:MAX_QUERY_CHARS]
        result = tool.invoke(query, config=config)
        if isinstance(result, dict):
            error = result.get("error") or (None if result.get("results") else "no results")
        else:
            error = result or "no results"
        if error:
            print(f"[X] Search failed: {error}")
            return f"SEARCH_FAILED: {error}"
        return str(result)

    def xray_search(self, query: str, domains=["linkedin.com/in"], max_results=10, config=None) -> str:
        """Performs a precision X-Ray search targeting specific domains."""
        # We manually configure the tool for an advanced search pass
        advanced_search = TavilySearch(
            max_results=max_results,
            search_depth="advanced",
            include_domains=domains
        )
        return self._run_search(advanced_search, query, config)

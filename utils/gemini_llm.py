import os

def get_llm(provider="Claude"):
    if provider == "Claude":
        api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not found.")
        
        # Support custom API base URL/proxy gateways
        base_url = os.getenv("ANTHROPIC_API_URL") or os.getenv("ANTHROPIC_BASE_URL")
        
        from langchain_anthropic import ChatAnthropic
        
        kwargs = {
            "model_name": "claude-sonnet-4-6",  # Support the specific model configured on your gateway
            "temperature": 0.3,
            "anthropic_api_key": api_key
        }
        if base_url:
            kwargs["anthropic_api_url"] = base_url
            
        return ChatAnthropic(**kwargs)

    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY/GOOGLE_API_KEY environment variable not found.")
            
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.3,
            google_api_key=api_key
        )



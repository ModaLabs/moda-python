from enum import Enum


class Instruments(Enum):
    AGNO = "agno"
    ALEPHALPHA = "alephalpha"
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    CHROMA = "chroma"
    CLAUDE_AGENT_SDK = "claude_agent_sdk"
    COHERE = "cohere"
    CREWAI = "crewai"
    CREW = "crewai"  # deprecated alias; remove in future major version
    EMBEDDINGS = "embeddings"  # embedding calls of the model instruments that are on
    GOOGLE_GENERATIVEAI = "google_generativeai"
    GROQ = "groq"
    HAYSTACK = "haystack"
    LANCEDB = "lancedb"
    LANGCHAIN = "langchain"
    LLAMA_INDEX = "llama_index"
    MARQO = "marqo"
    MCP = "mcp"
    MILVUS = "milvus"
    MISTRAL = "mistral"
    OLLAMA = "ollama"
    OPENAI = "openai"
    OPENAI_AGENTS = "openai_agents"
    PINECONE = "pinecone"
    PYMYSQL = "pymysql"
    QDRANT = "qdrant"
    REDIS = "redis"
    REPLICATE = "replicate"
    REQUESTS = "requests"
    SAGEMAKER = "sagemaker"
    TOGETHER = "together"
    TRANSFORMERS = "transformers"
    URLLIB3 = "urllib3"
    VERTEXAI = "vertexai"
    WATSONX = "watsonx"
    WEAVIATE = "weaviate"
    WEB = "web"  # web requests that web libraries, or instrumentations the app turned on, record
    WRITER = "writer"


# On when `instruments` is not given: model calls, and the frameworks that make them. The rest can carry
# application data or credentials, so it is recorded only when named.
DEFAULT_INSTRUMENTS = frozenset(Instruments) - {
    Instruments.EMBEDDINGS,
    # HTTP, SQL and Redis
    Instruments.PYMYSQL,
    Instruments.REDIS,
    Instruments.REQUESTS,
    Instruments.URLLIB3,
    Instruments.WEB,
    # Vector databases
    Instruments.CHROMA,
    Instruments.LANCEDB,
    Instruments.MARQO,
    Instruments.MILVUS,
    Instruments.PINECONE,
    Instruments.QDRANT,
    Instruments.WEAVIATE,
}

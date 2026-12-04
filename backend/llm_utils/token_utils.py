from typing import Literal
import math
import tiktoken
import anthropic
from typing import List

# Gemini requires the Vertex AI SDK
try:
    from vertexai.preview import tokenization as vertex_tokenization
except ImportError:
    vertex_tokenization = None

# Mistral requires the SentencePiece tokenizer
try:
    import sentencepiece as spm
except ImportError:
    spm = None

# ---------------------------
# Individual Token Counters
# ---------------------------

def count_tokens_openai(text: str, model_name: str) -> int:
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")  # fallback
    return len(encoding.encode(text))

def count_tokens_anthropic(text: str, model_name: str) -> int:
    try:
        client = anthropic.Anthropic()
        response = client.messages.count_tokens(
            model=model_name,
            messages=[{"role": "user", "content": text}]
        )
        return response['input_tokens']
    except Exception as e:
        raise RuntimeError(f"Anthropic token counting failed: {e}")

def count_tokens_gemini(text: str, model_name: str) -> int:
    if vertex_tokenization is None:
        raise ImportError("Please install vertexai: pip install google-cloud-aiplatform[tokenization]")
    try:
        tokenizer = vertex_tokenization.get_tokenizer_for_model("gemini-1.5-flash-002")
        result = tokenizer.count_tokens(text)
        return result.total_tokens
    except Exception as e:
        raise RuntimeError(f"Gemini token counting failed: {e}")

def count_tokens_mistral(text: str) -> int:
    if spm is None:
        raise ImportError("Please install sentencepiece: pip install sentencepiece")
    try:
        sp = spm.SentencePieceProcessor()
        # IMPORTANT: You must provide the correct path to the tokenizer model file
        sp.load("mistral_tokenizer.model")
        tokens = sp.encode(text, out_type=str)
        return len(tokens)
    except Exception as e:
        raise RuntimeError(f"Mistral token counting failed: {e}")

# ---------------------------
# Unified Token Counter
# ---------------------------

def count_tokens(text: str, model_name: str, provider: Literal["OpenAI", "Anthropic", "Gemini", "Mistral"]) -> int:
    if provider == "OpenAI":
        return count_tokens_openai(text, model_name)
    elif provider == "Anthropic":
        return count_tokens_anthropic(text, model_name)
    elif provider == "Gemini":
        return count_tokens_gemini(text, model_name)
    elif provider == "Mistral":
        return count_tokens_mistral(text)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


# Context (input) limits. Anthropic and Gemini values are the limits reported by the
# providers' list-models APIs (max_input_tokens / inputTokenLimit; scripts/test_llms.py,
# 2026-12-04). OpenAI's models API reports no context window, so a conservative 128,000
# is assumed for the GPT-6 models.
MODEL_CONTEXT_LIMITS = {
    "gpt-6-luna": 128000,
    "gpt-6-sol": 128000,
    "claude-haiku-5-5": 1000000,
    "claude-sonnet-5-5": 1000000,
    "gemini-3.5-flash-lite": 1048576,
    "gemini-3.6-flash": 1048576,
    "mistral-small": 32000,
    "mistral-medium": 32000,
}
DEFAULT_CONTEXT_LIMIT = 8000

# Input-token budgets for summarization prompts that are stricter than the context limit.
# claude-haiku-5-5: stay below 100,000 input tokens (its price is higher above that);
# 98,000 leaves headroom for token-count approximations.
MODEL_INPUT_BUDGETS = {
    "claude-haiku-5-5": 98000,
}

# Fallback when a provider token counter is unavailable: o200k_base counts, inflated for
# non-OpenAI tokenizers (which typically need more tokens for the same text).
FALLBACK_TOKENIZER = "o200k_base"
FALLBACK_INFLATION = 1.25


def get_token_limit_for_model(model_name, provider=None):
    """Context limit of `model_name` (provider is accepted for backward compatibility)."""
    return MODEL_CONTEXT_LIMITS.get(model_name or "", DEFAULT_CONTEXT_LIMIT)


def get_input_token_budget(model_name, provider=None, margin_ratio: float = 0.1) -> int:
    """Max input tokens for one summarization prompt: the context limit minus a margin,
    capped by MODEL_INPUT_BUDGETS where a model has a stricter budget."""
    budget = int(get_token_limit_for_model(model_name, provider) * (1 - margin_ratio))
    return min(budget, MODEL_INPUT_BUDGETS.get(model_name or "", budget))


def count_llm_input_tokens(text: str, llm=None, provider: str = None):
    """Tokens of `text` sent as one user message.

    Anthropic and Gemini: the provider's token-counting API via the LangChain client.
    OpenAI: tiktoken o200k_base (the pinned langchain-openai cannot count these models).
    Returns (n_tokens, method); on any counting error, falls back to an inflated estimate.
    """
    provider = (provider or "").lower()
    if llm is not None:
        try:
            if provider == "anthropic":
                from langchain_core.messages import HumanMessage
                return llm.get_num_tokens_from_messages([HumanMessage(content=text)]), "anthropic_api"
            if provider == "gemini":
                return llm.get_num_tokens(text), "gemini_api"
        except Exception:
            pass
    n = len(tiktoken.get_encoding(FALLBACK_TOKENIZER).encode(text))
    if provider == "openai":
        return n, "tiktoken"
    return int(math.ceil(n * FALLBACK_INFLATION)), "tiktoken_inflated"


def estimate_avg_tokens_per_doc(
    docs: List[str],
    model_name: str,
    provider: Literal["OpenAI", "Anthropic", "Gemini", "Mistral"]
) -> float:
    """
    Estimate the average number of tokens per document for the given model.

    Args:
        docs (List[str]): List of documents.
        model_name (str): Model name.
        provider (Literal): LLM provider.

    Returns:
        float: Average number of tokens per document.
    """
    if not docs:
        return 0.0
    token_counts = [count_tokens(doc, model_name, provider) for doc in docs]
    return sum(token_counts) / len(token_counts)

def estimate_max_k(
    docs: List[str],
    model_name: str,
    provider: Literal["OpenAI", "Anthropic", "Gemini", "Mistral"],
    margin_ratio: float = 0.1,
) -> int:
    """
    Estimate the maximum number of documents that can fit in the context window.

    Returns:
        int: Estimated K.
    """
    if not docs:
        return 0

    max_tokens = get_token_limit_for_model(model_name, provider)
    margin = int(max_tokens * margin_ratio)
    available_tokens = max_tokens - margin

    avg_tokens_per_doc = estimate_avg_tokens_per_doc(docs, model_name, provider)
    if avg_tokens_per_doc == 0:
        return 0

    return min(len(docs), int(available_tokens // avg_tokens_per_doc))

def estimate_max_k_fast(docs, margin_ratio=0.1, max_tokens=8000, model_name="gpt-3.5-turbo"):
    enc = tiktoken.encoding_for_model(model_name)
    avg_len = sum(len(enc.encode(doc)) for doc in docs[:20]) / min(20, len(docs))
    margin = int(max_tokens * margin_ratio)
    available = max_tokens - margin
    return min(len(docs), int(available // avg_len))

def estimate_k_max_from_word_stats(
    avg_words_per_doc: float,
    margin_ratio: float = 0.1,
    avg_tokens_per_word: float = 1.3,
    model_name=None,
    provider=None
) -> int:
    """Suggested number of documents per summary. `avg_words_per_doc` is the average number of
    words of the raw documents (length_stats.json, unit "words"), i.e. the text sent to the LLM.
    The summarizer enforces the budget exactly; this only sets the UI default."""
    effective_limit = get_input_token_budget(model_name, provider, margin_ratio)
    est_tokens_per_doc = max(float(avg_words_per_doc or 0) * avg_tokens_per_word, 1.0)
    return max(1, int(effective_limit // est_tokens_per_doc))
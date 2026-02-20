"""Advanced retrieval strategies for RAG."""

import logging
from typing import List
from pydantic_ai import Agent
from src.providers import get_llm_model

logger = logging.getLogger(__name__)

# Initialize specialized agents
query_expansion_agent = Agent(
    get_llm_model(),
    system_prompt="""You are an expert at generating search queries for information retrieval.
Your task is to generate 3-5 diverse search queries based on the user's input.
Focus on different aspects, keywords, and synonyms.
Return ONLY the queries, one per line. Do not number them or add any other text."""
)

hyde_agent = Agent(
    get_llm_model(),
    system_prompt="""You are an expert at generating hypothetical documents for retrieval.
Your task is to generate a hypothetical answer to the user's question.
This answer will be used to search for relevant documents in a knowledge base.
The answer should be plausible, detailed, and cover the key concepts of the question.
Do not include any preamble or explanation. Just provide the hypothetical answer."""
)


async def generate_search_queries(query: str, n: int = 3) -> List[str]:
    """
    Generate multiple search queries for a given user query.

    Args:
        query: User's original query
        n: Number of queries to generate (default: 3)

    Returns:
        List of generated search queries
    """
    try:
        prompt = f"Generate {n} different search queries for the following question: {query}"
        result = await query_expansion_agent.run(prompt)

        # Split by newline and clean up
        queries = [line.strip() for line in result.data.split('\n') if line.strip()]

        # Ensure we have at least one query (the original one)
        if not queries:
            logger.warning(f"Failed to generate queries for: {query}")
            return [query]

        logger.info(f"Generated {len(queries)} queries for: {query}")
        return queries[:n]

    except Exception as e:
        logger.error(f"Error generating search queries: {e}")
        return [query]  # Fallback to original query


async def generate_hypothetical_answer(query: str) -> str:
    """
    Generate a hypothetical answer for HyDE retrieval.

    Args:
        query: User's original query

    Returns:
        Hypothetical answer text
    """
    try:
        prompt = f"Generate a hypothetical answer for: {query}"
        result = await hyde_agent.run(prompt)

        answer = result.data.strip()
        logger.info(f"Generated hypothetical answer for: {query} (length: {len(answer)})")
        return answer

    except Exception as e:
        logger.error(f"Error generating hypothetical answer: {e}")
        return query  # Fallback to original query

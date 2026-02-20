import asyncio
import sys
import logging
from unittest.mock import MagicMock, patch, AsyncMock

# Configure logging to suppress normal logs
logging.basicConfig(level=logging.ERROR)

# Use dummy env vars to avoid loading settings error during import
import os
os.environ["MONGODB_URI"] = "mongodb://localhost:27017"
os.environ["LLM_API_KEY"] = "dummy"
os.environ["EMBEDDING_API_KEY"] = "dummy"

from src.tools import advanced_search, SearchResult

async def test_advanced_search_logic():
    print("Testing advanced_search logic...")

    # Mock context
    ctx = MagicMock()
    ctx.deps.settings.default_match_count = 5

    # Helper to create result
    def create_result(chunk_id, score):
        return SearchResult(
            chunk_id=chunk_id,
            document_id="doc1",
            content="content",
            similarity=score,
            document_title="title",
            document_source="source"
        )

    # Test Query Expansion
    # We patch functions in src.tools namespace
    with patch("src.tools.generate_search_queries", new_callable=AsyncMock) as mock_gen_queries, \
         patch("src.tools.hybrid_search", new_callable=AsyncMock) as mock_hybrid_search:

        mock_gen_queries.return_value = ["q1", "q2", "q3"]

        # return different results for different queries
        # q1 -> [c1]
        # q2 -> [c2]
        # q3 -> [c1]
        mock_hybrid_search.side_effect = [
            [create_result("c1", 0.9)],
            [create_result("c2", 0.8)],
            [create_result("c1", 0.7)]
        ]

        results = await advanced_search(ctx, "query", search_strategy="query_expansion")

        # Verify calls
        mock_gen_queries.assert_called_once_with("query", n=3)
        assert mock_hybrid_search.call_count == 3

        # Verify fusion
        # c1 appears twice, so should have higher RRF score
        assert len(results) >= 2
        assert results[0].chunk_id == "c1"
        print("✅ query_expansion strategy passed")

    # Test HyDE
    with patch("src.tools.generate_hypothetical_answer", new_callable=AsyncMock) as mock_gen_hyde, \
         patch("src.tools.semantic_search", new_callable=AsyncMock) as mock_semantic_search:

        mock_gen_hyde.return_value = "hypothetical answer"
        mock_semantic_search.return_value = [create_result("c3", 0.85)]

        results = await advanced_search(ctx, "query", search_strategy="hyde")

        mock_gen_hyde.assert_called_once_with("query")
        mock_semantic_search.assert_called_once()

        # Verify semantic search called with hypothetical answer (2nd arg)
        # semantic_search(ctx, query, match_count)
        call_args = mock_semantic_search.call_args
        assert call_args[0][1] == "hypothetical answer"

        assert len(results) == 1
        assert results[0].chunk_id == "c3"
        print("✅ hyde strategy passed")

    # Test Simple (Fallback)
    with patch("src.tools.hybrid_search", new_callable=AsyncMock) as mock_hybrid_search:
        mock_hybrid_search.return_value = [create_result("c4", 0.6)]

        results = await advanced_search(ctx, "query", search_strategy="simple")

        mock_hybrid_search.assert_called_once()
        assert len(results) == 1
        assert results[0].chunk_id == "c4"
        print("✅ simple strategy passed")

    print("\nAll advanced_search tests passed! 🎉")

if __name__ == "__main__":
    try:
        asyncio.run(test_advanced_search_logic())
    except Exception as e:
        print(f"❌ Tests failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

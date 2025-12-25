"""Simple example of using the research orchestrator.

This script demonstrates how to use the multi-agent research system to
answer a research question. It shows the basic usage pattern and how to
access the results.

Usage:
    uv run python examples/simple_research.py
"""

import asyncio
import logging
import sys
from pathlib import Path

# Add src to path so we can import research_agent_101
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from research_agent_101.orchestrator import ResearchOrchestrator
from research_agent_101.utils import Config

# Set up logging to see what's happening
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


async def main():
    """Run a simple research example."""
    print("=" * 80)
    print("Research Agent 101 - Simple Research Example")
    print("=" * 80)

    # Load configuration from environment
    try:
        config = Config()
    except Exception as e:
        print(f"\n❌ Error loading configuration: {e}")
        print("\nPlease ensure you have:")
        print("1. Created a .env file (copy from .env.example)")
        print("2. Added your ANTHROPIC_API_KEY")
        print("3. Optionally added your TAVILY_API_KEY")
        return

    # Initialize the orchestrator
    print("\n📋 Initializing research orchestrator...")
    if not config.verify_ssl:
        print("⚠️  WARNING: SSL verification is disabled. Only use this in development/testing!")

    orchestrator = ResearchOrchestrator(
        anthropic_api_key=config.anthropic_api_key,
        tavily_api_key=config.tavily_api_key,
        max_refinement_iterations=3,
        model=config.default_model,
        verify_ssl=config.verify_ssl,
    )

    # Define research question
    research_question = """
    What are the latest developments in large language model agents and their
    applications in autonomous research and information synthesis?
    """

    print(f"\n🔍 Research Question:")
    print(f"   {research_question.strip()}")

    # Execute research
    print("\n⚙️  Starting research workflow...")
    print("   This will:")
    print("   1. Plan research strategy using reflection")
    print("   2. Search web sources and academic papers")
    print("   3. Synthesize findings into a draft")
    print("   4. Critique and refine the draft (up to 3 iterations)")
    print("\n   This may take a few minutes...\n")

    try:
        result = await orchestrator.research(
            research_question=research_question.strip(),
            max_sources_per_query=5,
        )

        # Display results
        print("\n" + "=" * 80)
        print("RESEARCH RESULTS")
        print("=" * 80)

        if result.status == "completed":
            print("\n✅ Research completed successfully!\n")
            print(result.content)

            print("\n" + "-" * 80)
            print(f"📚 Sources used: {len(result.sources)}")
            print(f"🔄 Refinement iterations: {result.metadata.get('refinement_iterations', 0)}")
            print(f"✓  Editor approved: {result.metadata.get('editor_approved', False)}")

            # Save to file
            output_file = Path("research_output.md")
            output_file.write_text(result.content)
            print(f"\n💾 Full report saved to: {output_file.absolute()}")

        else:
            print(f"\n❌ Research failed: {result.error}")

    except Exception as e:
        print(f"\n❌ Error during research: {e}")

    finally:
        # Clean up resources
        await orchestrator.cleanup()
        print("\n✨ Done!")


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())

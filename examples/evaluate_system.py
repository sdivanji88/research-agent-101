"""Comprehensive evaluation script for the multi-agent research system.

This script evaluates the system's performance using structured test queries
and both objective metrics and LLM-as-judge methodologies.

Design:
- Objective metrics for web search and arxiv agents (domain quality, relevance)
- LLM-as-judge for synthesis and editor agents (quality, coherence, accuracy)
- Detailed reporting with actionable recommendations

Usage:
    uv run python examples/evaluate_system.py
"""

import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from anthropic import Anthropic
from research_agent_101.models import AgentResult, Source, TaskStatus
from research_agent_101.orchestrator import ResearchOrchestrator
from research_agent_101.utils import Config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Authoritative domain lists for web search evaluation
AUTHORITATIVE_DOMAINS = {
    # Academic institutions
    "mit.edu", "stanford.edu", "harvard.edu", "berkeley.edu", "ox.ac.uk", "cam.ac.uk",
    "yale.edu", "princeton.edu", "caltech.edu", "columbia.edu", "cornell.edu",

    # Research institutions
    "nasa.gov", "noaa.gov", "nih.gov", "cern.ch", "max-planck.de", "csiro.au",

    # Scientific publishers
    "nature.com", "science.org", "sciencemag.org", "cell.com", "pnas.org",
    "springer.com", "sciencedirect.com", "ieee.org", "acm.org", "plos.org",

    # Government/International organizations
    "europa.eu", "un.org", "who.int", "gov.uk", "nsf.gov", "cdc.gov",

    # General reference
    "wikipedia.org",

    # Research repositories
    "arxiv.org", "biorxiv.org", "medrxiv.org", "researchgate.net", "scholar.google.com",

    # Technology/AI research
    "openai.com", "anthropic.com", "deepmind.com", "ai.google",
}


class SystemEvaluator:
    """Evaluator for the multi-agent research system."""

    def __init__(self, config: Config):
        """Initialize the evaluator.

        Args:
            config: System configuration
        """
        self.config = config
        self.orchestrator = ResearchOrchestrator(
            anthropic_api_key=config.anthropic_api_key,
            tavily_api_key=config.tavily_api_key,
            max_refinement_iterations=3,
            model=config.default_model,
            verify_ssl=config.verify_ssl,
        )
        # LLM client for LLM-as-judge evaluations
        import httpx
        http_client = httpx.Client(verify=config.verify_ssl) if not config.verify_ssl else None
        self.llm_client = Anthropic(api_key=config.anthropic_api_key, http_client=http_client)
        self.evaluation_results: dict[str, Any] = {}

    async def evaluate_research_query(
        self,
        query: str,
        query_id: str,
    ) -> dict[str, Any]:
        """Execute and evaluate a research query.

        Args:
            query: Research question
            query_id: Unique identifier for this query

        Returns:
            Evaluation results dictionary
        """
        logger.info(f"Evaluating query: {query_id}")
        logger.info(f"Question: {query}")

        start_time = datetime.now()

        # Execute research
        try:
            result = await self.orchestrator.research(
                research_question=query,
                max_sources_per_query=5,
            )
        except Exception as e:
            logger.error(f"Research execution failed: {e}")
            return {
                "query_id": query_id,
                "query": query,
                "status": "FAILED",
                "error": str(e),
                "timestamp": start_time.isoformat(),
            }

        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()

        # Evaluate results
        evaluation = {
            "query_id": query_id,
            "query": query,
            "status": result.status.upper() if hasattr(result.status, 'upper') else str(result.status).upper(),
            "execution_time_seconds": execution_time,
            "timestamp": start_time.isoformat(),
            "sources_count": len(result.sources),
            "refinement_iterations": result.metadata.get("refinement_iterations", 0),
            "editor_approved": result.metadata.get("editor_approved", False),
        }

        if result.status == TaskStatus.COMPLETED or str(result.status) == "completed":
            # Evaluate sources
            source_eval = self._evaluate_sources(result.sources)
            evaluation["source_evaluation"] = source_eval

            # Evaluate synthesis quality using LLM-as-judge
            synthesis_eval = await self._evaluate_synthesis_quality(
                query=query,
                result_content=result.content,
                sources=result.sources,
            )
            evaluation["synthesis_evaluation"] = synthesis_eval

            # Overall assessment
            evaluation["overall_status"] = self._determine_overall_status(
                source_eval, synthesis_eval, result
            )
        else:
            evaluation["overall_status"] = "FAIL"
            evaluation["error"] = result.error

        return evaluation

    def _evaluate_sources(self, sources: list[Source]) -> dict[str, Any]:
        """Evaluate source quality using objective metrics.

        Args:
            sources: List of sources to evaluate

        Returns:
            Source evaluation metrics
        """
        if not sources:
            return {
                "total_sources": 0,
                "authoritative_percentage": 0.0,
                "status": "FAIL",
                "message": "No sources found",
            }

        # Separate by source type
        web_sources = [s for s in sources if s.source_type == "web"]
        arxiv_sources = [s for s in sources if s.source_type == "arxiv"]

        # Evaluate web sources for domain quality
        authoritative_count = 0
        domain_breakdown = {}

        for source in web_sources:
            domain = self._extract_domain(source.url)
            domain_breakdown[domain] = domain_breakdown.get(domain, 0) + 1

            if self._is_authoritative_domain(domain):
                authoritative_count += 1

        # Calculate percentages
        total_web = len(web_sources)
        auth_percentage = (authoritative_count / total_web * 100) if total_web > 0 else 0

        # Evaluate arxiv sources for recency
        arxiv_eval = self._evaluate_arxiv_sources(arxiv_sources)

        # Determine status
        status = "PASS"
        warnings = []

        if auth_percentage < 50 and total_web > 0:
            status = "WARNING"
            warnings.append(f"Only {auth_percentage:.1f}% of web sources are from authoritative domains (threshold: 50%)")

        if arxiv_eval.get("status") == "WARNING":
            if status == "PASS":
                status = "WARNING"
            warnings.extend(arxiv_eval.get("warnings", []))

        return {
            "total_sources": len(sources),
            "web_sources": total_web,
            "arxiv_sources": len(arxiv_sources),
            "authoritative_count": authoritative_count,
            "authoritative_percentage": auth_percentage,
            "domain_breakdown": domain_breakdown,
            "arxiv_evaluation": arxiv_eval,
            "status": status,
            "warnings": warnings,
        }

    def _evaluate_arxiv_sources(self, arxiv_sources: list[Source]) -> dict[str, Any]:
        """Evaluate arxiv sources for recency and relevance.

        Args:
            arxiv_sources: List of arxiv sources

        Returns:
            Arxiv evaluation metrics
        """
        if not arxiv_sources:
            return {
                "total_papers": 0,
                "recent_papers_count": 0,
                "recent_papers_percentage": 0.0,
                "status": "N/A",
            }

        # Count papers from last 2 years
        current_year = datetime.now().year
        recent_count = 0
        year_distribution = {}

        for source in arxiv_sources:
            if source.publication_date:
                try:
                    year = int(source.publication_date[:4])
                    year_distribution[year] = year_distribution.get(year, 0) + 1
                    if year >= current_year - 2:
                        recent_count += 1
                except (ValueError, IndexError):
                    pass

        recent_percentage = (recent_count / len(arxiv_sources) * 100)

        status = "PASS"
        warnings = []

        if recent_percentage < 40:
            status = "WARNING"
            warnings.append(f"Only {recent_percentage:.1f}% of papers are from last 2 years (threshold: 40%)")

        return {
            "total_papers": len(arxiv_sources),
            "recent_papers_count": recent_count,
            "recent_papers_percentage": recent_percentage,
            "year_distribution": year_distribution,
            "status": status,
            "warnings": warnings,
        }

    async def _evaluate_synthesis_quality(
        self,
        query: str,
        result_content: str,
        sources: list[Source],
    ) -> dict[str, Any]:
        """Evaluate synthesis quality using LLM-as-judge.

        Args:
            query: Original research query
            result_content: Generated research content
            sources: Sources used in research

        Returns:
            Synthesis quality evaluation
        """
        # Create sources summary for context
        sources_summary = "\n".join([
            f"- {s.title} ({s.source_type}): {s.url}"
            for s in sources[:10]  # Limit to first 10 for token management
        ])

        evaluation_prompt = f"""Evaluate this research synthesis on a scale of 1-5 for each dimension:

Research Question: {query}

Generated Research Content:
{result_content[:6000]}  # Truncate if too long

Sources Used ({len(sources)} total):
{sources_summary}

Evaluate on these dimensions (1=poor, 5=excellent):

1. **Accuracy** (1=hallucinations/errors, 5=perfectly faithful to likely source content)
2. **Completeness** (1=missing key info, 5=all critical points covered)
3. **Coherence** (1=disjointed/confusing, 5=excellent logical flow)
4. **Relevance** (1=off-topic, 5=directly addresses question)
5. **Source Usage** (1=poor citation/integration, 5=excellent source integration)

Provide your evaluation in this EXACT JSON format:
{{
    "accuracy": <score 1-5>,
    "accuracy_justification": "<brief explanation>",
    "completeness": <score 1-5>,
    "completeness_justification": "<brief explanation>",
    "coherence": <score 1-5>,
    "coherence_justification": "<brief explanation>",
    "relevance": <score 1-5>,
    "relevance_justification": "<brief explanation>",
    "source_usage": <score 1-5>,
    "source_usage_justification": "<brief explanation>",
    "overall_assessment": "<1-2 sentence summary>",
    "strengths": ["<strength 1>", "<strength 2>"],
    "weaknesses": ["<weakness 1>", "<weakness 2>"]
}}

Return ONLY the JSON, no other text."""

        try:
            response = self.llm_client.messages.create(
                model=self.config.default_model,
                max_tokens=2048,
                temperature=0.3,  # Lower temperature for more consistent evaluation
                messages=[{"role": "user", "content": evaluation_prompt}]
            )

            response_text = response.content[0].text

            # Extract JSON from response
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1

            if json_start >= 0 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                eval_result = json.loads(json_str)

                # Calculate average score
                scores = [
                    eval_result.get("accuracy", 0),
                    eval_result.get("completeness", 0),
                    eval_result.get("coherence", 0),
                    eval_result.get("relevance", 0),
                    eval_result.get("source_usage", 0),
                ]
                avg_score = sum(scores) / len(scores) if scores else 0

                eval_result["average_score"] = avg_score

                # Determine status
                if avg_score >= 4.0 and min(scores) >= 3.5:
                    eval_result["status"] = "PASS"
                elif avg_score >= 3.0:
                    eval_result["status"] = "WARNING"
                else:
                    eval_result["status"] = "FAIL"

                return eval_result
            else:
                logger.error("Could not extract JSON from LLM response")
                return {"status": "ERROR", "error": "JSON extraction failed"}

        except Exception as e:
            logger.error(f"LLM-as-judge evaluation failed: {e}")
            return {"status": "ERROR", "error": str(e)}

    def _determine_overall_status(
        self,
        source_eval: dict[str, Any],
        synthesis_eval: dict[str, Any],
        result: AgentResult,
    ) -> str:
        """Determine overall evaluation status.

        Args:
            source_eval: Source evaluation results
            synthesis_eval: Synthesis evaluation results
            result: Agent result

        Returns:
            Overall status: PASS, WARNING, or FAIL
        """
        statuses = [
            source_eval.get("status", "FAIL"),
            synthesis_eval.get("status", "FAIL"),
        ]

        if "FAIL" in statuses:
            return "FAIL"
        elif "ERROR" in statuses:
            return "ERROR"
        elif "WARNING" in statuses:
            return "WARNING"
        else:
            return "PASS"

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL.

        Args:
            url: URL to parse

        Returns:
            Domain string
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            # Remove www. prefix
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except Exception:
            return "unknown"

    def _is_authoritative_domain(self, domain: str) -> bool:
        """Check if domain is in authoritative list.

        Args:
            domain: Domain to check

        Returns:
            True if authoritative
        """
        # Check exact match
        if domain in AUTHORITATIVE_DOMAINS:
            return True

        # Check if any authoritative domain is a suffix
        # (e.g., "cs.stanford.edu" should match "stanford.edu")
        for auth_domain in AUTHORITATIVE_DOMAINS:
            if domain.endswith("." + auth_domain) or domain == auth_domain:
                return True

        return False

    def generate_report(self, evaluations: list[dict[str, Any]]) -> str:
        """Generate comprehensive evaluation report.

        Args:
            evaluations: List of evaluation results

        Returns:
            Markdown-formatted report
        """
        report = ["# Multi-Agent Research System Evaluation Report\n"]
        report.append(f"**Evaluation Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append(f"**Model:** {self.config.default_model}\n")
        report.append(f"**Queries Evaluated:** {len(evaluations)}\n")

        # Executive Summary
        report.append("\n## Executive Summary\n")

        pass_count = sum(1 for e in evaluations if e.get("overall_status") == "PASS")
        warning_count = sum(1 for e in evaluations if e.get("overall_status") == "WARNING")
        fail_count = sum(1 for e in evaluations if e.get("overall_status") in ["FAIL", "FAILED"])

        report.append(f"- **PASS:** {pass_count}/{len(evaluations)}\n")
        report.append(f"- **WARNING:** {warning_count}/{len(evaluations)}\n")
        report.append(f"- **FAIL:** {fail_count}/{len(evaluations)}\n")

        overall_status = "PASS" if fail_count == 0 and warning_count == 0 else (
            "NEEDS ATTENTION" if fail_count == 0 else "FAIL"
        )
        report.append(f"\n**Overall System Status:** {overall_status}\n")

        # Detailed Results
        report.append("\n## Detailed Evaluation Results\n")

        for i, eval_result in enumerate(evaluations, 1):
            report.append(f"\n### Query {i}: {eval_result['query_id']}\n")
            report.append(f"**Question:** {eval_result['query']}\n\n")
            report.append(f"**Status:** {eval_result['overall_status']}\n")
            report.append(f"**Execution Time:** {eval_result.get('execution_time_seconds', 0):.1f} seconds\n")
            report.append(f"**Sources Found:** {eval_result.get('sources_count', 0)}\n")
            report.append(f"**Refinement Iterations:** {eval_result.get('refinement_iterations', 0)}\n")
            report.append(f"**Editor Approved:** {eval_result.get('editor_approved', False)}\n")

            # Source Evaluation
            if "source_evaluation" in eval_result:
                se = eval_result["source_evaluation"]
                report.append(f"\n#### Source Quality Evaluation\n")
                report.append(f"- **Status:** {se.get('status', 'N/A')}\n")
                report.append(f"- **Web Sources:** {se.get('web_sources', 0)}\n")
                report.append(f"- **Arxiv Sources:** {se.get('arxiv_sources', 0)}\n")
                report.append(f"- **Authoritative Domains:** {se.get('authoritative_count', 0)}/{se.get('web_sources', 0)} ({se.get('authoritative_percentage', 0):.1f}%)\n")

                if se.get("warnings"):
                    report.append(f"\n**Warnings:**\n")
                    for warning in se["warnings"]:
                        report.append(f"- {warning}\n")

                # Domain breakdown
                if se.get("domain_breakdown"):
                    report.append(f"\n**Domain Distribution:**\n")
                    for domain, count in sorted(se["domain_breakdown"].items(), key=lambda x: x[1], reverse=True)[:10]:
                        auth_marker = " [AUTHORITATIVE]" if self._is_authoritative_domain(domain) else ""
                        report.append(f"- {domain}: {count}{auth_marker}\n")

            # Synthesis Evaluation
            if "synthesis_evaluation" in eval_result:
                synth = eval_result["synthesis_evaluation"]
                if synth.get("status") != "ERROR":
                    report.append(f"\n#### Synthesis Quality (LLM-as-Judge)\n")
                    report.append(f"- **Status:** {synth.get('status', 'N/A')}\n")
                    report.append(f"- **Average Score:** {synth.get('average_score', 0):.2f}/5.00\n")
                    report.append(f"- **Accuracy:** {synth.get('accuracy', 0)}/5 - {synth.get('accuracy_justification', '')}\n")
                    report.append(f"- **Completeness:** {synth.get('completeness', 0)}/5 - {synth.get('completeness_justification', '')}\n")
                    report.append(f"- **Coherence:** {synth.get('coherence', 0)}/5 - {synth.get('coherence_justification', '')}\n")
                    report.append(f"- **Relevance:** {synth.get('relevance', 0)}/5 - {synth.get('relevance_justification', '')}\n")
                    report.append(f"- **Source Usage:** {synth.get('source_usage', 0)}/5 - {synth.get('source_usage_justification', '')}\n")

                    report.append(f"\n**Overall Assessment:** {synth.get('overall_assessment', 'N/A')}\n")

                    if synth.get("strengths"):
                        report.append(f"\n**Strengths:**\n")
                        for strength in synth["strengths"]:
                            report.append(f"- {strength}\n")

                    if synth.get("weaknesses"):
                        report.append(f"\n**Weaknesses:**\n")
                        for weakness in synth["weaknesses"]:
                            report.append(f"- {weakness}\n")

        # Aggregate Metrics
        report.append("\n## Aggregate Performance Metrics\n")

        # Average execution time
        avg_time = sum(e.get("execution_time_seconds", 0) for e in evaluations) / len(evaluations) if evaluations else 0
        report.append(f"- **Average Execution Time:** {avg_time:.1f} seconds\n")

        # Average source counts
        avg_sources = sum(e.get("sources_count", 0) for e in evaluations) / len(evaluations) if evaluations else 0
        report.append(f"- **Average Sources per Query:** {avg_sources:.1f}\n")

        # Average authoritative percentage
        auth_percentages = [
            e.get("source_evaluation", {}).get("authoritative_percentage", 0)
            for e in evaluations
            if "source_evaluation" in e
        ]
        avg_auth = sum(auth_percentages) / len(auth_percentages) if auth_percentages else 0
        report.append(f"- **Average Authoritative Source Percentage:** {avg_auth:.1f}%\n")

        # Average synthesis scores
        synth_scores = [
            e.get("synthesis_evaluation", {}).get("average_score", 0)
            for e in evaluations
            if "synthesis_evaluation" in e and e.get("synthesis_evaluation", {}).get("status") != "ERROR"
        ]
        avg_synth = sum(synth_scores) / len(synth_scores) if synth_scores else 0
        report.append(f"- **Average Synthesis Quality Score:** {avg_synth:.2f}/5.00\n")

        # Recommendations
        report.append("\n## Recommendations\n")

        recommendations = []

        if avg_auth < 50:
            recommendations.append(
                f"**CRITICAL:** Average authoritative source percentage ({avg_auth:.1f}%) is below the 50% threshold. "
                "Consider improving web search tool configuration or adding domain filtering."
            )

        if avg_synth < 4.0:
            recommendations.append(
                f"**IMPORTANT:** Average synthesis quality score ({avg_synth:.2f}/5.00) is below the 4.0 threshold. "
                "Review synthesizer agent prompts and consider adjusting temperature or max_tokens."
            )

        # Check for editor approval rates
        approval_rate = sum(1 for e in evaluations if e.get("editor_approved")) / len(evaluations) * 100 if evaluations else 0
        if approval_rate < 50:
            recommendations.append(
                f"**ATTENTION:** Editor approval rate is {approval_rate:.0f}%. "
                "Review editor agent criteria and consider adjusting refinement iteration limits."
            )

        if not recommendations:
            recommendations.append("System performance is within acceptable thresholds. Continue monitoring for consistency.")

        for i, rec in enumerate(recommendations, 1):
            report.append(f"\n{i}. {rec}\n")

        return "".join(report)

    async def cleanup(self):
        """Clean up resources."""
        await self.orchestrator.cleanup()


async def main():
    """Run comprehensive system evaluation."""
    print("=" * 80)
    print("Multi-Agent Research System Evaluation")
    print("=" * 80)

    # Load configuration
    try:
        config = Config()
    except Exception as e:
        print(f"\nError loading configuration: {e}")
        print("\nPlease ensure you have:")
        print("1. Created a .env file (copy from .env.example)")
        print("2. Added your ANTHROPIC_API_KEY")
        print("3. Optionally added your TAVILY_API_KEY")
        return

    # Initialize evaluator
    print("\nInitializing system evaluator...")
    evaluator = SystemEvaluator(config)

    # Define test queries
    test_queries = [
        {
            "id": "query_1_aging",
            "query": "What are the latest developments in human aging and tools available to reduce or reverse aging?",
        },
        {
            "id": "query_2_llm_agents",
            "query": "What are the latest developments in large language model agents and their applications in autonomous research and information synthesis?",
        },
    ]

    print(f"\nEvaluating {len(test_queries)} research queries...\n")

    # Execute evaluations
    all_evaluations = []

    for i, test_query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"Evaluating Query {i}/{len(test_queries)}: {test_query['id']}")
        print(f"{'='*80}\n")

        evaluation = await evaluator.evaluate_research_query(
            query=test_query["query"],
            query_id=test_query["id"],
        )

        all_evaluations.append(evaluation)

        print(f"\nQuery {i} Status: {evaluation.get('overall_status')}")
        print(f"Execution Time: {evaluation.get('execution_time_seconds', 0):.1f} seconds")
        print(f"Sources: {evaluation.get('sources_count', 0)}")

    # Generate comprehensive report
    print(f"\n{'='*80}")
    print("Generating Evaluation Report")
    print(f"{'='*80}\n")

    report = evaluator.generate_report(all_evaluations)

    # Save report
    report_file = Path("evaluation_report.md")
    report_file.write_text(report)
    print(f"Comprehensive report saved to: {report_file.absolute()}")

    # Save raw evaluation data
    data_file = Path("evaluation_data.json")
    data_file.write_text(json.dumps(all_evaluations, indent=2, default=str))
    print(f"Raw evaluation data saved to: {data_file.absolute()}")

    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}\n")
    print(report.split("## Aggregate Performance Metrics")[1].split("## Recommendations")[0])

    # Cleanup
    await evaluator.cleanup()
    print("\nEvaluation complete!")


if __name__ == "__main__":
    asyncio.run(main())

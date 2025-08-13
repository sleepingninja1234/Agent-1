from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, Dict

# Import the nodes
from seo_swarm.agents.seo_analyzer import seo_analyzer_node
from seo_swarm.agents.seo_suggester import seo_suggester_node

class SEOAgentState(TypedDict):
    """
    Represents the state for the SEO Agent LangGraph.
    """
    url: str
    seo_report: Optional[Dict]
    suggestions: Optional[Dict]

# Define the graph
workflow = StateGraph(SEOAgentState)

# Add nodes
workflow.add_node("analyze", seo_analyzer_node)
workflow.add_node("suggest", seo_suggester_node)

# Define the sequence
workflow.set_entry_point("analyze")
workflow.add_edge("analyze", "suggest")
workflow.add_edge("suggest", END)

# Compile the graph
app = workflow.compile()

if __name__ == "__main__":
    # Example usage of the compiled graph
    # This part is for demonstration and can be expanded into a proper CLI/API
    print("LangGraph SEO Agent CLI")
    test_url = input("Enter URL to analyze (e.g., https://www.example.com): ").strip()

    if test_url:
        print(f"Running SEO analysis and suggestion for: {test_url}")
        initial_state = {"url": test_url, "seo_report": None, "suggestions": None}
        final_state = app.invoke(initial_state)

        print("\n--- Final State ---")
        print(f"URL: {final_state.get('url')}")
        print("\nSEO Report:")
        seo_report = final_state.get('seo_report')
        if seo_report and "error" in seo_report:
            print(f"  Error: {seo_report['error']}")
        elif seo_report:
            # Print a summary of the SEO report
            print(f"  Title: {seo_report.get('title')}")
            print(f"  Meta Description: {seo_report.get('meta_description')}")
            print(f"  H1 Count: {seo_report.get('h1_count')}")
            print(f"  Word Count: {seo_report.get('word_count')}")
            print(f"  Issues: {len(seo_report.get('issues', []))}")
        else:
            print("  No SEO report generated.")

        print("\nSuggestions:")
        suggestions = final_state.get('suggestions')
        if suggestions and "error" in suggestions:
            print(f"  Error: {suggestions['error']}")
        elif suggestions:
            # Print a summary of suggestions
            for area, data in suggestions.items():
                print(f"  {area.replace('_', ' ').title()}:")
                if data.get('rationale'):
                    print(f"    Rationale: {data['rationale']}")
                if data.get('examples'):
                    print(f"    Examples: {data['examples']}")
                if data.get('next_actions'):
                    print(f"    Next Actions: {data['next_actions']}")
        else:
            print("  No suggestions generated.")
    else:
        print("No URL provided. Exiting.")

import os
import json
import argparse
from typing import Dict, Optional, TypedDict

import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")
genai.configure(api_key=GEMINI_API_KEY)

# --- Configuration Constants ---
DEFAULT_MODEL = "gemini-1.5-flash"

class SEOSuggesterState(TypedDict):
    """
    Represents the state for the SEO Suggester LangGraph node.
    """
    url: str
    seo_report: Dict
    suggestions: Optional[Dict]

def suggest_improvements(seo_report: Dict) -> Dict:
    """
    Generates SEO improvement suggestions based on an SEO analysis report.

    Args:
        seo_report: A dictionary containing the SEO analysis report.

    Returns:
        A dictionary with structured SEO suggestions.
    """
    model = genai.GenerativeModel(DEFAULT_MODEL)

    # Construct the prompt for the Gemini model
    prompt_parts = [
        "You are a highly experienced SEO expert. Your task is to analyze the provided SEO report for a webpage and generate actionable, structured improvement suggestions. "
        "For each suggestion area, provide a concise rationale, concrete rewrite examples (if applicable, e.g., improved title <=60 chars, meta description 150-160 chars), and bulleted 'next actions'. "
        "Be robust and provide suggestions even if some fields are missing from the report. "
        "The output MUST be a JSON object with the following top-level keys: 'title', 'meta_description', 'headings', 'content_depth', 'images_alt', 'links_internal', 'canonical_robots', 'social_tags', 'schema'. "
        "Each of these keys should map to an object with 'rationale', 'examples' (list of strings), and 'next_actions' (list of strings). If no suggestions are needed for an area, provide an empty list for examples and next_actions."
        "\n\nSEO Report:\n" + json.dumps(seo_report, indent=2),
        "\n\nGenerate the structured SEO improvement suggestions in JSON format:",
    ]

    try:
        response = model.generate_content(prompt_parts, generation_config=genai.types.GenerationConfig(response_mime_type="application/json"))
        # Assuming the model returns a JSON string directly
        suggestions = json.loads(response.text)
        return suggestions
    except Exception as e:
        print(f"Error generating suggestions: {e}")
        return {"error": f"Failed to generate suggestions: {e}"}

def seo_suggester_node(state: SEOSuggesterState) -> SEOSuggesterState:
    """
    LangGraph-compatible node function for SEO suggestion generation.

    Args:
        state: The current state of the graph, expected to contain 'seo_report'.

    Returns:
        An updated state dictionary with 'suggestions'.
    """
    seo_report = state.get("seo_report")
    if not seo_report:
        return {"suggestions": {"error": "SEO report not found in state."}}

    suggestions = suggest_improvements(seo_report)
    return {"suggestions": suggestions}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SEO suggestions from an SEO analysis report.")
    parser.add_argument("--in", dest="input_file", required=True, help="Path to the input SEO report JSON file.")
    parser.add_argument("--out", dest="output_file", required=True, help="Path to the output suggestions JSON file.")

    args = parser.parse_args()

    input_path = args.input_file
    output_path = args.output_file

    # Read the SEO report
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            seo_report_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file not found at {input_path}")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {input_path}")
        exit(1)

    print(f"Generating suggestions for report from {input_path}...")
    suggestions_data = suggest_improvements(seo_report_data)

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Write the suggestions
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(suggestions_data, f, indent=2)
        print(f"Suggestions successfully written to {output_path}")
    except IOError as e:
        print(f"Error writing output file to {output_path}: {e}")
        exit(1)


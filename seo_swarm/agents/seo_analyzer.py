import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from typing import Dict, List, Optional, TypedDict
from urllib.parse import urlparse, urljoin

# Load environment variables from .env file
load_dotenv()

class SEOAnalyzerState(TypedDict):
    """
    Represents the state for the SEO Analyzer LangGraph node.
    """
    url: str
    seo_report: Optional[Dict]

def fetch_page(url: str) -> Optional[str]:
    """
    Fetches the HTML content of a given URL.

    Args:
        url: The URL to fetch.

    Returns:
        The HTML content as a string, or None if an error occurs.
    """
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return None

def analyze_seo(html: str, url: str) -> Dict:
    """
    Analyzes the SEO aspects of an HTML page.

    Args:
        html: The HTML content of the page.
        url: The URL of the page.

    Returns:
        A dictionary containing various SEO metrics and detected issues.
    """
    soup = BeautifulSoup(html, "lxml")
    report: Dict = {
        "url": url,
        "title": None,
        "title_length": 0,
        "title_length_ok": False,
        "meta_description": None,
        "meta_description_length": 0,
        "meta_description_ok": False,
        "h1_count": 0,
        "h1_texts": [],
        "h2_count": 0,
        "h3_count": 0,
        "word_count": 0,
        "image_count": 0,
        "images_with_alt": 0,
        "images_alt_coverage_pct": 0.0,
        "internal_links": 0,
        "external_links": 0,
        "canonical_url": None,
        "robots_meta": None,
        "og_tags_present": False,
        "ld_json_present": False,
        "lang_attr": None,
        "issues": [],
    }

    # Title
    title_tag = soup.find("title")
    if title_tag:
        report["title"] = title_tag.string.strip() if title_tag.string else ""
        report["title_length"] = len(report["title"])
        if 50 <= report["title_length"] <= 60:
            report["title_length_ok"] = True
        else:
            report["issues"].append(f"Title length ({report['title_length']} chars) is not ideal (50-60 chars).")
    else:
        report["issues"].append("Missing <title> tag.")

    # Meta Description
    meta_description_tag = soup.find("meta", attrs={"name": "description"})
    if meta_description_tag:
        report["meta_description"] = meta_description_tag.get("content", "").strip()
        report["meta_description_length"] = len(report["meta_description"])
        if 120 <= report["meta_description_length"] <= 160:
            report["meta_description_ok"] = True
        else:
            report["issues"].append(f"Meta description length ({report['meta_description_length']} chars) is not ideal (120-160 chars).")
    else:
        report["issues"].append("Missing meta description.")

    # Headings
    h1_tags = soup.find_all("h1")
    report["h1_count"] = len(h1_tags)
    report["h1_texts"] = [h1.get_text().strip() for h1 in h1_tags]
    if report["h1_count"] == 0:
        report["issues"].append("Missing H1 heading.")
    elif report["h1_count"] > 1:
        report["issues"].append(f"Multiple H1 headings found ({report['h1_count']}). Only one is recommended.")

    report["h2_count"] = len(soup.find_all("h2"))
    report["h3_count"] = len(soup.find_all("h3"))

    # Word Count (visible text)
    for script_or_style in soup(["script", "style"]):
        script_or_style.extract()  # Remove script and style tags
    text = soup.get_text()
    words = text.split()
    report["word_count"] = len(words)
    if report["word_count"] < 200: # Arbitrary low word count threshold
        report["issues"].append(f"Low word count detected ({report['word_count']} words). Consider adding more content.")


    # Images and Alt Text
    images = soup.find_all("img")
    report["image_count"] = len(images)
    for img in images:
        if img.get("alt"):
            report["images_with_alt"] += 1
    if report["image_count"] > 0:
        report["images_alt_coverage_pct"] = (report["images_with_alt"] / report["image_count"]) * 100
        if report["images_alt_coverage_pct"] < 80: # Arbitrary low alt coverage threshold
            report["issues"].append(f"Low image alt text coverage ({report['images_alt_coverage_pct']:.2f}%). Improve accessibility.")
    elif report["image_count"] == 0 and report["word_count"] > 0:
        report["issues"].append("No images found on the page.")


    # Links
    parsed_url = urlparse(url)
    base_netloc = parsed_url.netloc
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        full_url = urljoin(url, href)
        parsed_full_url = urlparse(full_url)

        if parsed_full_url.netloc == base_netloc:
            report["internal_links"] += 1
        elif parsed_full_url.netloc: # Check if netloc exists (i.e., not a relative path or fragment)
            report["external_links"] += 1

    # Canonical URL
    canonical_link = soup.find("link", rel="canonical")
    if canonical_link:
        report["canonical_url"] = canonical_link.get("href")
    else:
        report["issues"].append("Missing canonical URL.")

    # Robots Meta
    robots_meta = soup.find("meta", attrs={"name": "robots"})
    if robots_meta:
        report["robots_meta"] = robots_meta.get("content")
    else:
        report["issues"].append("Missing robots meta tag.")

    # Open Graph Tags
    og_tags = soup.find_all("meta", property=lambda x: x and x.startswith("og:"))
    if og_tags:
        report["og_tags_present"] = True
    else:
        report["issues"].append("Missing Open Graph (OG) tags.")

    # LD+JSON (Schema Markup)
    ld_json_script = soup.find("script", type="application/ld+json")
    if ld_json_script:
        report["ld_json_present"] = True
    else:
        report["issues"].append("Missing LD+JSON (Schema Markup).")

    # Lang Attribute
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        report["lang_attr"] = html_tag.get("lang")
    else:
        report["issues"].append("Missing 'lang' attribute in <html> tag.")

    return report

def seo_analyzer_node(state: SEOAnalyzerState) -> SEOAnalyzerState:
    """
    LangGraph-compatible node function for SEO analysis.

    Args:
        state: The current state of the graph, expected to contain a 'url'.

    Returns:
        An updated state dictionary with 'seo_report'.
    """
    url = state.get("url")
    if not url:
        return {"seo_report": {"error": "URL not found in state."}}

    html_content = fetch_page(url)
    if html_content is None:
        return {"seo_report": {"error": f"Failed to fetch content for {url}"}}

    try:
        seo_report = analyze_seo(html_content, url)
        return {"seo_report": seo_report}
    except Exception as e:
        return {"seo_report": {"error": f"Failed to analyze SEO for {url}: {e}"}}

if __name__ == "__main__":
    # Example CLI usage
    print("SEO Analyzer CLI")
    test_url = input("Enter URL to analyze (e.g., https://www.google.com): ").strip()

    if test_url:
        print(f"Fetching and analyzing: {test_url}")
        # Simulate the node behavior for CLI
        initial_state: SEOAnalyzerState = {"url": test_url, "seo_report": None}
        result_state = seo_analyzer_node(initial_state)

        report = result_state.get("seo_report")
        if report:
            if "error" in report:
                print(f"Analysis Error: {report['error']}")
            else:
                print("\n--- SEO Report ---")
                for key, value in report.items():
                    if key == "issues" and value:
                        print("\nIssues Found:")
                        for issue in value:
                            print(f"  - {issue}")
                    elif isinstance(value, list) and key not in ["h1_texts"]:
                        print(f"{key.replace('_', ' ').title()}: {', '.join(map(str, value))}")
                    else:
                        print(f"{key.replace('_', ' ').title()}: {value}")
        else:
            print("No SEO report generated.")
    else:
        print("No URL provided. Exiting.")

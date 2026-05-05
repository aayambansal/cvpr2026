import requests, json, time
import xml.etree.ElementTree as ET

def search_arxiv(query, max_results=5):
    """Search arXiv by query"""
    url = f"http://export.arxiv.org/api/query?search_query=all:{query}&max_results={max_results}&sortBy=relevance"
    r = requests.get(url, timeout=15)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    root = ET.fromstring(r.text)
    results = []
    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
        arxiv_id = entry.find('atom:id', ns).text.split('/')[-1].split('v')[0]
        published = entry.find('atom:published', ns).text[:4]
        results.append({"title": title, "authors": ", ".join(authors[:4]), "year": published, "arxiv_id": arxiv_id})
    return results

queries = [
    "HallusionBench GPT-4V image-context reasoning benchmark",
    "overconfidence hallucination vision language model",
    "calibration error large language models verbalized confidence",
    "dual process theory System 1 System 2 neural network",
    "Kahneman thinking fast slow machine learning",
    "self-reflection prompting vision language model reasoning",
    "confidence calibration GPT-4V Gemini visual question answering",
]

for q in queries:
    print(f"\n=== QUERY: {q} ===")
    try:
        results = search_arxiv(q, 5)
        for r in results:
            print(f"  [{r['year']}] {r['arxiv_id']}: {r['title'][:100]}")
            print(f"    Authors: {r['authors']}")
    except Exception as e:
        print(f"  ERROR: {e}")
    time.sleep(1)

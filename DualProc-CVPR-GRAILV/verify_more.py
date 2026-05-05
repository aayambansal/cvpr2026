import requests, json, time, sys
import xml.etree.ElementTree as ET

def fetch_arxiv(arxiv_id):
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            ns = {'atom': 'http://www.w3.org/2005/Atom'}
            root = ET.fromstring(r.text)
            entry = root.find('atom:entry', ns)
            if entry is not None:
                title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
                authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
                published = entry.find('atom:published', ns).text[:4]
                return {"status": "OK", "title": title, "authors": ", ".join(authors), "year": published, "arxiv_id": arxiv_id}
    except Exception as e:
        return {"status": f"ERROR: {e}", "arxiv_id": arxiv_id}
    return {"status": "NOT_FOUND", "arxiv_id": arxiv_id}

# Verify HallusionBench correct ID and find additional papers
additional_papers = [
    # HallusionBench - try correct ID
    "2310.14566",  # possible correct ID for HallusionBench
    "2310.16520",  # another possible
    # Additional papers to search
    "2311.16502",  # Evaluating GPT-4V
    "2401.14295",  # Demystifying Chains Trees Graphs of Thoughts
    "2307.09009",  # Calibration of LLMs
    "2407.18122",  # possible VLM confidence paper  
    "2305.14975",  # Self-Evaluation Guided Beam Search
    "2312.09245",  # VLM hallucination survey
    "2406.10400",  # Self-Reflection LLMs safer
    "2506.17913",  # CogniGUI
    "2505.01997",  # Restoring Calibration Aligned LLMs
    "2310.12397",  # Verbalized Machine Learning
    "2309.17012",  # Confidence in LLM
    "2302.12246",  # Kahneman vs Machines
]

for pid in additional_papers:
    r = fetch_arxiv(pid)
    print(f"[{r['status'][:2]}] {pid}: {r.get('title','')[:100]}")
    time.sleep(0.5)

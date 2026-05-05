import requests, json, time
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
                return {"title": title, "authors": authors, "year": published, "arxiv_id": arxiv_id}
    except:
        pass
    return None

# Additional papers to verify and add
papers_to_check = [
    "2310.14566",  # HallusionBench (confirmed above)
    "2310.16045",  # Woodpecker hallucination correction
    "2311.16502",  # MMMU benchmark
    "2311.07397",  # Hallucination survey VLMs (possible)
    "2309.01219",  # Survey of Hallucination in LLMs
    "2305.20050",  # Zero-shot CoT (Kojima et al)
    "2203.02155",  # Self-consistency (Wang et al)
    "2312.17661",  # Kahneman-inspired approach (possible)
    "2310.01798",  # Self-Evaluation (possible)
    "2304.10592",  # MiniGPT-4 or LLaVA paper
    "2310.03744",  # LLaVA-1.5
    "2304.08485",  # Visual Instruction Tuning (LLaVA)
]

for pid in papers_to_check:
    r = fetch_arxiv(pid)
    if r:
        print(f"[OK] {pid}: {r['title'][:100]}")
        print(f"     Authors: {', '.join(r['authors'][:4])}")
        print(f"     Year: {r['year']}")
    else:
        print(f"[--] {pid}: NOT FOUND or ERROR")
    time.sleep(1.5)  # Longer delay to avoid rate limiting

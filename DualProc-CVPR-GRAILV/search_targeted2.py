import requests, json, time, urllib.parse
import xml.etree.ElementTree as ET

def search_arxiv(query, max_results=5):
    """Search arXiv by query"""
    encoded = urllib.parse.quote(query)
    url = f"http://export.arxiv.org/api/query?search_query=all:{encoded}&max_results={max_results}&sortBy=relevance"
    r = requests.get(url, timeout=15)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    root = ET.fromstring(r.text)
    results = []
    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
        arxiv_id = entry.find('atom:id', ns).text.split('/')[-1].split('v')[0]
        published = entry.find('atom:published', ns).text[:4]
        results.append({"title": title, "authors": ", ".join(authors[:5]), "year": published, "arxiv_id": arxiv_id})
    return results

def fetch_arxiv_id(arxiv_id):
    """Fetch single arXiv paper"""
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    r = requests.get(url, timeout=15)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    root = ET.fromstring(r.text)
    entry = root.find('atom:entry', ns)
    if entry is not None:
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
        published = entry.find('atom:published', ns).text[:4]
        return {"title": title, "authors": ", ".join(authors[:5]), "year": published, "arxiv_id": arxiv_id}
    return None

queries = [
    ("HallusionBench", 3),
    ("overconfidence+hallucination+vision+language", 3),
    ("calibration+vision+language+model+ECE", 3),
    ("dual+process+System+1+System+2+LLM", 3),
    ("thinking+fast+slow+neural+network", 3),
]

for q, n in queries:
    print(f"\n=== {q} ===")
    try:
        results = search_arxiv(q, n)
        for r in results:
            print(f"  [{r['year']}] {r['arxiv_id']}: {r['title'][:100]}")
    except Exception as e:
        print(f"  ERROR: {e}")
    time.sleep(1)

# Also try specific IDs that might be HallusionBench  
print("\n=== SPECIFIC IDs ===")
for aid in ["2310.14566", "2310.14999", "2310.14845"]:
    r = fetch_arxiv_id(aid)
    if r:
        print(f"  [{r['year']}] {aid}: {r['title'][:100]}")
    else:
        print(f"  NOT FOUND: {aid}")
    time.sleep(0.5)

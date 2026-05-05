import requests, json, time, sys

def fetch_crossref(doi):
    """Fetch metadata from CrossRef API"""
    url = f"https://api.crossref.org/works/{doi}"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "CVPRWorkshopReview/1.0 (mailto:research@example.com)"})
        if r.status_code == 200:
            data = r.json()["message"]
            title = data.get("title", [""])[0]
            authors = " and ".join([f"{a.get('family','')}, {a.get('given','')}" for a in data.get("author", [])])
            year = str(data.get("published-print", data.get("published-online", data.get("created", {}))).get("date-parts", [[""]])[0][0])
            venue = data.get("container-title", [""])[0] if data.get("container-title") else data.get("event", {}).get("name", "")
            return {"status": "OK", "title": title, "authors": authors, "year": year, "venue": venue, "doi": doi}
    except Exception as e:
        return {"status": f"CROSSREF_ERROR: {e}", "doi": doi}
    return {"status": "NOT_FOUND_CROSSREF", "doi": doi}

def fetch_arxiv(arxiv_id):
    """Fetch metadata from arXiv API"""
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(r.text)
            ns = {'atom': 'http://www.w3.org/2005/Atom'}
            entry = root.find('atom:entry', ns)
            if entry is not None:
                title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
                authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
                published = entry.find('atom:published', ns).text[:4]
                return {"status": "OK", "title": title, "authors": ", ".join(authors), "year": published, "arxiv_id": arxiv_id}
    except Exception as e:
        return {"status": f"ARXIV_ERROR: {e}", "arxiv_id": arxiv_id}
    return {"status": "NOT_FOUND_ARXIV", "arxiv_id": arxiv_id}

# Papers to verify - arxiv IDs and DOIs
papers = [
    # Cat 1: Metacognitive / Self-reflection
    ("arxiv", "2308.05342", "Metacognitive Prompting - Wang & Zhao"),
    ("arxiv", "2303.11366", "Reflexion - Shinn et al"),
    ("arxiv", "2405.06682", "Self-Reflection in LLM Agents - Renze & Guven"),
    ("arxiv", "2305.10601", "Tree of Thoughts - Yao et al"),
    
    # Cat 2: VLM Calibration
    ("arxiv", "2402.07417", "Calibrating VLMs - Tu et al"),
    ("arxiv", "2402.14418", "Uncertainty-Aware Eval VLMs - Kostumov et al"),
    ("arxiv", "2505.20236", "Verbalized Calibration VLMs - Xuan et al"),
    
    # Cat 3: CoT / Multi-stage reasoning
    ("arxiv", "2201.11903", "Chain-of-Thought - Wei et al"),
    ("arxiv", "2407.11511", "Multi-Step Reasoning Survey"),
    ("arxiv", "2404.15676", "Beyond Chain-of-Thought Survey"),
    
    # Cat 4: Dual-process theory and AI
    ("arxiv", "2404.17218", "Dual-process prompting bias - Kamruzzaman"),
    ("arxiv", "2502.11882", "DPT-Agent - Zhang et al"),
    ("arxiv", "2305.09091", "System 1/2 Common Model Cognition"),
    
    # Cat 5: Thinking slow / deliberate reasoning
    ("arxiv", "1906.00855", "Deep Reasoning Networks - Chen et al"),
    ("arxiv", "1705.08439", "Thinking Fast Slow Deep Learning Tree Search - Anthony et al"),
    ("arxiv", "2410.03136", "Deliberate Reasoning SWAP - Xiong et al"),
    ("arxiv", "2303.17651", "Self-Refine - Madaan et al"),
    
    # Cat 6: ECE in LLMs/VLMs  
    ("arxiv", "1706.04599", "On Calibration Modern Neural Networks - Guo et al"),
    ("arxiv", "2406.11345", "Full-ECE Token-level - Liu et al"),
    
    # Cat 7: Overconfidence in VLMs
    ("doi", "10.18653/v1/2024.trustnlp-1.13", "Overconfidence Verbalized Uncertainty - Groot"),
    ("arxiv", "2310.14525", "HallusionBench - Tang et al"),
    ("arxiv", "2405.02917", "Overconfidence VLMs - Groot & Valdenegro-Toro"),
]

results = []
for ptype, pid, label in papers:
    if ptype == "arxiv":
        r = fetch_arxiv(pid)
    else:
        r = fetch_crossref(pid)
    r["label"] = label
    results.append(r)
    print(f"[{r['status'][:2]}] {label}: {r.get('title','')[:80]}")
    time.sleep(0.3)

# Save results
with open("/Users/aayambansal/Desktop/VStudio/#mass-produce/cvpr3/verified_papers.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n=== VERIFIED: {sum(1 for r in results if r['status']=='OK')}/{len(results)} ===")

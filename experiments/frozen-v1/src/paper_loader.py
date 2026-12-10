from pathlib import Path

from .validation import parse_json, read_jsonl, validate_record


def load_paper(article_path, root):
    root = Path(root).resolve()
    path = (root / article_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError('article_path must stay within project root')
    if path.stat().st_size > 20_000_000:
        raise ValueError('Paper JSON exceeds 20 MB')
    paper = parse_json(path.read_text(encoding='utf-8'))
    validate_record(paper, 'paper')
    return paper


def load_inputs(path, root):
    rows = read_jsonl(path)
    papers = {}
    for row in rows:
        validate_record(row, 'input')
        path_key = row['article_path']
        if path_key not in papers:
            papers[path_key] = load_paper(path_key, root)
        if papers[path_key]['paper_id'] != row['paper_id']:
            raise ValueError(f"paper_id mismatch for {row['instance_id']}")
    return rows, papers

import argparse
import filecmp
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIRS = ('figures', 'reduced_figures', 'research_figures')
INCLUDE = re.compile(r'\\includegraphics\*?\s*(?:\[[^]]*\]\s*)?\{\s*([^{}]+?)\s*\}')
COMMENT = re.compile(r'(?<!\\)((?:\\\\)*)%[^\n]*')


def cited_pdfs(paper):
    tex = COMMENT.sub(r'\1', paper.read_text(encoding='utf-8'))
    figures = set()
    for value in INCLUDE.findall(tex):
        path = Path(value.strip())
        if not path.parts or path.parts[0] != 'figures':
            continue
        if '..' in path.parts or len(path.parts) < 2:
            raise ValueError(f'Invalid figure path in {paper}: {value}')
        if not path.suffix:
            path = path.with_suffix('.pdf')
        if path.suffix.lower() == '.pdf':
            figures.add(path.relative_to('figures'))
    if not figures:
        raise ValueError(f'No PDF references under figures/ in {paper}')
    return sorted(figures)


def sync(paper, check):
    figures = cited_pdfs(paper)
    changes = []
    errors = []
    for name in figures:
        candidates = [ROOT / folder / name for folder in FIGURE_DIRS]
        sources = [path for path in candidates if path.is_file()]
        if not sources:
            errors.append(f'Missing source for {name}. Searched {", ".join(FIGURE_DIRS)}.')
            continue
        if len(sources) > 1:
            collisions = ', '.join(str(path.relative_to(ROOT)) for path in sources)
            errors.append(f'Multiple sources for {name}: {collisions}')
            continue
        source = sources[0]
        destination = paper.parent / 'figures' / name
        if destination.exists() and not destination.is_file():
            errors.append(f'Destination is not a file: {destination}')
        elif destination.is_file() and filecmp.cmp(source, destination, shallow=False):
            continue
        elif check:
            issue = 'Different contents' if destination.is_file() else 'Missing copy'
            errors.append(f'{issue}: {destination} (source: {source.relative_to(ROOT)})')
        else:
            changes.append((source, destination))
    if errors:
        raise ValueError('\n'.join(errors))
    for source, destination in changes:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            shutil.copy(source, temp)
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)
    print(f'{len(figures)} cited PDFs match; {len(changes)} copies updated.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True, help='Path to the TeX manuscript.')
    parser.add_argument('--check', action='store_true', help='Compare every cited PDF without writing files.')
    args = parser.parse_args()
    try:
        sync(args.paper.resolve(), args.check)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

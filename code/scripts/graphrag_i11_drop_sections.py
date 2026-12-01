"""Remove selected I11 reader tables while freezing every retained table."""
from __future__ import annotations

import re


HEADER = re.compile(r'^-----(Reports|Entities|Relationships|[Cc]laims|Sources)-----\n', re.M)


def sections(text):
    matches = list(HEADER.finditer(text))
    assert matches and matches[0].start() == 0
    names = [match.group(1).lower() for match in matches]
    assert len(names) == len(set(names)), 'Ambiguous table headings'
    return [(match.group(1).lower(), text[match.start():matches[i + 1].start() if i + 1 < len(matches) else len(text)])
            for i, match in enumerate(matches)]


def drop_sections(trace, excluded=('reports', 'relationships')):
    original = sections(trace['context_text'])
    kept = [(name, text) for name, text in original if name not in excluded]
    removed = [(name, text) for name, text in original if name in excluded]
    result = ''.join(text for _, text in kept)
    assert sections(result) == kept, 'A retained table changed'
    assert not any(name in excluded for name, _ in sections(result))
    for kind in excluded:
        assert not trace['context'].get(kind) or any(name == kind for name, _ in removed)
    return result, ''.join(text for _, text in removed)

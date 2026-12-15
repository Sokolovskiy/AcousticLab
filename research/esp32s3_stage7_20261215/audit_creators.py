"""Exclude known creator overlap before any quantized inference."""
from prepare import HERE, ROOT, read, write, digest


def audit():
    values = set()

    def walk(node, key=''):
        if isinstance(node, dict):
            for name, value in node.items():
                walk(value, name)
        elif isinstance(node, list):
            for value in node:
                walk(value, key)
        elif isinstance(node, str) and key in {'uploader', 'uploader_id', 'creator', 'creator_id', 'related_group', 'group', 'group_keys'}:
            values.add(node.casefold())
            values.add(node.split(':', 1)[-1].casefold())

    inventory = read(HERE / 'historical-inputs.json')
    for name, meta in inventory.items():
        assert digest(ROOT / name) == meta['sha256']
        if name.endswith('.json'):
            walk(read(ROOT / name))
    records = read(HERE / 'data-manifest.json')['records']
    overlap = [r['filename'] for r in records if r['uploader_id'].casefold() in values or r['uploader'].casefold() in values]
    assert not overlap, f'Known historical creators must be excluded: {overlap}'
    write(HERE / 'creator-audit.json', dict(historical_creator_tokens=len(values), overlapping_clips=overlap,
        accepted_creator_groups=len({r['group'] for r in records}),
        limitation='Only explicitly published historical creator keys; unavailable creator identities and reuploads remain unresolved.'))


if __name__ == '__main__':
    audit()

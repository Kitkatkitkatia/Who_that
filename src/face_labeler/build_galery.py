# build_gallery.py
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps

LABELS_PATH = Path("./labels.json")
PHOTOS_DIR = Path("./photos").resolve()
OUT_DIR = Path("./gallery").resolve()
THUMBS_DIR = OUT_DIR / "thumbs"
MAX_SIDE = 640

THUMBS_DIR.mkdir(parents=True, exist_ok=True)
data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

by_person: dict[str, list[dict]] = defaultdict(list)
thumb_cache: dict[str, tuple[str, int, int, str]] = {}

for item in data["images"]:
    rel = item["image"]
    verified = [
        {
            "name": f["name"].strip(),
            "bbox": [float(v) for v in f["bbox"]],
        }
        for f in item.get("faces", [])
        if (f.get("name") or "").strip()
        and f.get("status", "verified") == "verified"
    ]
    if not verified:
        continue

    if rel not in thumb_cache:
        src = PHOTOS_DIR / rel
        if not src.is_file():
            continue
        digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
        thumb_rel = f"thumbs/{digest}.jpg"
        with Image.open(src) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = im.size
            thumb_path = OUT_DIR / thumb_rel
            if not thumb_path.exists():
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                im.save(thumb_path, format="JPEG", quality=85)
        thumb_cache[rel] = (thumb_rel, w, h, src.as_uri())

    thumb_rel, w, h, full_uri = thumb_cache[rel]
    for person in sorted({f["name"] for f in verified}):
        by_person[person].append(
            {
                "rel": rel,
                "thumb": thumb_rel,
                "full": full_uri,
                "w": w,
                "h": h,
                "faces": verified,
            }
        )

manifest = {
    name: sorted(items, key=lambda x: x["rel"])
    for name, items in sorted(by_person.items(), key=lambda kv: (-len(kv[1]), kv[0]))
}
payload = json.dumps(manifest).replace("</", "<\\/")

html = f"""<!doctype html>
<meta charset="utf-8">
<title>Verified images by personality</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #141619; color: #eceff4; }}
  .bar {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
  button {{ background: #23272e; color: #eceff4; border: 1px solid #3c424d; padding: 6px 10px; border-radius: 6px; cursor: pointer; }}
  button.active {{ border-color: #88c0d0; background: #23303d; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }}
  .card {{ background: #1b1f24; border: 1px solid #2e3440; border-radius: 8px; padding: 8px; }}
  .frame {{ position: relative; cursor: pointer; }}
  .frame img {{ width: 100%; height: auto; display: block; border-radius: 6px; }}
  .frame svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .meta {{ color: #9aa4b2; font-size: 12px; margin-top: 6px; word-break: break-all; }}
  dialog {{ background: #141619; border: 1px solid #4c566a; border-radius: 8px; padding: 8px; max-width: 94vw; max-height: 94vh; }}
  dialog img {{ max-width: 90vw; max-height: 88vh; display: block; }}
</style>
<div id="people" class="bar"></div>
<div id="pager" class="bar"></div>
<div id="grid" class="grid"></div>
<dialog id="viewer"><img id="fullImg" alt=""></dialog>
<script>
const DATA = {payload};
const PAGE = 40;
const names = Object.keys(DATA);
let active = names[0] || null;
let offset = 0;

const peopleEl = document.getElementById('people');
const pagerEl = document.getElementById('pager');
const gridEl = document.getElementById('grid');
const viewerEl = document.getElementById('viewer');
const fullImgEl = document.getElementById('fullImg');
viewerEl.addEventListener('click', () => viewerEl.close());

function boxSvg(item, person) {{
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${{item.w}} ${{item.h}}`);
  for (const f of item.faces) {{
    const [x1, y1, x2, y2] = f.bbox;
    const hit = f.name === person;
    const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    r.setAttribute('x', x1);
    r.setAttribute('y', y1);
    r.setAttribute('width', x2 - x1);
    r.setAttribute('height', y2 - y1);
    r.setAttribute('fill', 'none');
    r.setAttribute('stroke', hit ? '#88c0d0' : '#6c7686');
    r.setAttribute('stroke-width', Math.max(4, item.w * (hit ? 0.005 : 0.0025)));
    svg.append(r);
  }}
  return svg;
}}

function render() {{
  if (!active) {{
    gridEl.textContent = 'No verified labels found.';
    return;
  }}
  peopleEl.replaceChildren(...names.map(name => {{
    const b = document.createElement('button');
    b.textContent = `${{name}} (${{DATA[name].length}})`;
    if (name === active) b.className = 'active';
    b.onclick = () => {{ active = name; offset = 0; render(); }};
    return b;
  }}));

  const items = DATA[active];
  const slice = items.slice(offset, offset + PAGE);
  const prev = document.createElement('button');
  prev.textContent = 'Prev';
  prev.disabled = offset === 0;
  prev.onclick = () => {{ offset = Math.max(0, offset - PAGE); render(); }};

  const next = document.createElement('button');
  next.textContent = 'Next';
  next.disabled = offset + slice.length >= items.length;
  next.onclick = () => {{ offset += PAGE; render(); }};

  const info = document.createElement('span');
  info.className = 'meta';
  info.textContent = `${{offset + 1}}-${{offset + slice.length}} of ${{items.length}}`;
  pagerEl.replaceChildren(prev, next, info);

  gridEl.replaceChildren(...slice.map(item => {{
    const card = document.createElement('div');
    card.className = 'card';
    const frame = document.createElement('div');
    frame.className = 'frame';
    frame.onclick = () => {{ fullImgEl.src = item.full; viewerEl.showModal(); }};

    const img = document.createElement('img');
    img.src = item.thumb;
    img.loading = 'lazy';
    img.decoding = 'async';

    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = item.rel;

    frame.append(img, boxSvg(item, active));
    card.append(frame, meta);
    return card;
  }}));
}}
render();
</script>
"""

(OUT_DIR / "index.html").write_text(html, encoding="utf-8")
print(f"Wrote {OUT_DIR / 'index.html'} ({len(thumb_cache)} unique photos)")
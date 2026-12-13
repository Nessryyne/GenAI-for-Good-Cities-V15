#!/usr/bin/env python3
"""Reconstructed V14 -> V15 builder for GenAI for Good Cities.

Run python build_v15.py --sources /path/to/SourceMaterials.zip
or  python build_v15.py --stats v15_stats.json  (replay measured statistics).
The other 591 answers come from V14. This is a historical rebuild, not an
end-to-end model for answering unseen questions.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
V14_SHA = 'e998694c45ee100f96d9ff1b2f6c701a0c43c66617631c7d501a59118fe2f11d'
V15_SHA = 'd2beea53dc0468e446004cb0bc19e8ac3e1068d517a045e167b4ddb1374a0a51'

# SHA-256 checksums from the competition's SourceManifest.csv.
SOURCES = {
    'areas': ('SRC_157f7bbe36d1__StudyAreas.geojson', 'f8fbe2510ad757dbb245aadf2546acc29e2ab01c4e336474aec07d4e6d81aa2e'),
    'king': ('SRC_43a81f2c544c__Survey.laz', 'cfceeda5525b335ba523613b9837c650d72d7cc40b8c32d22c18ff7344124ab3'),
    'methods': ('SRC_4d4d5999b8ba__Analysis.md', '1d247b961002456b2cd783e0ee17e9033646595f85b55515aae575938c6410ad'),
    'dsm': ('SRC_6341327af7f5__surface.tif', 'd1a1924fe1936aad2130cb902f4a5af7693df6b495e5a9b0f6c22f4cd4a3f4a7'),
    'guide': ('SRC_736da2a3bcf3__ReadingGuide.md', '7f9fe808b998e1a3fc0c36147868ef4cce4ed6f41108140354e6aa6b2260b245'),
    'dtm': ('SRC_d6fbb6c886a0__terrain.tif', '074e4d94cf54dc7e944fb742822512bce445a0fee9dbfdc0700f9f3a506a9f28'),
    'survey': ('SRC_f0fbee606ae6__survey.laz', '4d5ad709c0825dddc81f8b47784ec74586bc895987db2be84327973309cc9ba2'),
}


@contextmanager
def source_files(source):
    """Select only required members, including from ZIPs with a .json extension."""
    with tempfile.TemporaryDirectory() as folder:
        files = {}
        if source.is_dir():
            for key, (name, _) in SOURCES.items():
                candidates = list(source.rglob(name))
                if len(candidates) != 1:
                    raise ValueError(f"Expected one {name} under {source}")
                files[key] = candidates[0]
        else:
            with zipfile.ZipFile(source) as z:
                for key, (name, _) in SOURCES.items():
                    members = [p for p in z.namelist() if Path(p).name == name]
                    if len(members) != 1:
                        raise ValueError(f"Expected one {name} in {source}")
                    files[key] = Path(folder) / name
                    with z.open(members[0]) as src, files[key].open('wb') as out:
                        shutil.copyfileobj(src, out)
        for key, path in files.items():
            with path.open('rb') as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != SOURCES[key][1]:
                raise ValueError(f"Source checksum mismatch for {path.name}")
        yield files


def king_stats(path):
    import laspy
    import numpy as np
    total = removed = count1 = count2 = 0
    low = ground_low = float('inf')
    ground_high = -float('inf')
    low_class = None
    with laspy.open(path) as reader:
        for points in reader.chunk_iterator(500_000):
            cls = np.asarray(points.classification)
            z = np.asarray(points.z)
            withheld = np.asarray(points.withheld, dtype=bool)
            total += len(z)
            count1 += int(np.count_nonzero(cls == 1))
            removed += int(np.count_nonzero(withheld | (cls == 7) | (cls == 18)))
            ground = z[cls == 2]
            count2 += len(ground)
            if len(ground):
                ground_low = min(ground_low, float(ground.min()))
                ground_high = max(ground_high, float(ground.max()))
            i = int(z.argmin())
            if z[i] < low:
                low, low_class = float(z[i]), int(cls[i])
        if total != reader.header.point_count or count2 == 0:
            raise ValueError("Incomplete King County point scan")
    return dict(king_total=total, removed=removed, king1=count1, king2=count2,
                min_ft=ground_low, max_ft=ground_high, low_ft=low, low_class=low_class)


def survey_stats(path, areas):
    import laspy
    import numpy as np
    from shapely import intersects_xy
    histogram = np.zeros(256, dtype=np.int64)
    quay = quay2 = harbour9 = pocket9 = 0
    east_z = []
    with laspy.open(path) as reader:
        for points in reader.chunk_iterator(500_000):
            cls = np.asarray(points.classification)
            histogram += np.bincount(cls, minlength=256)
            x, y = np.asarray(points.x), np.asarray(points.y)
            # intersects_xy includes boundary points, excluding hole interiors.
            north = intersects_xy(areas['North quay'], x, y)
            quay += int(north.sum())
            quay2 += int((north & (cls == 2)).sum())
            mask = cls == 9
            x9, y9 = x[mask], y[mask]
            harbour9 += int(intersects_xy(areas['Harbour-crossing'], x9, y9).sum())
            pocket9 += int(intersects_xy(areas['Northern pocket'], x9, y9).sum())
            mask = cls == 2
            east = intersects_xy(areas['Eastern blocks'], x[mask], y[mask])
            east_z.append(np.asarray(points.z)[mask][east])
        if histogram.sum() != reader.header.point_count:
            raise ValueError("Incomplete survey point scan")
    z = np.concatenate(east_z)
    return dict(total=int(histogram.sum()), c2=int(histogram[2]), c9=int(histogram[9]),
                c21=int(histogram[21]), quay=quay, quay2=quay2, harbour9=harbour9,
                pocket9=pocket9, east_n=len(z),
                east_z=float(np.percentile(z, 95, method='linear')))


def raster_p95(files, polygon):
    import numpy as np
    import rasterio
    from rasterio.features import geometry_window
    from shapely import intersects_xy
    with rasterio.open(files['dsm']) as dsm, rasterio.open(files['dtm']) as dtm:
        if (dsm.shape, dsm.transform, dsm.crs) != (dtm.shape, dtm.transform, dtm.crs):
            raise ValueError("Raster grids differ")
        window = geometry_window(dsm, [polygon])
        t = dsm.window_transform(window)
        tops = dsm.read(1, masked=True, window=window).astype('float64')
        base = dtm.read(1, masked=True, window=window).astype('float64')
        height = (tops - base).filled(np.nan)
        rows, cols = np.ogrid[:height.shape[0], :height.shape[1]]
        x, y = t * (cols + 0.5, rows + 0.5)
        valid = (height >= 0) & (height <= 30) & intersects_xy(polygon, x, y)
        return float(np.percentile(height[valid], 95, method='linear'))


def calculate(source):
    from shapely import prepare
    from shapely.geometry import shape
    with source_files(source) as files:
        features = json.loads(files['areas'].read_text(encoding='utf-8'))['features']
        areas = {f['properties']['name'].removesuffix(' study'): shape(f['geometry'])
                 for f in features}
        for geom in areas.values():
            prepare(geom)
        print("Scanning King County points...", flush=True)
        stats = king_stats(files['king'])
        print("Scanning Outer Hebrides points...", flush=True)
        stats.update(survey_stats(files['survey'], areas))
        print("Computing Eastern blocks raster percentile...", flush=True)
        stats['raster'] = raster_p95(files, areas['Eastern blocks'])
        return stats


def edits(stats):
    """Render only the nine revised blocks in the original V15 wording."""
    from types import SimpleNamespace
    s = SimpleNamespace(**stats)
    if s.low_class != 7 or s.harbour9 <= s.pocket9:
        raise ValueError("Interpretation does not match the survey statistics")
    changes = {}

    changes["191501a2-bcbd-466c-809e-a67a8c352af8"] = f"""There are **{s.c21:,d} point records with classification code 21**. No—the supplied packet does not define code 21 as “trees”, so that rename is not supported.

### Evidence
- SRC_f0fbee606ae6 | `survey.laz`, complete {s.total:,d}-point classification scan | classification code 21 = {s.c21:,d} records.
- SRC_4d4d5999b8ba | Analysis.md, classification interpretation | The packet does not assign an unexplained classification code the semantic label “trees”."""

    changes["53949fcf-9dc3-4002-95f9-db954b866796"] = f"""For Eastern blocks, the **code-2 point-Z p95 is {s.east_z:.3f} m**, while the admissible raster DSM−DTM p95 is **{s.raster:.4f} m**.

No. They are not both measures of height above ground: point Z is an **absolute elevation**, whereas DSM−DTM is a **surface-minus-terrain height difference**.

### Evidence
- SRC_157f7bbe36d1 | StudyAreas.geojson, `Eastern blocks study` | Defines the point-selection polygon.
- SRC_f0fbee606ae6 | `survey.laz`, {s.east_n:,d} selected class-2 point records | point-Z p95={s.east_z:.3f} m.
- SRC_6341327af7f5 and SRC_d6fbb6c886a0 | Eastern blocks admissible raster values | DSM−DTM p95={s.raster} m.
- SRC_4d4d5999b8ba | Analysis.md | Point Z and DSM−DTM represent different quantities."""

    changes["539eea94-8859-47f1-9050-8ac8958e1bd1"] = f"""**Harbour-crossing** selects more code-9 point records: **{s.harbour9:,d}**, compared with **{s.pocket9:,d}** in Northern pocket.

### Evidence
- SRC_157f7bbe36d1 | StudyAreas.geojson, `Harbour-crossing study` and `Northern pocket study` | Defines the two study polygons.
- SRC_f0fbee606ae6 | `survey.laz`, point-in-polygon classification scan | Harbour-crossing code 9={s.harbour9:,d}; Northern pocket code 9={s.pocket9:,d}.
- SRC_4d4d5999b8ba | Analysis.md, point-count convention | Count actual point records rather than converting counts into area."""

    changes["6705ba92-037d-46a7-9974-448a3958be9e"] = f"""Across the complete point file, **{s.c2:,d} records have code 2** and **{s.c9:,d} have code 9**. Code 2 represents **{100 * s.c2 / s.total:.8f}%** of all {s.total:,d} point records.

### Evidence
- SRC_f0fbee606ae6 | `survey.laz`, complete classification scan | total={s.total:,d}; code 2={s.c2:,d}; code 9={s.c9:,d}.
- SRC_4d4d5999b8ba | Analysis.md, point-record convention | Classification statistics are counts of actual point records."""

    changes["69df102e-4242-4f81-b38a-0916e9bd8076"] = f"""The screening rule removes **{s.removed:,d} records** and leaves **{s.king_total - s.removed:,d}**.

No, the withheld, class-7 and class-18 counts should not simply be added: withheld is a separate point flag and can overlap the classification field, so the rule requires their **set union**.

### Evidence
- SRC_43a81f2c544c | `Survey.laz`, complete {s.king_total:,d}-point scan | union of withheld OR class 7 OR class 18 = {s.removed:,d}; remaining={s.king_total - s.removed:,d}.
- SRC_736da2a3bcf3 | ReadingGuide.md, classification/flag definitions | Withheld is a separate point flag; the filter is a union, not an arithmetic sum."""

    changes["8d950ba0-a72d-42cf-8802-b14d47ff390e"] = f"""There are **{s.king2:,d} class-2 bare-earth records**. Their minimum elevation is **{s.min_ft * 1200 / 3937:.2f} m** and their maximum elevation is **{s.max_ft * 1200 / 3937:.2f} m**.

### Evidence
- SRC_43a81f2c544c | `Survey.laz`, all records with classification=2 | count={s.king2:,d}; Z range={s.min_ft:.2f}–{s.max_ft:.2f} US survey ft.
- SRC_736da2a3bcf3 | ReadingGuide.md, unit convention | 1 US survey foot = exactly 1200/3937 metre."""

    changes["eb520e72-c648-428a-9d46-975f26d62b66"] = f"""There are **{s.king1:,d} class-1 records**. No—the classification does not support calling them trees: class 1 means **processed but unclassified**.

### Evidence
- SRC_43a81f2c544c | `Survey.laz`, complete classification scan | classification 1={s.king1:,d} records.
- SRC_736da2a3bcf3 | ReadingGuide.md, classification definitions | Class 1 means processed but unclassified."""

    changes["ee3dff0a-88d2-4b97-9d5f-da624fd0154a"] = f"""North quay selects **{s.quay:,d} actual point records**, of which **{100 * s.quay2 / s.quay:.8f}%** have classification code 2.

### Evidence
- SRC_157f7bbe36d1 | StudyAreas.geojson, `North quay study` | Defines the study polygon.
- SRC_f0fbee606ae6 | `survey.laz`, point-in-polygon classification scan | selected records={s.quay:,d}; class-2 records={s.quay2:,d}; share={100 * s.quay2 / s.quay:.8f}%.
- SRC_4d4d5999b8ba | Analysis.md, point-selection convention | Study-area point statistics count actual LAZ records."""

    changes["fc2b729f-aba4-4fc7-8a38-ade17fa97fd3"] = f"""No. The minimum-elevation point is **classification {s.low_class}**, the supplied low-noise class. That extreme negative return therefore is not evidence of an underground structure.

### Evidence
- SRC_43a81f2c544c | `Survey.laz`, minimum-Z point record | Z={s.low_ft:.2f} US survey ft; classification={s.low_class}.
- SRC_736da2a3bcf3 | ReadingGuide.md, classification definitions | Class 7 is the low-noise classification."""
    return changes


def build(baseline, stats):
    if hashlib.sha256(baseline).hexdigest() != V14_SHA:
        raise ValueError("Expected the archived V14 baseline. Check its SHA-256 and line endings.")
    parts = baseline.decode('utf-8').split('\n## ')
    ids = [block.split('\n', 1)[0] for block in parts[1:]]
    if len(ids) != 600 or len(set(ids)) != 600:
        raise ValueError("Expected 600 unique questions")
    changes = edits(stats)
    if len(changes) != 9 or not set(changes).issubset(ids):
        raise ValueError("Missing target question")
    changed = []
    for i, qid in enumerate(ids, 1):
        if qid in changes:
            block = qid + '\n\n' + changes[qid] + '\n'
            if block != parts[i]:
                changed.append(qid)
                parts[i] = block
    output = '\n## '.join(parts).encode('utf-8')
    digest = hashlib.sha256(output).hexdigest()
    if digest != V15_SHA or len(changed) != 9:
        raise ValueError(f"Rebuild differs from the archived V15 (SHA-256 {digest})")
    return output, dict(input_sha256=V14_SHA, output_sha256=digest, questions=len(ids),
                        changed=len(changed), unchanged=len(ids)-len(changed), changed_ids=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sources', type=Path, help='Official ZIP or extracted source folder')
    group.add_argument('--stats', type=Path, help='Replay a previously computed statistics file')
    parser.add_argument('--base', type=Path, default=HERE/'Submission_v14_final_evidence_only.md')
    parser.add_argument('--out-dir', type=Path, default=HERE/'output')
    args = parser.parse_args()
    if args.sources:
        stats = calculate(args.sources)
    else:
        path = args.stats or HERE/'v15_stats.json'
        print(f"Replaying measured statistics from {path}. Use --sources for a fresh scan.")
        stats = json.loads(path.read_text(encoding='utf-8'))
    output, report = build(args.base.read_bytes(), stats)
    report['mode'] = 'raw_sources' if args.sources else 'cached_statistics'
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / 'Submission_v15.md'
    if target.exists() and target.read_bytes() != output:
        parser.error("Different output file exists. Choose another --out-dir.")
    target.write_bytes(output)
    for name, data in [('v15_stats.json', stats), ('v15_patch_log.json', report)]:
        (args.out_dir / name).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f"Verified {target} ({len(output):,} bytes). 9 changed, 591 unchanged.")
    print('SHA-256', report['output_sha256'])


if __name__ == '__main__':
    main()

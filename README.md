# GenAI for Good Cities · V15

This Python script reconstructs a historical submission from the archived V14 file. It uses two LiDAR surveys and aligned elevation rasters to update nine entries. It preserves the other 591 entries from V14.

The script contains question-specific identifiers and answer templates. Keep this repository private. It cannot answer unseen cases independently.

## Run with source materials

Use Python 3.12. Place the matching V14 file and the official source archive in a local `inputs` directory. These files are excluded from version control.

```bash
python -m pip install -r requirements.txt
python build_v15.py --base inputs/Submission_v14_final_evidence_only.md --sources inputs/SourceMaterials.zip
```

You can also pass an extracted directory to `--sources`. The builder checks the hashes of seven source files, the archived baseline and the rebuilt submission. Preserve the original Markdown line endings.

## Replay a previous scan

After a successful run, reuse the computed statistics without rescanning the surveys.

```bash
python build_v15.py --base inputs/Submission_v14_final_evidence_only.md --stats output/v15_stats.json --out-dir replay
```

## Outputs

| File | Contents |
| --- | --- |
| `Submission_v15.md` | Reconstructed submission with 600 entries |
| `v15_stats.json` | Measured point and raster statistics |
| `v15_patch_log.json` | Input and output checksums, run mode and changed IDs |

The default output directory is `output/`. Use a separate directory if an existing submission differs.

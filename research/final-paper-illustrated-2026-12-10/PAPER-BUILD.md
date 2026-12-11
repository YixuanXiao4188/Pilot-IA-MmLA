# Illustrated final paper

This revision makes the study procedure, actual data representation and
participant-level findings visible. The authoritative content is
`manuscript.json`; `manuscript.md` is its readable copy. Three scientific figures
are supplied as editable SVG and 300 dpi PNG, with source data and hashes under
`figure-data/`. No new extraction or model fitting was performed.

## Course template and editable source

The retained reference is the supplied **Final Paper Template.docx**, an older
SIGCHI proceedings template. Its SHA-256 is:

`b6b9c475cf130cb3973547e0d6c72fb1967c9ed171b9ead5fc9087c04fcb4217`

The original template is not redistributed in the code bundle. Supply that
file separately to reproduce the Word layout. The course Canvas reference is
https://canvas.northwestern.edu/courses/259108/files/25521170 .

The builder clones native template paragraph, section, table and drawing
patterns. Body and references use Times New Roman 10 pt; title and headings
use the template's Arial styles. The full-width author block and figures switch
to two-column text through native continuous sections. Figures are inline
images; prose, references and tables remain editable. The final paper omits
the template's example venue, copyright, DOI and acknowledgment text. No page
numbers are added. Template sizes, spacing and margins are not compressed to
meet the page target.

With Python `lxml` and the required course template, run from the repository
root:

```sh
python3 research/final-paper-illustrated-2026-12-10/compose_illustrated_paper.py \
  --template /path/to/Final-Paper-Template.docx \
  --manuscript research/final-paper-illustrated-2026-12-10/manuscript.json \
  --output final-submission/FINAL-PAPER.docx
```

The delivered PDF is rendered from those exact DOCX bytes using LibreOffice;
it is not a separately laid-out document. Other font installations or renderers
may change pagination. The release receipt records the actual source/output
hashes and the reviewed page count.

## Figure/data regeneration

`build_figures.py` uses Python `numpy` and `matplotlib` plus the retained
sanitized numeric snapshot. It supports a normal repository clone and an
explicit `--source-repo` argument; inspect `--help` for options. Figure 1 is
explicitly schematic. Figure 2 uses the first qualifying response of the first
participant alias under a deterministic rule, not a selected prediction
success. Its ten displayed five-second rows and exact report unions are
provided as CSV. Figure 3 shows all seven participant summaries and equal-person
means. The score generator for every displayed Figure 2 window excludes P01.
None of these figures is a calibrated psychological measurement.

`prepare_manuscript.py` regenerates the JSON/Markdown and exact feature-inventory
CSV. It retrieves the previous revision from Git commit
`fcf300040946a639c0f2bee36aad875a619119bb`, so this step requires a Git clone
containing that history. The ZIP's existing `manuscript.json` can be composed
without Git. Exact feature definitions come from the included earlier feature
appendix and frozen 18-input/20-core policies. The inventories have 23 unique
fields in their union.

The code/example archive includes numerical inputs and saved predictions, not
original media, transcript context, identity maps or pretrained weights. Full
video re-extraction and contextual recoding require separately authorized
source recordings. The real example is already analyzed study data, not an
external test cohort.

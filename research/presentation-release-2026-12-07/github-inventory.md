# GitHub upload inventory

Snapshot: 2026-12-07T20:35:22.208076+00:00

Regular files under workspace root excluding root .git infrastructure, symlinks, and this inventory output pair. Concurrent new deck/release work may appear after snapshot. Counts use apparent file sizes, not allocated disk blocks.

Regular files: **51,701**. Apparent bytes: **10,124,384,322** (9.43 GiB). Symlinks excluded: 16.

## Top-level inventory

| Directory | Files | Bytes |
| --- | ---: | ---: |
| .gitattributes | 1 | 13 |
| .gitignore | 1 | 595 |
| .local-data | 48,714 | 9,461,692,857 |
| Package.swift | 1 | 565 |
| README.md | 1 | 18,459 |
| Sources | 10 | 143,912 |
| Tests | 6 | 116,357 |
| VERIFICATION.md | 1 | 17,416 |
| analysis | 192 | 3,801,309 |
| deliverables | 2,166 | 460,506,532 |
| dist | 4 | 1,934,088 |
| packaging | 2 | 5,339 |
| protocol | 2 | 6,586 |
| research | 574 | 195,600,307 |
| scripts | 26 | 539,987 |

## Mutually exclusive categories

| Category | Files | Bytes |
| --- | ---: | ---: |
| bundled document fonts license review | 8 | 50,361,754 |
| copied participant derivatives review | 1,688 | 401,245,964 |
| deliverable reports tables code snapshots review | 476 | 20,454,378 |
| derived study package archives review | 3 | 39,306,692 |
| disposable build or python cache | 118 | 2,985,118 |
| downloaded literature source material license review | 97 | 44,907,176 |
| implementation tests protocol and root docs | 125 | 1,665,420 |
| local fitted models and subject scores | 102 | 146,909,218 |
| local pretrained models and caches | 56 | 889,269,445 |
| local runtime and caches | 34,254 | 1,820,095,477 |
| local source measurements and audits | 14,054 | 6,376,399,974 |
| research analyses reports and provenance review | 468 | 99,830,875 |
| reviewed participant app distribution | 4 | 1,934,088 |
| third party tool checkout | 248 | 229,018,743 |

## Current Git boundary

The existing README (line 13) and .gitignore already exclude participant/session data, study exports, local environments and recordings. Reviewed app-kit ZIPs are the intentional exception. These are existing project policy evidence, not a new claim of participant consent. The user has requested a full project update; that authorization does not establish missing participant data-sharing records.

No AV files were found inside this workspace. Original participant archives/media are referenced from Downloads outside the workspace. There are 10 files over 100 MiB, all under .local-data. No candidate outside-local file exceeds 100 MiB.

## Content flags outside .local-data

| Flag | Files |
| --- | ---: |
| known original participant id | 913 |
| absolute user home or download locator | 1027 |
| likely secret literal | 1 |
| candidate transcript or word context | 484 |

The single credential-pattern candidate was manually reviewed and is a false positive inside a task-related PDF filename in a public literature URL. No verified credential was found. This scan is a bounded check, not a guarantee of absence.

## Recommended complete versioned release

### Ordinary git

Own implementation, tests, protocol, dependency manifests/locks, feature dictionaries, original literature appraisals/bibliography/search records, analysis builders, final report/deck, aggregate tables and source-checked aliases-only outputs after removing source-person crosswalks. Preserve historical analysis policies and explicit limitations.

### Review before publication

Existing deliverables/research outputs contain original participant UUIDs, local ZIP/member locators, per-recording predictions, custom-report material and candidate transcript context. They need a derived-data disclosure decision or a sanitized publication copy. A private repository is access-controlled but does not itself establish participant consent.

### Keep local

Raw recordings/participant ZIPs; .local-data measurements/audits/identity crosswalks; virtual environments, pip/model caches and third-party checkouts; credentials; downloaded fulltexts/fonts without verified redistribution license.

### Git lfs

Not required for current candidate files by the 100-MiB per-file criterion. Do not use LFS to bypass the existing data-sharing boundary.

### Release assets

Reviewed app-kit ZIPs are already explicitly exempted; final PPTX/DOCX can live in ordinary Git. Derived study-result ZIPs require the same privacy review as unpacked contents.

### Completeness

Every completed analysis can be represented by code, policy, receipts, aggregate/aliases-only outputs and reports; private/raw inputs remain source-hashed and locally retained. Exclusions must be recorded explicitly in the commit/release notes, never described as literally every byte uploaded.

## Scope of this work

This agent only read the project and wrote this JSON/Markdown inventory pair. It did not initialize Git, upload data, alter ignore rules, or change existing code/results. Exact source paths for the large private files are deliberately hashed in the JSON inventory.

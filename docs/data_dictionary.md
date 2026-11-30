# Data Dictionary: Agent Input JSON (full_data_sets)


## Purpose

Every field in the agent input JSON exists to give evidence for one of the six codebook criteria. The raw Open Library record for a work is not enough by itself: it holds a title, subjects and author keys, but not the evidence the codebook requires. That evidence includes an author's output per year, their publishing history before 2018, the spread of their subjects, the size and author mix of each publisher, and catalogue identifiers across editions.

So we joined the works, editions and authors dumps and computed those fields for each sampled work. This dictionary records, for each field, where it comes from, how it is derived and which criterion it supports. 

## Provenance

The files are built from the Open Library data dumps in four steps. The notebooks and raw dumps referenced are part of the [agent_data](https://github.com/devfeefung79/mia5150_grp22_agent_data) repo rather than this repo.

1. **Raw dumps** (`data/raw/`): `ol_dump_works`, `ol_dump_editions` and `ol_dump_authors`, as tab-separated text with one JSON record per line.
2. **Notebook 01** (`notebooks/01_build_dataset.ipynb`): finds English works first published 2023–2026 and ranks the 6,000 most prolific authors by their peak works in one year. We drew the sample of works from this list.
3. **Notebook 02** (`notebooks/02_build_agent_inputs.ipynb`): reduces each dump to a slim Parquet table, collects every work by the sampled authors and publishers, and writes one JSON file per work.
4. **`scripts/prepare_full_data_set.py`**: reads `data/full_data_sets/<set>/*.json`, adds a top-level `work_id` and writes `<set>.jsonl` for `run_experiment.py`. It changes nothing else.

## Simplified experiment input

`scripts/prepare_simplified_data_set.py` reads the same per-work JSON files from `data/full_data_sets/`, applies `compress_row`, and writes reduced JSONL files under `data/simplified_data_sets/`. The compressed records keep the work identifiers, subjects and publication years, author IDs/names and work-count/title samples, plus a publisher summary. They omit the nested profiles, notes, and other detailed fields so the simplified and full-set experiments use different inputs.

| Set | Files | Label 0 (likely legitimate) | Label 1 (likely illegitimate) | Label 2 (unknown) |
| --- | --- | --- | --- | --- |
| dev_set | 25 | 13 | 8 | 4 |
| test_set | 50 | 27 | 16 | 7 |

Labels come from `data/simplified_data_sets/dev_ground_truth.csv` and `data/simplified_data_sets/test_ground_truth.csv`.

## Criterion-to-field map

Each codebook criterion has at least one field built to test its red flag. The three criteria the codebook weighs most are also the ones where Open Library is thinnest. That gap is why the agent's outside tools matter.

| Criterion | Codebook weight | Red flag the field tests | Fields in full set JSON files|
| --- | --- | --- | --- |
| 1. Publication volume | Context | 20+ works in one year, 2023-2026 | `authors[].output.works_per_year`, `authors[].output.total_works` |
| 2. Publishing history | Context | Nothing before 2022, then a burst | `authors[].output.first_year`, `authors[].output.works_before_2018`, `work.first_publish_year` |
| 3. Subject diversity | Context | Many unrelated specialist fields | `authors[].subjects.distinct_subjects`, `authors[].subjects.most_common`, `authors[].sample_titles`, `work.subjects` |
| 4. Publisher credibility | High | KDP, or an obscure imprint with few authors | `publishers[]` (all fields), `authors[].publishers_used` |
| 5. Author credibility | High | No verifiable presence outside retail sites | `authors[].profile.bio`, `authors[].profile.external_ids`, `authors[].profile.links`, `authors[].profile.birth_date`, `authors[].profile.death_date`, `authors[].profile.alternate_names` |
| 6. Independent recognition | High | No library catalogue record | `work.library_signals`, `work.editions`, `work.edition_years` |

The fields `work.title`, `work.subtitle`, `work.description` and `work.pages` serve no single criterion. They identify the book so the agent can search for it, and they let it check that titles match across sources.

## Field reference

Each file has four top-level keys: `work`, `authors`, `publishers` and `notes`. Limits are put in place to keep output JSON files small. So, `authors` shows only up to three co-authors for a work, and `publishers` only shows the three publishers that appear on the most of the work's editions. Lists are capped at 10 items and free text at 500 characters. 

Open Library records sources, as well as identifiers (ISBN, WorldCat, Library of Congress) although these aren't always filled in. If present, they provide context for independent recognition (criterion 6).

### work

| Field | Type | Raw source | Derivation | Criterion / why needed |
| --- | --- | --- | --- | --- |
| `work_id` | string | works `key` | `/works/` prefix removed | Join key to ground truth and outputs |
| `title` | string | works `title` | As recorded | Identifies the book for outside searches |
| `subtitle` | string or null | works `subtitle` | As recorded | Identification; helps spot imitation titles |
| `first_publish_year` | int | editions `publish_date` | Earliest 4-digit year across all editions | 2: places the book within the author's history |
| `subjects` | list, max 10 | works `subjects` | First 10 | 3: compares the book's topic with the author's field |
| `description` | string or null, max 500 chars | works `description` | Whitespace collapsed, cut at 500 | Identification and topic |
| `editions` | int | editions linked to the work | Count | 6: several editions suggest real distribution |
| `edition_years` | list of int | editions `publish_date` | Distinct years, sorted | 2 and 6: reissues over time |
| `pages` | int or null | editions `number_of_pages` | Largest across editions | 1: "substantial books released close together" |
| `library_signals.editions_with_isbn` | int | editions `isbn_10`, `isbn_13` | Editions with any ISBN | 6: baseline identifier; low on its own |
| `library_signals.editions_with_oclc` | int | editions `oclc_numbers` | Editions with an OCLC number | 6: a direct WorldCat link |
| `library_signals.editions_with_lccn` | int | editions `lccn` | Editions with an LCCN | 6: Library of Congress record |
| `library_signals.editions_with_library_class` | int | editions `lc_classifications`, `dewey_decimal_class` | Editions with an LC or Dewey class | 6: a cataloguer classified the book |
| `library_signals.record_sources` | object mapping each source code to its number of editions | editions `source_records` | Prefix before `:` counted per edition | 6: `marc` = library catalogue; `bwb`, `amazon`, `promise` = bookseller imports |

### authors[]

One entry for each of the work's first 3 author keys (co-authors). The counts cover all of the author's Open Library works in any year, not only 2023-2026. This join allows the agent or baseline to see an author's volume or history. 

Additionally, a VIAF identifier is handled by the same organization as WorldCat, and having this identifier means that at least one national or major library has catalogued this person's work and recorded them as a real author. So, a "likely illegitimate" work would never (or almost never) have a VIAF.

Similarly, ISNI identifiers are assigned through registration agencies and signal a recognized identity. They can be looked up at https://isni.org/isni/<id>

Lacking these identifiers does not mean that a book is illegitimate, but having one can help the agent or baseline LLM easily point towards legitimacy.

| Field | Type | Raw source | Derivation | Criterion / why needed |
| --- | --- | --- | --- | --- |
| `author_id`, `name` | string | works `authors[].author.key`; authors `name` | `/authors/` prefix removed | Identification for outside searches |
| `profile.bio` | string or null, max 500 chars | authors `bio` | Whitespace collapsed, cut at 500 | 5: stated background and expertise |
| `profile.birth_date`, `profile.death_date` | string or null | authors record | As recorded | 5: signs of a documented real person |
| `profile.alternate_names` | list, max 10 | authors `alternate_names` | First 10 | 5: pen names; checks for impersonation |
| `profile.external_ids` | object | authors `remote_ids` | As recorded (e.g. VIAF, ISNI, Wikidata, Goodreads) | 5: the strongest independent identity check in Open Library |
| `profile.links` | list, max 10 | authors `links[].url` | First 10 | 5: author website or institution page |
| `output.total_works` | int | works by this author | Count of distinct works | 1: overall volume |
| `output.first_year` | int | earliest edition year of each work | Minimum over the author's works | 2: start of publishing history |
| `output.works_before_2018` | int | as above | Works first published before 2018 | 2: the codebook's green threshold |
| `output.works_per_year` | object mapping each year to its number of works | as above | Works per year, 2018 onward | 1: the 20-a-year threshold; 2: a sudden burst |
| `subjects.distinct_subjects` | int | works `subjects` | Distinct lower-cased subjects over all works | 3: breadth of topics |
| `subjects.most_common` | list of [subject, works], max 10 | as above | Ranked by number of works | 3: whether topics form one field of expertise |
| `publishers_used` | list of [publisher, works], max 10 | editions `publishers` | Ranked by number of the author's works | 4: whether the author always uses one imprint |
| `sample_titles` | list, max 10 | works `title` | Most recent titles first | 3: shows topics when subjects are missing |

### publishers[]

Up to 3 per work, taken from the publishers that appear most often on the work's editions. Names are matched on a normalized key: lower-case, single spaces, trailing punctuation removed. Open Library has no publisher records, so every field is computed from editions.

The `largest_author_share` field was created to provide a summary of what the author's works represent within the shape of the publisher's distribution. In combination with the count of authors by publisher, `distinct_authors`, it shows whether a publisher is dominated by a particular author. For example, if a single author out of 10 represents more than 80% of the published works, it's a reason to investigate the work and publishing operation further.

The self-publishing service field, `self_publishing_service`, is a particularly informative field when filled. It signals that a book needs further investigation to be able to establish likely legitimacy. In other words, it's a red flag.

KDP stands for Kindle Direct Publishing, and it allows direct self-publishing to Amazon not just in Kindle editions but also paperbacks and hardcovers. Books published in this way only need to be printed on demand, so there is no existing stock.

The self-publishing flag is true when a publisher's name starts with one of these, which fall into three groups:

**Amazon related self-publishing**:
- `independently published`
- `kindle direct publishing`
- `createspace` (this is Amazon's earlier print-on-demand service, was merged into KDP)
- `amazon digital services` (this is the Amazon company listed as publisher on Kindle ebooks that name no publisher)

**Free or low-cost platforms and distributors:**
- `ingramspark`
- `lulu`
- `draft2digital` 
- `smashwords`
- `blurb`
- `indy pub`
- `notion press`

**Paid "assisted" publishing, where the author pays for a package that can include editing, a cover and marketing:**
- `authorhouse`, `xlibris`, `iuniverse`, `trafford`
- `balboa press`
- `outskirts press`
- `xulon press`
- `bookbaby`


| Field | Type | Raw source | Derivation | Criterion / why needed |
| --- | --- | --- | --- | --- |
| `name` | string | editions `publishers` | Most common spelling of the key | Identification for outside searches |
| `self_publishing_service` | bool | normalized key | True if it starts with one of 19 services (KDP, CreateSpace, Lulu, IngramSpark…) | 4: the codebook's KDP red flag |
| `total_works` | int | editions with this key | Distinct works, all years | 4: size of catalogue |
| `first_year` | int | as above | Earliest edition year | 4: length of independent history |
| `works_2023_2026` | int | as above | Works first published 2023–2026 | 4: a new imprint with a recent burst |
| `distinct_authors` | int | works `authors` of those works | Distinct author IDs | 4: "very few authors" |
| `largest_author_share` | float, 3 dp | as above | Top author's works ÷ `total_works` | 4: a single-author imprint |
| `top_authors` | list of [name, works], max 5 | as above plus authors `name` | Grouped by name | 4: who the imprint publishes |

### notes

`notes` is a fixed list of 4 sentences, the same in every file. It tells the model the data may be incomplete, how years and counts are defined, and what each `record_sources` code means. This supports the prompt's rule that a missing record is not evidence unless the source was actually checked.

## Fields left out

We dropped raw fields that serve no criterion, or that would inflate the file without adding evidence. Three fields are already computed in notebook 02's slim tables but not exported: `languages` and `physical_format` in the editions table, and `has_photo` in the authors table. 

| Field | Where it is now | Why it is not in the JSON | Could serve |
| --- | --- | --- | --- |
| `languages` | Editions slim table | Used only by notebook 01's English-only filter, so every work is English | None |
| `physical_format` | Editions slim table | Not exported; ebook vs print is not a codebook criterion | 6: a print edition suggests bookstore distribution |
| `has_photo` | Authors slim table | Not exported; a photo is weak evidence of identity | 5, weakly |
| Dump wrapper: `revision`, `last_modified`, `type` | Raw dumps | Record bookkeeping, not facts about the book | None |
| Covers, excerpts, full edition lists, every author work | Raw dumps | Replaced by counts and up to 10 examples, to keep files near 2 KB | Covered by the summaries |

## Limitations

Open Library covers the context criteria better than the three high-weight ones, where fields are often empty. This is the main limitation of the input data, and where the agent can improve over the baseline by using outside tools. The records can also be wrong: most editions arrive through unreviewed bulk imports from booksellers, anyone can edit them, publish dates are free text, and author IDs can be split or merged incorrectly. The project assumes the data is mostly accurate. Because evidence is spread across six criteria, an implausible value in one, such as an author with thousands of works, can be cross-checked against the others and against outside sources in the case of the agent.
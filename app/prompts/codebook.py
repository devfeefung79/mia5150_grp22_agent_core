# Annotation codebook shared by the agent prompt (and, later, the baseline prompt) so both
# systems are judged against the same six criteria as the human annotators.

CODEBOOK = """
Codebook: assess each criterion with a red, green or neutral flag.

1. Publication volume
   Red: the author published 20 or more distinct works in a calendar year between 2023 and
   2026, especially substantial books released close together.
   Green: the author has a plausible publication rate, with works distributed over time.

2. Publishing history
   Red: no identifiable publications before 2022, followed by a sudden burst of publications.
   Green: an established publishing history spanning multiple years, particularly strong if
   publications predate 2018.

3. Subject diversity
   Red: the author publishes numerous books across different subjects or specialized subfields
   that would require substantial independent expertise.
   Green: works are concentrated in a coherent area of expertise, consistent with the author's
   background.

4. Publisher credibility
   Red: self-published through KDP, or published by an obscure imprint with very few authors
   and little independent history.
   Green: an established publisher, or an independently verifiable publishing company with a
   substantial catalogue of different authors.

5. Author credibility
   Red: no verifiable professional presence outside Amazon, Goodreads, recent social profiles,
   and websites apparently associated with the publishing operation.
   Green: an established author website, professional history, interviews, publications, or
   other independently verifiable evidence of the author's identity and expertise.

6. Independent book recognition
   Red: no matching record in WorldCat or other major library catalogues, and no evidence of
   distribution through established bookstores beyond online marketplace listings.
   Green: the book appears in library catalogues, is held by libraries, or is demonstrably
   stocked by established physical bookstores.

Neutral: use when the information found for a criterion is contradictory, or when it cannot be
reasonably captured with either a green or a red flag.
""".strip()

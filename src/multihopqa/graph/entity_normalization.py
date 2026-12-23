import re


def normalize_entity(entity):
    entity = entity.casefold().replace("’", "'")
    # Surface mentions frequently differ only by possessive marking or an
    # initial determiner (for example, "Nora Venn's" / "Nora Venn" and
    # "The Beatles" / "Beatles"). Keep the normalization deliberately small
    # so it does not invent broader aliases.
    entity = re.sub(r"'s\b", "", entity)
    entity = re.sub(r"\W+", " ", entity)
    tokens = entity.split()
    if tokens and tokens[0] in {"a", "an", "the"}:
        tokens = tokens[1:]
    return " ".join(tokens)

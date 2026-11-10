import re


def normalize_entity(entity):
    entity = entity.casefold()
    entity = re.sub(r"\W+", " ", entity)
    return " ".join(entity.split())

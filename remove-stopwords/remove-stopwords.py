from itertools import filterfalse

def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    stop = set(stopwords)                                # O(1) membership checks
    return list(filterfalse(stop.__contains__, tokens))  # keeps order and duplicates, builds a new list
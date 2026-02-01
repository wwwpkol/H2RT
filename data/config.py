r"""
    Config for paths, joint set, and normalizing scales.
"""

class joint_set:
    leaf = [7, 8, 15, 20, 21]

    full = list(range(1, 22))
    reduced = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 19, 20, 21]
    ignored = [0, 6, 10, 11, 12, 13, 14, 20]
    n_leaf = len(leaf)
    n_full = len(full)
    n_reduced = len(reduced)
    n_ignored = len(ignored)


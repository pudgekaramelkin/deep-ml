import math
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    count = Counter(labels)
    total = count.total()

    result = -sum(v / total * math.log2(v / total) for v in count.values())

    return result

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    labels = [example[target_attr] for example in examples]
    current_entropy = calculate_entropy(labels)

    converted_dict = {}

    for value in examples:
        converted_dict.setdefault(value[attr], []).append(value[target_attr])

    for value in converted_dict.values():
        entropy = calculate_entropy(value)
        current_entropy -= (len(value) / len(examples)) *  entropy
    
    return current_entropy

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    labels = [example[target_attr] for example in examples]
    count = Counter(labels)

    return sorted(count, key=lambda x: (-count[x], x))[0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict | str:
    labels = [example[target_attr] for example in examples]

    if len(set(labels)) == 1:
        return labels[0]

    if not attributes:
        return majority_class(examples, target_attr)

    best_attribute = max(
        attributes,
        key=lambda attr: calculate_information_gain(examples, attr, target_attr)
    )

    groups = {}

    for example in examples:
        groups.setdefault(example[best_attribute], []).append(example)

    remaining_attributes = [
        attr for attr in attributes if attr != best_attribute
    ]

    tree = {best_attribute: {}}

    for value in sorted(groups):
        tree[best_attribute][value] = learn_decision_tree(
            groups[value],
            remaining_attributes,
            target_attr
        )

    return tree

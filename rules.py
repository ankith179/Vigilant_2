from models import Finding


def decide(requirement, code_items, test_items):
    """Deterministic final decision. LLM advice never overrides this alone."""
    text = requirement.text.lower()
    evidence = [f"{requirement.path}:{requirement.line} {requirement.id}"]

    if "must" not in text and "shall" not in text:
        return Finding(requirement.id, "unresolved", "requirement is vague", evidence, 0.4)

    if not code_items:
        return Finding(requirement.id, "contradicted", "no linked code found", evidence, 0.9)

    for item in code_items:
        evidence.append(f"{item.path}:{item.line} {item.name}")

    # Simple negation check: must not include vs must exclude is not a clash.
    code_text = " ".join(item.text.lower() for item in code_items)
    if "validate" in text and "validate" not in code_text:
        return Finding(
            requirement.id, "contradicted", "code does not validate as required", evidence, 0.85
        )

    if not test_items:
        return Finding(requirement.id, "contradicted", "no linked test found", evidence, 0.85)

    for item in test_items:
        evidence.append(f"{item.path}:{item.line} {item.name}")

    return Finding(
        requirement.id, "supported", "requirement, code and test agree", evidence, 0.9
    )

"""
Assessment M18-A1 | Section B - Task 2
Few-Shot Complaint Classifier Prompt Builder
"""

CATEGORIES = ("Late Delivery", "Wrong Item", "Missing Item", "Poor Quality")

# Initial list of 4 labelled examples covering all four complaint categories
FEW_SHOT_EXAMPLES = [
    {
        "input": "My biryani order was supposed to arrive at 8:00 PM but reached at 9:15 PM.",
        "output": "Late Delivery",
    },
    {
        "input": "I ordered a paneer tikka pizza, but the restaurant sent a veg burger instead.",
        "output": "Wrong Item",
    },
    {
        "input": "The garlic bread and two cold drinks I paid for were not inside the delivery bag.",
        "output": "Missing Item",
    },
    {
        "input": "The dosa was completely soggy and the sambar smelled stale when I opened the box.",
        "output": "Poor Quality",
    },
]


def add_example(text: str, label: str) -> None:
    """Append a new labelled Input/Output pair to FEW_SHOT_EXAMPLES."""
    if not text or not text.strip():
        raise ValueError("Example complaint text cannot be empty.")
    if label not in CATEGORIES:
        raise ValueError(f"Label '{label}' must be one of {CATEGORIES}.")
    FEW_SHOT_EXAMPLES.append({"input": text.strip(), "output": label})


def build_few_shot_prompt(complaint_text: str) -> str:
    """
    Insert all labelled examples in Input / Output format before appending
    the new complaint and a blank Output line for the LLM to complete.
    """
    lines = [
        "Classify the following food delivery customer complaint into exactly one category:",
        f"Allowed Categories: {', '.join(CATEGORIES)}",
        "",
    ]

    for ex in FEW_SHOT_EXAMPLES:
        lines.append(f"Input: {ex['input']}")
        lines.append(f"Output: {ex['output']}")
        lines.append("")

    lines.append(f"Input: {complaint_text.strip()}")
    lines.append("Output:")
    return "\n".join(lines)


def main():
    print("=" * 70)
    print("SECTION B - TASK 2: FEW-SHOT COMPLAINT CLASSIFIER PROMPT BUILDER")
    print("=" * 70)

    complaint_1 = "The delivery partner took over an hour and missed the estimated arrival time by 40 minutes."
    complaint_2 = "I paid for three gulab jamuns along with my thali, but the dessert container was never packed."

    print("\n--- Test Call 1 (Initial 4 Examples) ---")
    prompt_1 = build_few_shot_prompt(complaint_1)
    print(prompt_1)

    # Call add_example once with a new example
    new_text = "The pasta container arrived leaking oil everywhere and the sauce tasted burnt."
    new_label = "Poor Quality"
    add_example(new_text, new_label)
    print(f"\n>>> Added new example via add_example(): '{new_text}' -> '{new_label}'")
    print(f">>> Total examples now: {len(FEW_SHOT_EXAMPLES)}")

    print("\n--- Test Call 2 (After add_example - Confirming New Example Appears) ---")
    prompt_2 = build_few_shot_prompt(complaint_2)
    assert new_text in prompt_2, "New example did not appear in the generated prompt!"
    print(prompt_2)
    print("\n[Verified] New example successfully appears in the prompt with consistent structure.")


if __name__ == "__main__":
    main()

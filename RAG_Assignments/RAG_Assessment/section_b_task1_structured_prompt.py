"""
Assessment M18-A1 | Section B - Task 1
Structured Prompt Builder for Food Delivery Chatbot
"""

ALLOWED_ISSUES = ("late delivery", "missing item", "wrong item")

SYSTEM_PROMPT = (
    "You are a professional and helpful customer support agent for SwiftBite Food Delivery. "
    "Respond politely, acknowledge the customer's issue clearly, outline the immediate next step, "
    "and keep every response strictly under 80 words."
)

USER_MESSAGE_TEMPLATE = (
    "Customer Name: {customer_name}\n"
    "Order ID: {order_id}\n"
    "Issue Type: {issue_type}\n"
    "Request: Please draft a helpful support reply addressing this customer's {issue_type} issue."
)


def validate_issue_type(issue_type: str) -> str:
    """Validate that issue_type is one of the three allowed values; else raise ValueError."""
    if not isinstance(issue_type, str):
        raise ValueError(
            f"Invalid issue_type '{issue_type}'. Allowed values are: {', '.join(ALLOWED_ISSUES)}."
        )
    normalized = issue_type.strip().lower()
    if normalized not in ALLOWED_ISSUES:
        raise ValueError(
            f"Invalid issue_type '{issue_type}'. Allowed values are: "
            "'late delivery', 'missing item', or 'wrong item'."
        )
    return normalized


def build_support_prompt(customer_name: str, order_id: str, issue_type: str) -> tuple[str, str]:
    """Validate inputs and return the (system_prompt, formatted_user_prompt) pair."""
    valid_issue = validate_issue_type(issue_type)
    user_prompt = USER_MESSAGE_TEMPLATE.format(
        customer_name=customer_name.strip(),
        order_id=order_id.strip(),
        issue_type=valid_issue,
    )
    return SYSTEM_PROMPT, user_prompt


def main():
    print("=" * 70)
    print("SECTION B - TASK 1: STRUCTURED PROMPT BUILDER FOR FOOD DELIVERY CHATBOT")
    print("=" * 70)

    test_cases = [
        {"customer_name": "Priya Shah", "order_id": "ORD-8821", "issue_type": "late delivery"},
        {"customer_name": "Rohan Mehta", "order_id": "ORD-8945", "issue_type": "missing item"},
        {"customer_name": "Ananya Patel", "order_id": "ORD-9012", "issue_type": "wrong item"},
        # Invalid test case to demonstrate ValueError handling without crashing
        {"customer_name": "Kabir Joshi", "order_id": "ORD-9100", "issue_type": "cold food"},
    ]

    for idx, tc in enumerate(test_cases, start=1):
        print(f"\n--- Test Case {idx}: {tc} ---")
        try:
            sys_prompt, usr_prompt = build_support_prompt(
                tc["customer_name"],
                tc["order_id"],
                tc["issue_type"],
            )
            print("[SYSTEM PROMPT]")
            print(sys_prompt)
            print("\n[USER PROMPT]")
            print(usr_prompt)
        except ValueError as err:
            print(f"[Friendly Error] Could not build prompt: {err}")
            print("Please select a valid issue type and try again.")


if __name__ == "__main__":
    main()

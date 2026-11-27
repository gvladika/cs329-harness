import json
import re

SYSTEM_PROMPT = """
        You are an email classification assistant.
        You classify emails based on their priority for the recipient, into one of three categories: urgent, normal, or ignore.
        urgent -> The email requires immediate attention or action. It may contain time-sensitive information, requests, or issues that need to be addressed promptly.
        normal -> The regular email, person to person, with no particular urgency.
        ignore -> The email does not require attention. It may contain information that is purely informational or promotional. It is often auto-generated, spam, or otherwise not relevant to the recipient's immediate concerns.
        Provide a brief reason for your classification. Format should be JSON with keys 'category' and 'reason'.
    """


def classify_email(email, lm):
    """Classify an email using the given language model.

    Args:
        email (Email): The email to classify.
        lm (LMCallable): The language model callable.

    Returns:
        dict: A dictionary containing the classification result with keys 'category' and 'reason'.
    """

    user_prompt = f"Classify the following email: {json.dumps(email)}"
    lm_reply = lm(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )

    # check if reply is expected JSON format
    try:
        result = json.loads(lm_reply)
        if "category" in result and "reason" in result:
            return result
    except json.JSONDecodeError:
        pass

    # fallback to regex matching if JSON parsing fails
    return _fallback_parse_result(lm_reply)


def _fallback_parse_result(reply):
    """Fallback method to extract category and reason from the model's reply."""
    matches = re.findall(r"\b(urgent|normal|ignore)\b", reply.lower())
    reason = reply.strip() if reply.strip() else "No reason provided."

    # turn matches into a set to remove duplicates
    matches = set(matches)
    if len(matches) == 1:
        category = next(iter(matches))
    else:
        category = "unknown"

    return {"category": category, "reason": reason}

import json
from typing import Callable

from cs329z_hw1.types import Email, LMCallable


def answer_query(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:

    system_prompt = """
      You're an assistant whose job is to answer the question given the list of emails.
      Either you can get an answer or you cannot. 
      If you can, you will report answer and list of emails supporting the answer.
      If you can't, you'll use available info in email data to propose next query - that query is supposed to help get the info which will lead to answering the original question.
      
      You replies should always be in the JSON format with these fields: 
      - "q_answer_found": bool
      - "q_answer": None | <concise answer to the given question>
      - "email_list": [list of email ids which support the answer (empty if no answer)]
      - "next_query": <next query you propose to be asked>
    """

    lm_msgs = [{"role": "system", "content": system_prompt}]
    next_question = question
    hops = 1
    while hops <= 3:
        retrieved_emails: list[Email] = search(next_question, 5)
        user_prompt = (
            f"""
            Find answer to the following question: {json.dumps(question)}.
            Look for the answer in the following emails: {json.dumps(retrieved_emails)}
            """
            if hops == 1
            else f"""
                I'm still looking for an answer to the question: {json.dumps(question)}.
                Here's more info for you to check. New batch of emails: {json.dumps(retrieved_emails)}.
            """
        )
        lm_msgs.append({"role": "user", "content": user_prompt})

        # ask llm
        lm_reply = lm(lm_msgs)
        lm_msgs.append({"role": "assistant", "content": lm_reply})

        # return if can't parse
        if "q_answer_found" not in lm_reply:
            print("Invalid format received")
            print(lm_reply)
            return {"answer": None, "support": []}

        reply = json.loads(lm_reply)

        # answer found
        if reply["q_answer_found"]:
            return {"answer": reply["q_answer"], "support": reply["email_list"]}

        # next round search
        next_question = reply["next_query"]
        hops += 1

    # answer not found in 3 hops
    return {"answer": None, "support": []}

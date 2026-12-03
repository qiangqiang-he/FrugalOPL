"""Native context budgets; no change to EOS probabilities or position encoding."""


def response_budget(context_length: int, prompt_lengths, requested: int) -> int:
    if type(context_length) is not int or context_length <= 1:
        raise ValueError('Native context length must be an integer greater than one.')
    if type(requested) is not int or requested <= 0:
        raise ValueError('Requested reply budget must be a positive integer.')
    lengths = list(prompt_lengths)
    if not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError('Prompt lengths must be positive integers.')
    budget = min(requested, context_length - max(lengths))
    if budget <= 0:
        raise ValueError('Prompt leaves no reply space in the native context.')
    return budget


def teacher_prompt_budget(context_length: int, immutable_tokens: int, prompt_cap: int | None) -> int:
    """Split space after immutable Teacher turns between example and reply.

    If the full example is shorter, its unused space goes back to the reply
    through response_budget(). Questions and chat boundaries are never cut.
    """
    if type(immutable_tokens) is not int or immutable_tokens < 1 or context_length - immutable_tokens < 2:
        raise ValueError('Teacher question turns leave insufficient native context.')
    budget = immutable_tokens + (context_length - immutable_tokens) // 2
    return min(budget, prompt_cap) if prompt_cap is not None else budget

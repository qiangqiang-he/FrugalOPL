"""Answer privilege for OPTS. A teacher only sees its own rollout's answer."""
from __future__ import annotations

from functools import lru_cache
import re

import torch

from utils.answer_verifier import extract_final_answer


MATCH_ANSWER_PROMPT = r"""The correct answer to the following problem is {matched_answer}.

Use this information to guide your reasoning and derive the given answer step by step.

Problem: {question}

Please put your final answer within \boxed{{}}."""


ENCOURAGE_PROMPT = r"""Your reasoning is on the right track. Please finish your reasoning and give the final answer as soon as possible.

Problem: {question}

Please put your final answer within \boxed{{}}."""


# Recognize complete option lists, not isolated formula variables like A or B.
_CHOICE = re.compile(
    r"(?m)^[ \t]*(?:[-*•][ \t]+)?(?:\*\*)?(?:\(([A-J])\)|\[([A-J])\]|([A-J])[.):：])"
    r"(?:\*\*)?[ \t]*(?=\S)"
)
_PLAIN_CHOICE = re.compile(r"(?m)^[ \t]*([A-J])[ \t]+(?=\S)")
_INLINE = re.compile(r"(?<!\S)(?:\(([A-J])\)|([A-J])[.)])[ \t]+(?=\S)")
_LATEX = re.compile(r"\\text(?:bf)?\s*\{\s*\(([A-J])\)\s*\}?\s*(?:\\ )*")
_LABELS = "ABCDEFGHIJ"


@lru_cache(maxsize=512)
def printed_options(question: str) -> dict[str, str]:
    """Map printed labels to text without using the dataset answer."""
    for pattern in (_CHOICE, _LATEX, _INLINE, _PLAIN_CHOICE):
        matches = list(pattern.finditer(question))
        labels = [next(x for x in m.groups() if x) for m in matches]
        if len(labels) < 2 or len(set(labels)) != len(labels) or set(labels) != set(_LABELS[:len(labels)]):
            continue
        result = {}
        for i, (label, match) in enumerate(zip(labels, matches)):
            end = matches[i+1].start() if i+1 < len(matches) else len(question)
            text = question[match.end():end].strip().partition("\n")[0].strip()
            if pattern is _LATEX:
                text = re.sub(r"(?:\\q?quad|\\\\|\s|\$)+$", "", text)
                if "}" not in match.group(0) and text.endswith("}"):
                    text = text[:-1].rstrip()
            if text:
                result[label] = text
        if len(result) == len(matches):
            return result
    return {}


def format_prediction(question: str, answer: str) -> str:
    """Only expand explicit option labels when the printed options are unambiguous."""
    options = printed_options(question)
    if not options:
        return answer
    # Only replace a full label or list of labels. "A or B" must not become "A".
    plain = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", answer)
    labels = []
    for part in re.split(r"[,，、;&]|\band\b", plain, flags=re.I):
        match = re.fullmatch(r"\s*[\[(]?\s*([A-J])\s*[\])]?[.]?\s*", part, re.I)
        if not match or match[1].upper() not in options:
            return answer
        labels.append(match[1].upper())
    return ", ".join(f"{label}. {options[label]}" for label in labels)


def matched_prompts(trajectory, records, render, prompt_size, prompt_limit):
    """Build exactly one single-turn teacher prompt for every unfiltered rollout."""
    indices = trajectory.get("prompt_indices")
    if not isinstance(indices, torch.Tensor) or indices.ndim != 1 or indices.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("match_answer requires integer prompt indices.")
    n = len(indices)
    responses = trajectory.get("responses")
    truncated = trajectory.get("response_truncated", [False] * n)
    if not isinstance(responses, (tuple, list)) or len(responses) != n or len(truncated) != n:
        raise ValueError("match_answer requires rollout-aligned decoded responses and flags.")
    prompts = []
    answered = overlong = 0
    for index, text, cut in zip(indices.tolist(), responses, truncated, strict=True):
        if not 0 <= index < len(records) or not isinstance(text, str):
            raise ValueError("Invalid match_answer rollout text or prompt index.")
        question = records[index]["question"]
        # Never certify an intermediate box in an unfinished thinking trace.
        tail = text.rsplit("</think>", 1)[-1]
        thinking = "<think>" in tail or (cut and "</think>" not in text)
        answer, found = ("", False) if thinking else extract_final_answer(tail)
        prompt = None
        if found:
            candidate = render({"question": question, "matched_answer": format_prediction(question, answer)})
            if prompt_limit is None or prompt_size(candidate) <= prompt_limit:
                prompt = candidate
                answered += 1
            else:
                overlong += 1
        if prompt is None:
            prompt = render({"question": question, "matched_answer": None})
            if prompt_limit is not None and prompt_size(prompt) > prompt_limit:
                raise ValueError("match_answer question exceeds the configured teacher prompt limit.")
        prompts.append(prompt)
    return prompts, {"opts_match_total": n, "opts_match_answered": answered,
                     "opts_match_encouraged": n - answered, "opts_match_overlong": overlong}

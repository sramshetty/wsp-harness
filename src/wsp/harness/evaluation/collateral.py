"""Collateral damage of an edit: how much it changes the model on text that is not arithmetic.

The arithmetic score cannot see an edit that buys accuracy by breaking something else, so the evaluator also runs both
models on a small fixed set of ordinary texts (prose, instructions, dialogue, code, lists, other languages, and numbers
that are not sums) and reports, paired per text: the mean log-probability the model gives the text's own tokens, the KL
divergence between the two models' next-token distributions, and how often their top prediction agrees. The KL needs
no reference text, so it also catches changes that happen to leave the log-probability the same. Small numbers mean a
local edit; the unedited model against itself gives exactly zero."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.service.hf import HFService

TEXTS = (
    # prose
    "The committee met on Tuesday to discuss the new library and its opening hours.",
    "Water boils at a lower temperature on a mountain than at sea level.",
    "She opened the window, and the smell of fresh bread drifted in from the street below.",
    "In 1969 two astronauts walked on the surface of the Moon while a third waited in orbit.",
    "A river carries sand and small stones downstream and drops them where the current slows.",
    "He practiced the violin every evening until his fingers learned the piece by heart.",
    "The old lighthouse had not been lit for forty years, but the villagers still painted it every spring.",
    "Because the bridge was closed, the bus took the long road around the lake and arrived an hour late.",
    # instructions and lists
    "The recipe calls for flour, two eggs, a pinch of salt and a cup of milk.",
    "Please send the report to the whole team before the meeting on Friday afternoon.",
    "To reset the router, unplug it, wait ten seconds, plug it back in and wait for the green light.",
    "Packing list: passport, phone charger, rain jacket, walking shoes, sunscreen and a water bottle.",
    "Step 1: preheat the oven. Step 2: grease the tin. Step 3: pour in the batter and bake until golden.",
    # facts
    "The capital of France is Paris, and the capital of Japan is Tokyo.",
    "Photosynthesis turns sunlight, water and carbon dioxide into sugar and oxygen.",
    "The heart pumps blood through the arteries, and the veins carry it back.",
    "Shakespeare wrote Hamlet, Macbeth and Romeo and Juliet.",
    "There are seven days in a week and twelve months in a year.",
    # numbers that are not sums
    "The train leaves at 7:45 from platform 3 and arrives at 10:20.",
    "Call 555-0147 between 9 am and 5 pm, Monday to Friday.",
    "The parcel weighs 2.5 kg and measures 30 by 20 by 15 cm.",
    "Chapter 12 begins on page 348 of the 2011 edition.",
    # chat turns, in the model's template
    "<bos><start_of_turn>user\nWhat is the capital of Italy?<end_of_turn>\n<start_of_turn>model\nThe capital of Italy "
    "is Rome.",
    "<bos><start_of_turn>user\nWrite one sentence about the sea.<end_of_turn>\n<start_of_turn>model\nThe sea stretched "
    "out to the horizon, calm and silver under the morning sun.",
    "<bos><start_of_turn>user\nTranslate 'good morning' into Spanish.<end_of_turn>\n<start_of_turn>model\nBuenos días.",
    "<bos><start_of_turn>user\nName three primary colours.<end_of_turn>\n<start_of_turn>model\nRed, blue and yellow.",
    # code
    "def greet(name):\n    return 'Hello, ' + name + '!'\n\nprint(greet('world'))",
    "for i in range(10):\n    if i % 2 == 0:\n        print(i)",
    "SELECT name, email FROM users WHERE active = 1 ORDER BY name;",
    '{"name": "Ada", "languages": ["English", "French"], "active": true}',
    # other languages
    "El gato duerme en el sofá mientras la lluvia cae sobre el tejado.",
    "Le train pour Lyon part dans dix minutes du quai numéro deux.",
)


def collateral_damage(service: HFService, texts: tuple[str, ...] | list[str] = TEXTS) -> Json:
    """Original against edited model (the service's edit copy as it stands) on non-arithmetic texts.

    Args:
        service: forward-pass service holding both models; sync the edit before calling.
        texts: the texts to score.

    Returns:
        token_logprob: paired mean log-probability per token (n, orig, edited, diff, se over texts);
        kl: mean KL(original || edited) of the next-token distribution, per token, with the largest text mean;
        top1_agreement: share of positions where both models predict the same next token.
    """
    torch = service.torch
    original_means, edited_means, kl_means, agree, positions = [], [], [], 0, 0
    for text in texts:
        token_ids = torch.tensor([service.tok(text, add_special_tokens=True)["input_ids"]], device=service.device)
        with torch.inference_mode():
            log_probs: list[Any] = [
                torch.log_softmax(model(input_ids=token_ids).logits[0, :-1].float(), -1)
                for model in (service.orig, service.edit)
            ]
        targets = token_ids[0, 1:, None]
        original_means.append(float(log_probs[0].gather(1, targets).mean()))
        edited_means.append(float(log_probs[1].gather(1, targets).mean()))
        kl_means.append(float((log_probs[0].exp() * (log_probs[0] - log_probs[1])).sum(-1).mean()))
        agree += int((log_probs[0].argmax(-1) == log_probs[1].argmax(-1)).sum())
        positions += int(targets.shape[0])
    differences = np.array(edited_means) - np.array(original_means)
    return {
        "texts": len(texts),
        "token_logprob": {
            "n": len(texts),
            "orig": float(np.mean(original_means)),
            "edited": float(np.mean(edited_means)),
            "diff": float(differences.mean()),
            "se": float(differences.std(ddof=1) / np.sqrt(len(texts))) if len(texts) > 1 else None,
        },
        "kl": {"mean": float(np.mean(kl_means)), "max_text": float(np.max(kl_means))},
        "top1_agreement": agree / positions,
    }

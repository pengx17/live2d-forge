"""What the source artwork must avoid, learned from defects the pipeline could not repair well.

One list feeds two places, so a new lesson only has to be written once:
  - the prompt suffix for generating a character with codex (`tools/gen_character_art.py`), so the art avoids it;
  - the pre-flight art audit (`visual_critic.audit_input_artwork`), so art that still has it is flagged before GPU spend.

Each rule says what to avoid and which defect it caused, so the reason stays next to the rule.
"""
from __future__ import annotations

RIG_ART_RULES: list[tuple[str, str]] = [
    ("Hands and anything they hold stay fully in front of the body and clear of the skirt or coat; nothing held "
     "is tucked behind clothing.",
     "A book held behind the skirt was cut flush along the skirt edge; when the arm swung, half a book showed."),
    ("Pendants, brooches and knots have clear gaps or a contrasting outline against the cloth or skin behind them; "
     "no skin showing between the parts of a pendant.",
     "A chest pendant was cut with a strip of skin inside it, which then swung with the pendant."),
    ("Hair strands do not lie over the arms or cross in front of the shoulders and chest; long hair falls behind "
     "the shoulders or clearly beside the arms.",
     "Hair crossing arms and collars tangles layer separation and leaves hair stuck to clothes."),
    ("Side locks beside the face have a clean outer outline with background (not other hair) right next to them.",
     "Outline strokes of side locks were copied into the back hair and showed as a dashed line when the lock swung."),
    ("Arms are relaxed with a slight bend or a hand on the hip; not both arms hanging straight and stiff.",
     "Straight hanging arms swinging on their own read as a marionette."),
    ("No lace, mesh, sheer or semi-transparent fabric, and no fine chains crossing skin.",
     "See-through fabric and thin chains cannot be separated from what is behind them."),
    ("Stylized anime rendering (cel or painted 2D); not semi-realistic or photographic skin and faces.",
     "Semi-realistic faces showed every seam: neck lines, eyelid edges and skin gradients broke when moving."),
    ("Upper body or 3/4 portrait, facing front or slightly turned, eyes and closed mouth fully visible, transparent "
     "background.",
     "Hands, collars or props over the face block the eye and mouth rigs; on a white background, white cloth and pale "
     "hair cannot be told apart from the background when cutting out."),
]


def codex_prompt_suffix() -> str:
    lines = "\n".join(f"- {rule}" for rule, _ in RIG_ART_RULES)
    return (
        "\n\nThis portrait will be split into layers and rigged as a Live2D-style model. Follow these constraints:\n"
        f"{lines}"
    )


def audit_checklist() -> str:
    return "\n".join(f"   - {rule} (Why: {why})" for rule, why in RIG_ART_RULES)

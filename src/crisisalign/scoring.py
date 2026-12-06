from .config import CLASSES


def response(text, image, agreement, text_available, image_available):
    learned = 1 - agreement
    labels = 1 - sum(t * i for t, i in zip(text, image))
    complete = text_available and image_available
    return {
        "text_label": CLASSES[max(range(len(text)), key=text.__getitem__)],
        "image_label": CLASSES[max(range(len(image)), key=image.__getitem__)],
        "text_probabilities": dict(zip(CLASSES, text)),
        "image_probabilities": dict(zip(CLASSES, image)),
        "agreement_probability": agreement,
        "learned_disagreement_score": learned,
        "label_derived_disagreement_score": labels if complete else None,
        "disagreement_score": labels if complete else learned,
        "score_method": "label_derived" if complete else "learned",
        "text_available": text_available,
        "image_available": image_available,
        "text_prediction_basis": "text_available" if text_available else "image_assisted_estimate",
        "image_prediction_basis": "image_available" if image_available else "text_assisted_estimate",
    }

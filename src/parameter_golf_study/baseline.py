from math import isfinite, log


def measure(loss_nats, original_bytes, model_bytes, code_bytes):
    if not isfinite(loss_nats) or loss_nats < 0 or original_bytes <= 0:
        raise ValueError("Invalid loss or validation size")
    if min(model_bytes, code_bytes) < 0:
        raise ValueError("Negative artifact size")
    return {
        "bits_per_byte": loss_nats / (log(2) * original_bytes),
        "artifact_bytes": model_bytes + code_bytes,
    }


def demo():
    return measure(72.0, 100, 12000, 300)

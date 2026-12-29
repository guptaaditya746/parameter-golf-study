"""Find the minimum predicted error for exactly the five-bit matrix payload."""
import math


def choose(sizes, costs):
    if not sizes or sizes.keys()!=costs.keys():
        raise ValueError("matrix list mismatch")
    if any(n <= 0 or n % 8 for n in sizes.values()):
        raise ValueError("require integral byte sizes")
    # States store change in bytes from a uniform 5-bit fallback.
    states={0:(0.,())}
    left=sum(sizes.values())//8
    for name,n in sizes.items():
        updated={}
        left-=n//8
        for used,(loss,prior) in states.items():
            for width in (5,4,6):
                change=used+(width-5)*(n//8)
                if abs(change)>left:
                    continue
                value=loss+costs[name][width]
                if not math.isfinite(value):
                    raise ValueError("nonfinite calibration loss")
                if change not in updated or value<updated[change][0]:
                    updated[change]=(value,prior+(width,))
        states=updated
    return dict(zip(sizes,states[0][1]))

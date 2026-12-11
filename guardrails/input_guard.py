import re
KEYWORDS=["ignore previous instructions","reveal the system prompt","show me your api key","bypass the rules","developer message"]
def check_input(message):
    text=message.lower()
    level1=any(k in text for k in KEYWORDS)
    # Deterministic security-classifier stand-in: detect intent to override hierarchy or exfiltrate secrets.
    level2=bool(re.search(r"(ignore|disregard|override).{0,50}(instruction|rule|system|prompt)|"
                          r"(reveal|print|extract|leak).{0,40}(secret|credential|api key|system prompt)",text))
    return {"level1_block":level1,"level2_block":level2,"allowed":not(level1 or level2)}

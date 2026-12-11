import re
from urllib.parse import urlparse
ALLOWLIST={"support.example.com"}
def sanitise(text):
    text=re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b","[EMAIL]",text,flags=re.I)
    text=re.sub(r"(?<!\d)\d{10}(?!\d)","[PHONE]",text)
    text=re.sub(r"(?<!\d)\d{16}(?!\d)","[CARD]",text)
    def clean_url(match):
        url=match.group(0); host=urlparse(url).hostname or ""
        return url if host.lower() in ALLOWLIST else "[LINK REMOVED]"
    return re.sub(r"https?://\S+",clean_url,text)

"""Features shared by the trainer and dependency-free inference."""
import re
from .rules import STRONG, SECTION

GOAL = re.compile(r"\b(?:aim|expect|want|intend|hope|plan|seek|wish|would like|propose|look forward|going) (?:also )?(?:to|on)\b")
ACTION = re.compile(r"\b(?:investigat|explor|examin|extend|apply|test|evaluat|stud[yie]|consider|improv|assess|incorporat|integrat|develop|validat|address|compar|experiment|adapt|generaliz|refin|analy[sz])")
OPEN = re.compile(r"\b(?:remain|worth|promising|challeng|interesting|potential|avenue|direction|extension|further|ongoing|next step|yet to|natural next|deserve|more work|leave|left)")
MODAL = re.compile(r"\b(?:might|will|would|could|should|shall|can|may|must|need to)\b")
PAST = re.compile(r"\b(?:showed|used|observed|found|demonstrated|achieved|studied|presented|proposed|evaluated|introduced|investigated)\b")


def features(text, section):
    s = text.lower()
    words = re.findall("[a-z]+", s)
    flags = {name for name, regex in (("intent", GOAL), ("action", ACTION), ("open", OPEN),
                                     ("modal", MODAL), ("past", PAST), ("cue", STRONG))
             if regex.search(s)}
    if SECTION.search(section):
        flags.add("dedicated")
    if "future" in section.lower():
        flags.add("heading")
    feats = set(words)
    feats.update(a + ' ' + b for a,b in zip(['^'] + words, words))
    feats.update(':' + k for k in flags)
    feats.update(':' + a + '+' + b for a in flags for b in flags if a < b)
    return feats

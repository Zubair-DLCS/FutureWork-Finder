"""Transparent topic hints, never used to exclude papers."""
import re

TERMS = {
    'Language processing': 'nlp|language model|tokenization|machine translation|sentiment analysis|linguistic|corpus|named entity|part of speech|text classification',
    'Biomedicine': 'patient|clinical|diagnosis|diagnostic|treatment|disease|hospital|therapy|biomarker|symptom|tumor|cancer',
    'Energy': 'photovoltaic|renewable energy|power grid|power system|wind turbine|energy storage|voltage|power converter|solar energy|electricity',
    'Ecology': 'biodiversity|species|habitat|ecosystem|conservation|ecological|vegetation|pollinator',
    'Education': 'student|teaching|teacher|classroom|curriculum|pedagogy|school|education',
    'Computing': 'machine learning|deep learning|neural network|software|computer vision|classification|algorithm|transformer|cybersecurity|classifier',
    'Wireless communications': 'jamming|wireless|radio frequency|ofdm|wi-fi|gnss|lora|jammer|spectrum sensing'
}


def identify(records):
    text = ' '.join(r.get('text','') for r in records).lower()
    hits = {field:[term for term in terms.split('|')
                   if re.search(r'\b'+re.escape(term)+r's?\b',text)]
            for field,terms in TERMS.items()}
    best = max(map(len,hits.values()))
    leaders = [field for field,v in hits.items() if len(v)==best]
    if best < 2:
        return dict(field='Uncertain',terms=[])
    return dict(field=' / '.join(leaders),terms=[t for f in leaders for t in hits[f]])
